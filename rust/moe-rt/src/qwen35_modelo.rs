//! G2b: o modelo completo do `qwen35moe` (Groot) em CPU, ativação F32: embedding Q8_0 por linha, as 40 camadas do tronco
//! ([`Camada`]), `output_norm` e o `lm_head` separado (`output.weight`, Q8_0). A camada MTP/nextn (índice 40) é ignorada, como no
//! llama.cpp (que a carrega mas não a usa na inferência normal).
//!
//! Tudo fica em memória (cerca de 20 GB para o Q8_0); leitura sob demanda (mmap) é assunto do G3b. O processamento é token a token e
//! recorrente: o resultado do token N não depende de como a sequência foi fatiada em chamadas de [`Modelo::avanca`].
//!
//! Só `std` e o próprio crate; nenhum `unsafe` aqui.

use crate::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use crate::pool::Pool;
use crate::qwen35::{Camada, ErroQwen35, Estado, Res, Traco};
use crate::quant::{bytes_linha_q8_0, dequantiza_linha_q8_0, f32_de_bytes, gemv_q8_0, gemv_q8_0_emulado};
use std::time::Instant;

fn erro(m: impl Into<String>) -> ErroQwen35 {
    ErroQwen35(m.into())
}

fn finito(nome: &str, v: &[f32]) -> Res<()> {
    match v.iter().position(|x| !x.is_finite()) {
        Some(i) => Err(erro(format!("{nome}: valor não finito ({}) no índice {i}", v[i]))),
        None => Ok(()),
    }
}

/// `ggml_rms_norm` (soma dos quadrados em f64, `1/sqrtf(media + eps)`) seguido de `ggml_mul` pelo peso (igual ao de `qwen35.rs`).
fn rms_norm(x: &[f32], peso: &[f32], eps: f32) -> Vec<f32> {
    let soma: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let media = (soma / x.len() as f64) as f32;
    let s = 1.0 / (media + eps).sqrt();
    x.iter().zip(peso).map(|(a, w)| a * s * w).collect()
}

/// Índice do maior valor; empate fica com o índice menor (como o `argmax` do llama.cpp). `None` se vazio.
fn argmax(v: &[f32]) -> Option<usize> {
    let mut melhor: Option<usize> = None;
    for (i, &x) in v.iter().enumerate() {
        match melhor {
            Some(m) if v[m] >= x => {}
            _ => melhor = Some(i),
        }
    }
    melhor
}

/// Os `k` maiores logits (id, valor), em ordem decrescente; empate fica com o id menor.
pub fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut ord: Vec<u32> = (0..logits.len() as u32).collect();
    ord.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    ord.into_iter().take(k).map(|i| (i, logits[i as usize])).collect()
}

/// O que cada camada produziu para um token (só em [`Modelo::avanca_traco`]).
#[derive(Debug, Clone, Default)]
pub struct TracoToken {
    /// `l_out` de cada camada (40 vetores de `n_embd`).
    pub l_out: Vec<Vec<f32>>,
    /// Ids do top-8 do roteador de cada camada, na ordem do roteador.
    pub topk: Vec<Vec<u32>>,
    /// Probabilidades do roteador (softmax sobre os 128) de cada camada.
    pub probs: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct SaidaTraco {
    pub logits: Vec<f32>,
    pub result_norm: Vec<f32>,
    /// Um por token processado na chamada.
    pub tokens: Vec<TracoToken>,
}

/// Um passo da geração greedy: o token escolhido e os dois maiores logits.
#[derive(Debug, Clone, PartialEq)]
pub struct PassoGreedy {
    pub token: u32,
    pub top1: f32,
    pub top2: f32,
}

impl PassoGreedy {
    pub fn margem(&self) -> f32 {
        self.top1 - self.top2
    }
}

pub struct Modelo {
    pool: Pool,
    camadas: Vec<Camada>,
    estados: Vec<Estado>,
    embd: Vec<u8>,
    saida: Vec<u8>,
    out_norm: Vec<f32>,
    n_embd: usize,
    n_vocab: usize,
    por_linha: usize,
    eps: f32,
    pos: usize,
    emulado: bool,
    /// Uma chamada falhou no meio: o estado é indefinido até o `reset`.
    invalido: bool,
    tempos: Vec<f64>,
}

impl Modelo {
    /// Como [`Self::carrega_com_threads`], com 8 participantes no `Pool` (ou menos, se a máquina tem menos CPUs).
    pub fn carrega(conj: &ConjuntoGguf, p: &ParamsQwen35Moe) -> Res<Self> {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        Self::carrega_com_threads(conj, p, n.min(8))
    }

    /// Carrega as 40 camadas do tronco, o embedding, `output_norm` e `output.weight` com `threads` participantes no `Pool`.
    pub fn carrega_com_threads(conj: &ConjuntoGguf, p: &ParamsQwen35Moe, threads: usize) -> Res<Self> {
        let n_embd = p.embedding_length as usize;
        let por_linha = bytes_linha_q8_0(n_embd).map_err(|e| erro(e.to_string()))?;
        let tensor_q8 = |nome: &str| -> Res<(Vec<u8>, usize)> {
            let t = conj.tensor(nome).ok_or_else(|| erro(format!("tensor ausente: {nome}")))?;
            if t.tipo.0 != 8 || t.dims.len() != 2 || t.dims[0] != n_embd as u64 {
                return Err(erro(format!("{nome}: esperado Q8_0 [{n_embd}, vocab], veio {} {:?}", t.tipo.nome(), t.dims)));
            }
            let vocab = t.dims[1] as usize;
            let bytes = conj.ler_tensor_bytes(nome).map_err(|e| erro(format!("{nome}: {e}")))?;
            if bytes.len() != vocab.checked_mul(por_linha).ok_or_else(|| erro("tamanho do vocabulário estoura"))? {
                return Err(erro(format!("{nome}: {} bytes, esperado {}", bytes.len(), vocab * por_linha)));
            }
            Ok((bytes, vocab))
        };
        let (embd, v1) = tensor_q8("token_embd.weight")?;
        let (saida, v2) = tensor_q8("output.weight")?;
        if v1 != v2 {
            return Err(erro(format!("vocabulário do embedding ({v1}) e do lm_head ({v2}) diferem")));
        }
        let nt = conj.tensor("output_norm.weight").ok_or_else(|| erro("tensor ausente: output_norm.weight"))?;
        if nt.dims != [n_embd as u64] {
            return Err(erro(format!("output_norm.weight: dims {:?}", nt.dims)));
        }
        let nb = conj.ler_tensor_bytes("output_norm.weight").map_err(|e| erro(e.to_string()))?;
        let out_norm = f32_de_bytes(nt.tipo, &nb).map_err(|e| erro(e.to_string()))?;
        finito("output_norm.weight", &out_norm)?;
        let n_camadas = p.camadas_sem_mtp();
        let mut camadas = Vec::with_capacity(n_camadas as usize);
        for il in 0..n_camadas {
            camadas.push(Camada::carrega(conj, p, il)?);
        }
        let estados = camadas.iter().map(Estado::novo).collect();
        Ok(Modelo {
            pool: Pool::new(threads.max(1)),
            camadas,
            estados,
            embd,
            saida,
            out_norm,
            n_embd,
            n_vocab: v1,
            por_linha,
            eps: p.rms_eps as f32,
            pos: 0,
            emulado: false,
            invalido: false,
            tempos: Vec::new(),
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    pub fn n_camadas(&self) -> usize {
        self.camadas.len()
    }

    /// Quantos tokens o modelo já consumiu na sequência atual.
    pub fn posicao(&self) -> usize {
        self.pos
    }

    /// Só teste e medição: liga o modo em que toda ativação Q8_0 (camadas e `lm_head`) é requantizada como no CPU do ggml. O caminho
    /// do motor é o padrão (ativação em F32). Zera a sequência.
    pub fn usa_modo_emulado(&mut self, ligado: bool) {
        self.camadas.iter_mut().for_each(|c| c.usa_modo_emulado(ligado));
        self.emulado = ligado;
        self.reset();
    }

    /// Só teste e medição: arredonda K e V para F16 no cache SEM ligar nenhum caminho do ggml (o `emulado` fica como está). Zera a sequência.
    pub fn usa_kv_f16(&mut self, ligado: bool) {
        self.camadas.iter_mut().for_each(|c| c.usa_kv_f16(ligado));
        self.reset();
    }

    /// Volta ao início de uma sequência nova.
    pub fn reset(&mut self) {
        self.estados.iter_mut().for_each(Estado::reset);
        self.pos = 0;
        self.invalido = false;
    }

    /// Segundos gastos em cada token da última chamada de `avanca`/`avanca_traco`.
    pub fn tempos_por_token(&self) -> &[f64] {
        &self.tempos
    }

    /// Só diagnóstico (teacher forcing): roda UMA camada `il` sobre `x` (entrada dada por quem chama), com o estado próprio dela, na
    /// posição `pos`, e devolve o traço. Não mexe na posição do modelo; quem usa é responsável por `reset` antes e depois.
    pub fn forward_camada_isolada(&mut self, il: usize, x: &mut [f32], pos: usize) -> Res<Traco> {
        let n = self.camadas.len();
        let (cam, est) = (self.camadas.get(il).ok_or_else(|| erro(format!("camada {il} fora do tronco ({n})")))?, &mut self.estados[il]);
        let mut tr: Traco = Vec::new();
        cam.forward_token_traco(&self.pool, est, x, pos, &mut tr)?;
        Ok(tr)
    }

    /// Só diagnóstico: tamanho do lote da referência para `forward_camada_isolada` no modo emulado.
    pub fn usa_lote_emulado(&mut self, n: usize) {
        self.camadas.iter_mut().for_each(|c| c.usa_lote_emulado(n));
        self.corta_ffn_da_ultima(n);
    }

    /// No prefill de `n > 1` tokens o llama.cpp corta para os tokens de saída antes da FFN da última camada (lote 1 ali).
    fn corta_ffn_da_ultima(&mut self, n: usize) {
        if n > 1 {
            if let Some(c) = self.camadas.last_mut() {
                c.usa_lote_ffn_emulado(1);
            }
        }
    }

    /// Camada `il` é recorrente (GDN)?
    pub fn camada_eh_gdn(&self, il: usize) -> bool {
        self.camadas.get(il).is_some_and(|c| c.eh_recorrente())
    }

    /// Embedding do token `id` (dequantiza a linha Q8_0, como o `get_rows` do ggml).
    pub fn embedding(&self, id: u32) -> Res<Vec<f32>> {
        let i = id as usize;
        if i >= self.n_vocab {
            return Err(erro(format!("token {id} fora do vocabulário ({})", self.n_vocab)));
        }
        dequantiza_linha_q8_0(&self.embd[i * self.por_linha..(i + 1) * self.por_linha], self.n_embd).map_err(|e| erro(e.to_string()))
    }

    /// Processa `ids` em ordem, a partir da posição atual, e devolve os logits do ÚLTIMO token. Erro (sem mexer no estado) se `ids`
    /// é vazio ou tem id fora do vocabulário; erro com estado indefinido (exige `reset`) se algo falha no meio.
    pub fn avanca(&mut self, ids: &[u32]) -> Res<Vec<f32>> {
        Ok(self.avanca_impl(ids, false)?.logits)
    }

    /// Como [`Self::avanca`], devolvendo também `result_norm` e, por token e camada, `l_out`, top-8 e probabilidades do roteador.
    pub fn avanca_traco(&mut self, ids: &[u32]) -> Res<SaidaTraco> {
        self.avanca_impl(ids, true)
    }

    fn avanca_impl(&mut self, ids: &[u32], com_traco: bool) -> Res<SaidaTraco> {
        if self.invalido {
            return Err(erro("estado indefinido por uma falha anterior: chame reset"));
        }
        if ids.is_empty() {
            return Err(erro("sequência vazia"));
        }
        if let Some(&ruim) = ids.iter().find(|&&i| i as usize >= self.n_vocab) {
            return Err(erro(format!("token {ruim} fora do vocabulário ({})", self.n_vocab)));
        }
        if self.emulado {
            let n = ids.len();
            self.camadas.iter_mut().for_each(|c| c.usa_lote_emulado(n));
            self.corta_ffn_da_ultima(n);
        }
        self.tempos.clear();
        let mut tokens = Vec::new();
        let mut ultimo = Vec::new();
        for (n, &id) in ids.iter().enumerate() {
            let t0 = Instant::now();
            let r = self.um_token(id, com_traco, n + 1 == ids.len());
            match r {
                Ok((norm, tt)) => {
                    self.pos += 1;
                    if let Some(tt) = tt {
                        tokens.push(tt);
                    }
                    ultimo = norm;
                }
                Err(e) => {
                    self.invalido = true;
                    return Err(e);
                }
            }
            self.tempos.push(t0.elapsed().as_secs_f64());
        }
        // `ultimo` = (result_norm, logits) do último token
        let (norm, logits) = ultimo.split_at(self.n_embd);
        Ok(SaidaTraco { logits: logits.to_vec(), result_norm: norm.to_vec(), tokens })
    }

    /// Um token pelas 40 camadas. Para o último da chamada devolve `result_norm` seguido dos logits (num vetor só).
    fn um_token(&mut self, id: u32, com_traco: bool, ultimo: bool) -> Res<(Vec<f32>, Option<TracoToken>)> {
        let mut x = self.embedding(id)?;
        let mut tt = com_traco.then(TracoToken::default);
        for (il, cam) in self.camadas.iter().enumerate() {
            if let Some(tt) = tt.as_mut() {
                let mut tr: Traco = Vec::new();
                cam.forward_token_traco(&self.pool, &mut self.estados[il], &mut x, self.pos, &mut tr)?;
                let pega = |nome: &str| -> Res<Vec<f32>> {
                    tr.iter().find(|(n, _)| *n == nome).map(|(_, v)| v.clone()).ok_or_else(|| erro(format!("traço da camada {il} sem `{nome}`")))
                };
                tt.l_out.push(pega("l_out")?);
                tt.topk.push(pega("ffn_moe_topk")?.into_iter().map(|v| v as u32).collect());
                // `lastro.ffn_moe_probs` é NECESSÁRIO (o roteamento do teste usa as probabilidades): não faz parte da limpeza dos
                // registros de depuração `lastro.*` de `qwen35.rs`.
                tt.probs.push(pega("lastro.ffn_moe_probs")?);
            } else {
                cam.forward_token(&self.pool, &mut self.estados[il], &mut x, self.pos)?;
            }
        }
        if !ultimo {
            return Ok((Vec::new(), tt));
        }
        let norm = rms_norm(&x, &self.out_norm, self.eps);
        let mut logits = vec![0f32; self.n_vocab];
        let r = if self.emulado {
            gemv_q8_0_emulado(&self.pool, &self.saida, self.n_vocab, self.n_embd, &norm, &mut logits)
        } else {
            gemv_q8_0(&self.pool, &self.saida, self.n_vocab, self.n_embd, &norm, &mut logits)
        };
        r.map_err(|e| erro(e.to_string()))?;
        finito("logits", &logits)?;
        let mut tudo = norm;
        tudo.extend_from_slice(&logits);
        Ok((tudo, tt))
    }

    /// Geração greedy: zera a sequência, processa o prompt e gera `n` tokens (sem parar em token de fim: quem chama decide).
    pub fn gera_greedy(&mut self, prompt_ids: &[u32], n: usize) -> Res<Vec<u32>> {
        Ok(self.gera_greedy_detalhado(prompt_ids, n)?.into_iter().map(|p| p.token).collect())
    }

    /// Como [`Self::gera_greedy`], com os dois maiores logits de cada passo.
    pub fn gera_greedy_detalhado(&mut self, prompt_ids: &[u32], n: usize) -> Res<Vec<PassoGreedy>> {
        self.reset();
        let mut passos = Vec::with_capacity(n);
        if n == 0 {
            return Ok(passos);
        }
        let mut logits = self.avanca(prompt_ids)?;
        loop {
            let t = top_k(&logits, 2);
            let melhor = argmax(&logits).ok_or_else(|| erro("logits vazios"))?;
            let (top1, top2) = (t[0].1, t.get(1).map(|x| x.1).unwrap_or(f32::NEG_INFINITY));
            passos.push(PassoGreedy { token: melhor as u32, top1, top2 });
            if passos.len() == n {
                return Ok(passos);
            }
            logits = self.avanca(&[melhor as u32])?;
        }
    }
}
