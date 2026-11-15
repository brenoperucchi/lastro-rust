//! G2a: o bloco de UMA camada do `qwen35moe` (Groot) em CPU/F32, um token por vez, com os pesos lidos sob demanda de um
//! [`ConjuntoGguf`] (só os tensores da camada pedida; o modelo inteiro nunca é carregado).
//!
//! Fonte de referência (llama.cpp, `src/models/qwen35moe.cpp`, `delta-net-base.cpp`, `llama-graph.cpp::build_moe_ffn`, ggml-cpu
//! `ops.cpp`): a camada é `x1 = x + mixer(rms(x, attn_norm))` e `y = x1 + ffn(rms(x1, post_attention_norm))`, onde `mixer` é o
//! Gated DeltaNet (camadas recorrentes) ou a atenção com porta (as demais), e `ffn` é o MoE de 128 experts (top-8, softmax sobre os
//! 128 e renormalização dos 8) somado ao shared expert com porta sigmoide.
//!
//! Escolhas que seguem o fonte, não a intuição:
//! - Gated DeltaNet: 16 cabeças de q/k e 32 de v, todas com 128 dimensões; a cabeça `h` de v usa a cabeça `h % 16` de q/k
//!   (`ggml_repeat` e o operador fundido ladrilham, não intercalam). q e k passam por `x / sqrt(sum(x^2) + eps)`
//!   (`build_gdn_l2_norm`), q é escalada por `1/sqrt(128)`. O estado de cada cabeça é guardado como `estado[j][i]` (`j` = valor,
//!   `i` = chave), o mesmo layout do `new_state` despejado. A convolução causal tem janela 4 (3 passos de estado + o token novo)
//!   e SiLU depois.
//! - Atenção: a projeção de Q devolve, por cabeça, 256 valores de Q seguidos de 256 da porta; norma RMS por cabeça em Q e K;
//!   IMRoPE nas 64 primeiras dimensões (pares `(i, i + 32)`, setores `[11, 11, 10, 0]`; com texto, as posições t/h/w são iguais e a
//!   extra é 0); GQA com a cabeça `h` de Q lendo a cabeça `h / 8` de K/V; escala `1/sqrt(256)`; saída vezes `sigmoid(porta)`.
//!   O KV cache é F32 (o llama.cpp usa F16 por padrão: divergência declarada no relatório).
//! - MoE: pesos dos experts em Q8_0 via [`gemv_q8_0`] com ativação em F32 (decisão do G1c, sem requantizar); roteador, `ssm_*` e
//!   normas em F32. Não há escala de pesos (`expert_weights_scale` não existe no arquivo).
//!
//! Só `std` e o próprio crate; nenhum `unsafe` aqui.

use crate::gguf::{ConjuntoGguf, ParamsQwen35Moe, TensorInfo};
use crate::pool::Pool;
use crate::quant::{bytes_linha_q8_0, f32_de_bytes, gemv_q8_0, gemv_q8_0_emulado};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErroQwen35(pub String);

impl std::fmt::Display for ErroQwen35 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "qwen35: {}", self.0)
    }
}

impl std::error::Error for ErroQwen35 {}

pub type Res<T> = Result<T, ErroQwen35>;

fn erro(m: impl Into<String>) -> ErroQwen35 {
    ErroQwen35(m.into())
}

/// Intermediários nomeados como no dump do llama.cpp (mais alguns próprios, com prefixo `lastro.`), para os testes.
pub type Traco = Vec<(&'static str, Vec<f32>)>;

// ---------------------------------------------------------------------------------------------------------------------
// Operadores pequenos

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoide(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ggml_softplus`: `x` acima de 20, senão `ln(1 + e^x)`.
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// Produto escalar F32 com 8 acumuladores (a forma do `vec_dot_f32` do ggml com AVX2).
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[2] + acc[6]) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// `y[r] = dot(w[r], x)` com `w` F32 em linhas de `x.len()` elementos.
fn mv_f32(w: &[f32], x: &[f32], y: &mut [f32]) {
    for (r, yr) in y.iter_mut().enumerate() {
        *yr = dot_f32(&w[r * x.len()..(r + 1) * x.len()], x);
    }
}

/// `ggml_rms_norm` (soma dos quadrados em f64, `1/sqrtf(media + eps)`) seguido de `ggml_mul` pelo peso, se houver.
fn rms_norm(x: &[f32], peso: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let soma: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let media = (soma / x.len() as f64) as f32;
    let s = 1.0 / (media + eps).sqrt();
    match peso {
        Some(w) => {
            for i in 0..x.len() {
                out[i] = x[i] * s * w[i];
            }
        }
        None => {
            for i in 0..x.len() {
                out[i] = x[i] * s;
            }
        }
    }
}

/// `build_gdn_l2_norm`: `rms_norm(x, eps / n) * (1 / sqrt(n))`, que vale `x / sqrt(sum(x^2) + eps)`.
fn l2_gdn(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let soma: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let media = (soma / x.len() as f64) as f32;
    let s = 1.0 / (media + eps / n).sqrt();
    let k = 1.0 / n.sqrt();
    for v in x.iter_mut() {
        *v = *v * s * k;
    }
}

fn softmax(x: &mut [f32]) {
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut soma = 0f64;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        soma += *v as f64;
    }
    let inv = (1.0 / soma) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn confere_finito(nome: &str, v: &[f32]) -> Res<()> {
    match v.iter().position(|x| !x.is_finite()) {
        Some(i) => Err(erro(format!("{nome}: valor não finito ({}) no índice {i}", v[i]))),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Pesos

/// Matriz Q8_0 em bytes: `linhas` linhas de `colunas` elementos (para tensores 3D de experts, `linhas` é por expert e
/// `n_mats` o número de experts).
struct Q8 {
    bytes: Vec<u8>,
    linhas: usize,
    colunas: usize,
    por_linha: usize,
    n_mats: usize,
    /// Só teste e medição: quantiza a ativação como o ggml (`gemv_q8_0_emulado`) em vez de usar F32 direto.
    emulado: bool,
}

impl Q8 {
    fn mv(&self, pool: &Pool, mat: usize, x: &[f32], y: &mut [f32]) -> Res<()> {
        if mat >= self.n_mats || x.len() != self.colunas || y.len() != self.linhas {
            return Err(erro(format!(
                "produto Q8_0: matriz {mat}/{}, x {} (esperado {}), y {} (esperado {})",
                self.n_mats,
                x.len(),
                self.colunas,
                y.len(),
                self.linhas
            )));
        }
        let base = mat * self.linhas * self.por_linha;
        let fatia = &self.bytes[base..base + self.linhas * self.por_linha];
        let r = if self.emulado { gemv_q8_0_emulado(pool, fatia, self.linhas, self.colunas, x, y) } else { gemv_q8_0(pool, fatia, self.linhas, self.colunas, x, y) };
        r.map_err(|e| erro(e.to_string()))
    }
}

fn info<'a>(c: &'a ConjuntoGguf, nome: &str) -> Res<&'a TensorInfo> {
    c.tensor(nome).ok_or_else(|| erro(format!("tensor ausente: {nome}")))
}

fn carrega_q8(c: &ConjuntoGguf, nome: &str, colunas: usize, linhas: usize, n_mats: usize) -> Res<Q8> {
    let t = info(c, nome)?;
    if t.tipo.0 != 8 {
        return Err(erro(format!("{nome}: esperado Q8_0, veio {}", t.tipo.nome())));
    }
    let dims: Vec<u64> = if n_mats == 1 { vec![colunas as u64, linhas as u64] } else { vec![colunas as u64, linhas as u64, n_mats as u64] };
    if t.dims != dims {
        return Err(erro(format!("{nome}: dims {:?}, esperado {:?}", t.dims, dims)));
    }
    let por_linha = bytes_linha_q8_0(colunas).map_err(|e| erro(e.to_string()))?;
    let bytes = c.ler_tensor_bytes(nome).map_err(|e| erro(format!("{nome}: {e}")))?;
    if bytes.len() != por_linha * linhas * n_mats {
        return Err(erro(format!("{nome}: {} bytes, esperado {}", bytes.len(), por_linha * linhas * n_mats)));
    }
    Ok(Q8 { bytes, linhas, colunas, por_linha, n_mats, emulado: false })
}

fn carrega_f32(c: &ConjuntoGguf, nome: &str, dims: &[u64]) -> Res<Vec<f32>> {
    let t = info(c, nome)?;
    if t.dims != dims {
        return Err(erro(format!("{nome}: dims {:?}, esperado {:?}", t.dims, dims)));
    }
    let bytes = c.ler_tensor_bytes(nome).map_err(|e| erro(format!("{nome}: {e}")))?;
    let v = f32_de_bytes(t.tipo, &bytes).map_err(|e| erro(format!("{nome}: {e}")))?;
    confere_finito(nome, &v)?;
    Ok(v)
}

struct Gdn {
    qkv: Q8,
    gate: Q8,
    ssm_a: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    conv1d: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out: Q8,
}

struct Atn {
    q: Q8,
    k: Q8,
    v: Q8,
    o: Q8,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum Mixer {
    Gdn(Gdn),
    Atn(Atn),
}

struct Moe {
    router: Vec<f32>,
    gate_exps: Q8,
    up_exps: Q8,
    down_exps: Q8,
    gate_shexp: Q8,
    up_shexp: Q8,
    down_shexp: Q8,
    gate_inp_shexp: Vec<f32>,
}

#[derive(Debug, Clone)]
struct Dims {
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    rope_base: f32,
    rope_sections: [usize; 4],
    eps: f32,
    n_expert: usize,
    n_usados: usize,
    n_ff_exp: usize,
    n_ff_shexp: usize,
    d_conv: usize,
    d_inner: usize,
    head_k: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_v: usize,
}

impl Dims {
    fn conv_canais(&self) -> usize {
        self.d_inner + 2 * self.n_k_heads * self.head_k
    }
}

/// Uma camada carregada: pesos em memória, sem estado (o estado é de [`Estado`]).
pub struct Camada {
    pub il: u32,
    d: Dims,
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    moe: Moe,
    /// Só teste e medição (junto do modo emulado): arredonda K e V para F16 ao guardar no cache, como o KV cache padrão do llama.cpp.
    kv_f16: bool,
    /// Só modo emulado: liga os caminhos do ggml (flash attention F16, FMA, silu/exp/softmax polinomiais, tinyBLAS, FMA do RoPE). Independente de `kv_f16`.
    emulado: bool,
    /// Só modo emulado: quantos tokens a referência processou juntos no `mul_mat` (o llamafile/tinyBLAS só entra com `n >= 2`).
    lote: usize,
    /// Como `lote`, para a FFN: na última camada do prefill o llama.cpp corta para os tokens de saída antes da FFN (n = 1).
    lote_ffn: usize,
}

/// Estado de uma camada: GDN guarda a janela da convolução e a matriz de cada cabeça; a atenção, o KV cache.
#[derive(Debug, Clone, PartialEq)]
pub enum Estado {
    Gdn { conv: Vec<f32>, ssm: Vec<f32> },
    Atn { k: Vec<f32>, v: Vec<f32>, n: usize },
}

impl Estado {
    /// Estado vazio compatível com a camada.
    pub fn novo(c: &Camada) -> Self {
        match &c.mixer {
            Mixer::Gdn(_) => Estado::Gdn {
                conv: vec![0.0; c.d.conv_canais() * (c.d.d_conv - 1)],
                ssm: vec![0.0; c.d.n_v_heads * c.d.head_v * c.d.head_k],
            },
            Mixer::Atn(_) => Estado::Atn { k: Vec::new(), v: Vec::new(), n: 0 },
        }
    }

    /// Volta ao estado de uma sequência nova.
    pub fn reset(&mut self) {
        match self {
            Estado::Gdn { conv, ssm } => {
                conv.iter_mut().for_each(|v| *v = 0.0);
                ssm.iter_mut().for_each(|v| *v = 0.0);
            }
            Estado::Atn { k, v, n } => {
                k.clear();
                v.clear();
                *n = 0;
            }
        }
    }

    /// Quantos tokens a atenção já guardou (0 para GDN, que não tem posição).
    pub fn posicoes(&self) -> usize {
        match self {
            Estado::Atn { n, .. } => *n,
            Estado::Gdn { .. } => 0,
        }
    }
}

impl Camada {
    /// Lê da camada `il` só os tensores dela. Erro (nunca pânico) se algum falta, tem tipo ou dims inesperados, ou se há NaN/Inf
    /// nos pesos F32.
    pub fn carrega(conj: &ConjuntoGguf, p: &ParamsQwen35Moe, il: u32) -> Res<Self> {
        if il >= p.camadas_sem_mtp() {
            return Err(erro(format!("camada {il} não é do tronco (são {})", p.camadas_sem_mtp())));
        }
        let recorrente = p.camada_recorrente(il).map_err(|e| erro(e.to_string()))?;
        let u = |x: u32| x as usize;
        let head_dim = u(p.key_length);
        let secs = &p.rope_dimension_sections;
        if secs.len() != 4 {
            return Err(erro(format!("rope.dimension_sections com {} valores (esperado 4)", secs.len())));
        }
        let d = Dims {
            n_embd: u(p.embedding_length),
            n_head: u(p.head_count),
            n_head_kv: u(p.head_count_kv),
            head_dim,
            n_rot: u(p.rope_dimension_count),
            rope_base: p.rope_freq_base as f32,
            rope_sections: [u(secs[0]), u(secs[1]), u(secs[2]), u(secs[3])],
            eps: p.rms_eps as f32,
            n_expert: u(p.expert_count),
            n_usados: u(p.expert_used_count),
            n_ff_exp: u(p.expert_feed_forward_length),
            n_ff_shexp: u(p.expert_shared_feed_forward_length),
            d_conv: u(p.ssm_conv_kernel),
            d_inner: u(p.ssm_inner_size),
            head_k: u(p.ssm_state_size),
            n_k_heads: u(p.ssm_group_count),
            n_v_heads: u(p.ssm_time_step_rank),
            head_v: if p.ssm_time_step_rank == 0 { 0 } else { u(p.ssm_inner_size / p.ssm_time_step_rank) },
        };
        if d.n_head == 0 || d.n_head_kv == 0 || d.n_head % d.n_head_kv != 0 || d.n_rot % 2 != 0 || d.n_rot > d.head_dim {
            return Err(erro("dimensões de atenção incoerentes"));
        }
        if d.n_k_heads == 0 || d.n_v_heads % d.n_k_heads != 0 || d.head_k != d.head_v || d.d_conv < 2 || d.n_usados == 0 || d.n_usados > d.n_expert {
            return Err(erro("dimensões do GDN/MoE incoerentes"));
        }
        if d.rope_sections.iter().sum::<usize>() == 0 || d.rope_sections.iter().sum::<usize>() > d.n_rot / 2 {
            return Err(erro("setores do RoPE incoerentes"));
        }
        let n = |s: &str| format!("blk.{il}.{s}");
        let e = d.n_embd as u64;
        let attn_norm = carrega_f32(conj, &n("attn_norm.weight"), &[e])?;
        let post_norm = carrega_f32(conj, &n("post_attention_norm.weight"), &[e])?;
        let mixer = if recorrente {
            let nv = d.n_v_heads as u64;
            Mixer::Gdn(Gdn {
                qkv: carrega_q8(conj, &n("attn_qkv.weight"), d.n_embd, d.conv_canais(), 1)?,
                gate: carrega_q8(conj, &n("attn_gate.weight"), d.n_embd, d.d_inner, 1)?,
                ssm_a: carrega_f32(conj, &n("ssm_a"), &[nv])?,
                alpha: carrega_f32(conj, &n("ssm_alpha.weight"), &[e, nv])?,
                beta: carrega_f32(conj, &n("ssm_beta.weight"), &[e, nv])?,
                conv1d: carrega_f32(conj, &n("ssm_conv1d.weight"), &[d.d_conv as u64, d.conv_canais() as u64])?,
                dt_bias: carrega_f32(conj, &n("ssm_dt.bias"), &[nv])?,
                norm: carrega_f32(conj, &n("ssm_norm.weight"), &[d.head_v as u64])?,
                out: carrega_q8(conj, &n("ssm_out.weight"), d.d_inner, d.n_embd, 1)?,
            })
        } else {
            Mixer::Atn(Atn {
                q: carrega_q8(conj, &n("attn_q.weight"), d.n_embd, d.n_head * d.head_dim * 2, 1)?,
                k: carrega_q8(conj, &n("attn_k.weight"), d.n_embd, d.n_head_kv * d.head_dim, 1)?,
                v: carrega_q8(conj, &n("attn_v.weight"), d.n_embd, d.n_head_kv * d.head_dim, 1)?,
                o: carrega_q8(conj, &n("attn_output.weight"), d.n_head * d.head_dim, d.n_embd, 1)?,
                q_norm: carrega_f32(conj, &n("attn_q_norm.weight"), &[d.head_dim as u64])?,
                k_norm: carrega_f32(conj, &n("attn_k_norm.weight"), &[d.head_dim as u64])?,
            })
        };
        let moe = Moe {
            router: carrega_f32(conj, &n("ffn_gate_inp.weight"), &[e, d.n_expert as u64])?,
            gate_exps: carrega_q8(conj, &n("ffn_gate_exps.weight"), d.n_embd, d.n_ff_exp, d.n_expert)?,
            up_exps: carrega_q8(conj, &n("ffn_up_exps.weight"), d.n_embd, d.n_ff_exp, d.n_expert)?,
            down_exps: carrega_q8(conj, &n("ffn_down_exps.weight"), d.n_ff_exp, d.n_embd, d.n_expert)?,
            gate_shexp: carrega_q8(conj, &n("ffn_gate_shexp.weight"), d.n_embd, d.n_ff_shexp, 1)?,
            up_shexp: carrega_q8(conj, &n("ffn_up_shexp.weight"), d.n_embd, d.n_ff_shexp, 1)?,
            down_shexp: carrega_q8(conj, &n("ffn_down_shexp.weight"), d.n_ff_shexp, d.n_embd, 1)?,
            gate_inp_shexp: carrega_f32(conj, &n("ffn_gate_inp_shexp.weight"), &[e])?,
        };
        Ok(Camada { il, d, attn_norm, post_norm, mixer, moe, kv_f16: false, emulado: false, lote: 1, lote_ffn: 1 })
    }

    /// Só teste e medição: liga o modo em que toda ativação Q8_0 é requantizada como no CPU do ggml (parcela (ii) do plano). O
    /// caminho do motor é o padrão (ativação em F32, decisão do G1c).
    ///
    /// O modo emulado reproduz também o resto do backend CPU do ggml (flash attention F16, FMA e ordem dos produtos, silu/exp/softmax
    /// polinomiais, tinyBLAS). Como o `mul_mat` do ggml depende do número de tokens processados juntos, quem usa o modo emulado
    /// PRECISA informar o lote da referência com [`Self::usa_lote_emulado`] (e, na última camada de um prefill, `usa_lote_ffn_emulado`);
    /// sem isso o padrão é lote 1 (decode) e o prefill não fecha bit a bit.
    pub fn usa_modo_emulado(&mut self, ligado: bool) {
        let m = &mut self.moe;
        let mut v: Vec<&mut Q8> = vec![&mut m.gate_exps, &mut m.up_exps, &mut m.down_exps, &mut m.gate_shexp, &mut m.up_shexp, &mut m.down_shexp];
        match &mut self.mixer {
            Mixer::Gdn(g) => v.extend([&mut g.qkv, &mut g.gate, &mut g.out]),
            Mixer::Atn(a) => v.extend([&mut a.q, &mut a.k, &mut a.v, &mut a.o]),
        }
        v.into_iter().for_each(|q| q.emulado = ligado);
        self.kv_f16 = ligado;
        self.emulado = ligado;
    }

    /// Só o arredondamento de K e V para F16 no cache, SEM nenhum caminho `*_ggml` (para a decisão de KV F16 no motor F32).
    pub fn usa_kv_f16(&mut self, ligado: bool) {
        self.kv_f16 = ligado;
    }

    /// `y = W x` em F32: o laço de sempre; no modo emulado, a conta do tinyBLAS (llamafile) do ggml para `m % 4 == 0`.
    fn mv_f32_m(&self, w: &[f32], x: &[f32], y: &mut [f32]) {
        self.mv_f32_lote(w, x, y, self.lote)
    }

    fn mv_f32_lote(&self, w: &[f32], x: &[f32], y: &mut [f32], lote: usize) {
        if !self.emulado {
            return mv_f32(w, x, y);
        }
        let tiny = lote >= 2 && y.len() % 4 == 0;
        for (r, yr) in y.iter_mut().enumerate() {
            let linha = &w[r * x.len()..(r + 1) * x.len()];
            // o llamafile só atua com n >= 2 e m % 4 == 0; fora disso, `ggml_vec_dot_f32`
            *yr = if tiny { dot_tinyblas(linha, x) } else { dot_f32_ggml(linha, x) };
        }
    }

    /// Só modo emulado: tamanho do lote da referência (o prefill de `n` tokens usa tinyBLAS nos produtos F32; o decode de 1 token usa
    /// `vec_dot_f32`). O padrão é 1.
    pub fn usa_lote_emulado(&mut self, n: usize) {
        self.lote = n.max(1);
        self.lote_ffn = self.lote;
    }

    /// Só modo emulado: lote da FFN, quando difere do lote do mixer (última camada do prefill).
    pub fn usa_lote_ffn_emulado(&mut self, n: usize) {
        self.lote_ffn = n.max(1);
    }

    pub fn n_embd(&self) -> usize {
        self.d.n_embd
    }

    pub fn eh_recorrente(&self) -> bool {
        matches!(self.mixer, Mixer::Gdn(_))
    }

    /// Um token: `x` (entrada da camada, `n_embd` valores) vira a saída da camada. `pos` é a posição absoluta do token; a atenção
    /// exige que seja igual ao número de tokens já no KV cache (cache contíguo, sem salto); o GDN a ignora.
    pub fn forward_token(&self, pool: &Pool, estado: &mut Estado, x: &mut [f32], pos: usize) -> Res<()> {
        self.forward_impl(pool, estado, x, pos, None)
    }

    /// Como [`Self::forward_token`], registrando os intermediários em `traco`.
    pub fn forward_token_traco(&self, pool: &Pool, estado: &mut Estado, x: &mut [f32], pos: usize, traco: &mut Traco) -> Res<()> {
        self.forward_impl(pool, estado, x, pos, Some(traco))
    }

    /// `n` tokens seguidos (`xs` tem `n * n_embd` valores, sobrescritos pelas saídas), a partir da posição `pos0`. É só o laço de
    /// `forward_token`: o resultado do token `N` não depende de como a sequência foi fatiada.
    pub fn forward_seq(&self, pool: &Pool, estado: &mut Estado, xs: &mut [f32], pos0: usize) -> Res<()> {
        let e = self.d.n_embd;
        if xs.len() % e != 0 {
            return Err(erro(format!("sequência de {} valores não é múltipla de {e}", xs.len())));
        }
        for (t, x) in xs.chunks_exact_mut(e).enumerate() {
            self.forward_token(pool, estado, x, pos0 + t)?;
        }
        Ok(())
    }

    fn forward_impl(&self, pool: &Pool, estado: &mut Estado, x: &mut [f32], pos: usize, mut traco: Option<&mut Traco>) -> Res<()> {
        let d = &self.d;
        if x.len() != d.n_embd {
            return Err(erro(format!("entrada com {} valores (esperado {})", x.len(), d.n_embd)));
        }
        confere_finito("entrada", x)?;
        let mut reg = |nome: &'static str, v: &[f32]| {
            if let Some(t) = traco.as_deref_mut() {
                t.push((nome, v.to_vec()));
            }
        };
        let mut xn = vec![0f32; d.n_embd];
        rms_norm(x, Some(&self.attn_norm), d.eps, &mut xn);
        reg("attn_norm", &xn);
        let mut saida = vec![0f32; d.n_embd];
        match (&self.mixer, &mut *estado) {
            (Mixer::Gdn(g), Estado::Gdn { conv, ssm }) => self.gdn(pool, g, conv, ssm, &xn, &mut saida, &mut reg)?,
            (Mixer::Atn(a), Estado::Atn { k, v, n }) => self.atencao(pool, a, k, v, n, &xn, pos, &mut saida, &mut reg)?,
            _ => return Err(erro("Estado de outro tipo de camada")),
        }
        confere_finito("saída do mixer", &saida)?;
        let x1: Vec<f32> = x.iter().zip(&saida).map(|(a, b)| a + b).collect();
        reg("attn_residual", &x1);
        let mut xn2 = vec![0f32; d.n_embd];
        rms_norm(&x1, Some(&self.post_norm), d.eps, &mut xn2);
        reg("attn_post_norm", &xn2);
        let ffn = self.ffn_impl(pool, &xn2, &mut reg)?;
        for i in 0..d.n_embd {
            x[i] = ffn[i] + x1[i];
        }
        confere_finito("l_out", x)?;
        reg("l_out", x);
        Ok(())
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Gated DeltaNet, um token

    #[allow(clippy::too_many_arguments)]
    fn gdn(&self, pool: &Pool, g: &Gdn, conv: &mut [f32], ssm: &mut [f32], xn: &[f32], saida: &mut [f32], reg: &mut dyn FnMut(&'static str, &[f32])) -> Res<()> {
        let d = &self.d;
        let canais = d.conv_canais();
        let mut qkv = vec![0f32; canais];
        g.qkv.mv(pool, 0, xn, &mut qkv)?;
        let mut z = vec![0f32; d.d_inner];
        g.gate.mv(pool, 0, xn, &mut z)?;
        reg("lastro.z", &z);
        let mut beta = vec![0f32; d.n_v_heads];
        self.mv_f32_m(&g.beta, xn, &mut beta);
        beta.iter_mut().for_each(|b| *b = sigmoide(*b));
        reg("lastro.beta_sigmoid", &beta);
        let mut alpha = vec![0f32; d.n_v_heads];
        self.mv_f32_m(&g.alpha, xn, &mut alpha);
        reg("lastro.alpha", &alpha);
        // gate = softplus(alpha + dt_bias) * ssm_a  (ssm_a já guarda -exp(A_log))
        let gate: Vec<f32> = (0..d.n_v_heads).map(|h| { let x = alpha[h] + g.dt_bias[h]; softplus(x) * g.ssm_a[h] }).collect();

        reg("lastro.gate", &gate);
        // convolução causal: janela = [estado (d_conv-1), token novo], pesos `conv1d[canal][i]`, depois SiLU
        let ds = d.d_conv - 1;
        let mut conv_out = vec![0f32; canais];
        let mut conv_raw = vec![0f32; canais];
        for c in 0..canais {
            let est = &mut conv[c * ds..(c + 1) * ds];
            let w = &g.conv1d[c * d.d_conv..(c + 1) * d.d_conv];
            let mut s = 0f32;
            // (o `ssm_conv` do ggml soma em sequência sem FMA: medido, com FMA o `new_state` piora)
            for i in 0..ds {
                s += est[i] * w[i];
            }
            s += qkv[c] * w[ds];
            conv_raw[c] = s;
            conv_out[c] = if self.emulado { silu_ggml(s) } else { silu(s) };
            est.copy_within(1.., 0);
            est[ds - 1] = qkv[c];
        }
        reg("lastro.conv_raw", &conv_raw);
        reg("lastro.conv_silu", &conv_out);
        // o estado novo da convolução, no layout do dump (`[canal][d_conv-1]`)
        reg("conv_state_last", conv);

        let nk = d.n_k_heads * d.head_k;
        let (qs, resto) = conv_out.split_at_mut(nk);
        let (ks, vs) = resto.split_at_mut(nk);
        for h in 0..d.n_k_heads {
            l2_gdn(&mut qs[h * d.head_k..(h + 1) * d.head_k], d.eps);
            l2_gdn(&mut ks[h * d.head_k..(h + 1) * d.head_k], d.eps);
        }
        let escala = 1.0 / (d.head_k as f32).sqrt();
        let sv = d.head_v;
        let mut gdn_out = vec![0f32; d.n_v_heads * sv];
        let mut delta = vec![0f32; sv];
        for h in 0..d.n_v_heads {
            let hk = h % d.n_k_heads;
            let q = &qs[hk * d.head_k..(hk + 1) * d.head_k];
            let k = &ks[hk * d.head_k..(hk + 1) * d.head_k];
            let v = &vs[h * sv..(h + 1) * sv];
            let est = &mut ssm[h * sv * d.head_k..(h + 1) * sv * d.head_k];
            let eg = gate[h].exp();
            est.iter_mut().for_each(|s| *s *= eg);
            // `dot` e `mad`: no modo emulado, as contas do ggml (AVX2 + FMA); no caminho do motor, as de sempre
            let dot = |a: &[f32], b: &[f32]| if self.emulado { dot_f32_ggml(a, b) } else { dot_f32(a, b) };
            for j in 0..sv {
                let linha = &est[j * d.head_k..(j + 1) * d.head_k];
                delta[j] = (v[j] - dot(linha, k)) * beta[h];
            }
            for j in 0..sv {
                let linha = &mut est[j * d.head_k..(j + 1) * d.head_k];
                for i in 0..d.head_k {
                    linha[i] = if self.emulado { k[i].mul_add(delta[j], linha[i]) } else { linha[i] + k[i] * delta[j] };
                }
            }
            for j in 0..sv {
                gdn_out[h * sv + j] = dot(&est[j * d.head_k..(j + 1) * d.head_k], q) * escala;
            }
        }
        reg("attn_output", &gdn_out);
        reg("new_state", ssm);
        // norma com porta: rms(out_h) * ssm_norm * silu(z)
        let mut gn = vec![0f32; d.d_inner];
        for h in 0..d.n_v_heads {
            rms_norm(&gdn_out[h * sv..(h + 1) * sv], Some(&g.norm), d.eps, &mut gn[h * sv..(h + 1) * sv]);
        }
        for i in 0..d.d_inner {
            gn[i] *= if self.emulado { silu_ggml(z[i]) } else { silu(z[i]) };
        }
        g.out.mv(pool, 0, &gn, saida)?;
        reg("linear_attn_out", saida);
        Ok(())
    }

    // -----------------------------------------------------------------------------------------------------------------
    // Atenção com porta, um token

    #[allow(clippy::too_many_arguments)]
    fn atencao(
        &self,
        pool: &Pool,
        a: &Atn,
        kc: &mut Vec<f32>,
        vc: &mut Vec<f32>,
        n: &mut usize,
        xn: &[f32],
        pos: usize,
        saida: &mut [f32],
        reg: &mut dyn FnMut(&'static str, &[f32]),
    ) -> Res<()> {
        let d = &self.d;
        if pos != *n {
            return Err(erro(format!("posição {pos} com {} tokens no KV cache (o cache é contíguo)", *n)));
        }
        let hd = d.head_dim;
        let mut qfull = vec![0f32; d.n_head * hd * 2];
        a.q.mv(pool, 0, xn, &mut qfull)?;
        let mut kk = vec![0f32; d.n_head_kv * hd];
        a.k.mv(pool, 0, xn, &mut kk)?;
        let mut vv = vec![0f32; d.n_head_kv * hd];
        a.v.mv(pool, 0, xn, &mut vv)?;
        let mut q = vec![0f32; d.n_head * hd];
        let mut porta = vec![0f32; d.n_head * hd];
        for h in 0..d.n_head {
            let src = &qfull[h * hd * 2..(h + 1) * hd * 2];
            rms_norm(&src[..hd], Some(&a.q_norm), d.eps, &mut q[h * hd..(h + 1) * hd]);
            porta[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
        }
        let mut k = vec![0f32; d.n_head_kv * hd];
        for h in 0..d.n_head_kv {
            rms_norm(&kk[h * hd..(h + 1) * hd], Some(&a.k_norm), d.eps, &mut k[h * hd..(h + 1) * hd]);
        }
        let cos_sin = self.rope_cache(pos);
        for h in 0..d.n_head {
            rope_aplica(&mut q[h * hd..(h + 1) * hd], d.n_rot, &cos_sin, self.emulado);
        }
        for h in 0..d.n_head_kv {
            rope_aplica(&mut k[h * hd..(h + 1) * hd], d.n_rot, &cos_sin, self.emulado);
        }
        if self.kv_f16 {
            k.iter_mut().chain(vv.iter_mut()).for_each(|x| *x = cutile::half::f16::from_f32(*x).to_f32());
        }
        kc.extend_from_slice(&k);
        vc.extend_from_slice(&vv);
        *n += 1;
        let nt = *n;
        let kv_dim = d.n_head_kv * hd;
        let rep = d.n_head / d.n_head_kv;
        let escala = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0f32; d.n_head * hd];
        let mut sc = vec![0f32; nt];
        for h in 0..d.n_head {
            let hk = h / rep;
            let qh = &q[h * hd..(h + 1) * hd];
            if self.emulado {
                // modo emulado: o caminho do ggml (flash attention F16 no CPU)
                let o = fa_f16_ggml(qh, kc, vc, nt, kv_dim, hk, hd, escala);
                att[h * hd..(h + 1) * hd].copy_from_slice(&o);
                continue;
            }
            for t in 0..nt {
                sc[t] = dot_f32(qh, &kc[t * kv_dim + hk * hd..t * kv_dim + (hk + 1) * hd]) * escala;
            }
            softmax(&mut sc);
            let o = &mut att[h * hd..(h + 1) * hd];
            for t in 0..nt {
                let vt = &vc[t * kv_dim + hk * hd..t * kv_dim + (hk + 1) * hd];
                for i in 0..hd {
                    o[i] += sc[t] * vt[i];
                }
            }
        }
        for i in 0..att.len() {
            att[i] *= sigmoide(porta[i]);
        }
        a.o.mv(pool, 0, &att, saida)?;
        reg("attn_output", saida);
        Ok(())
    }

    /// `[cos, sin]` por par `i0/2`, com a regra do `ggml_mrope_cache_init` (IMRoPE): `theta` acumula `theta_scale` por par; as
    /// posições t/h/w são `pos` e a extra é 0 (texto).
    fn rope_cache(&self, pos: usize) -> Vec<(f32, f32)> {
        let d = &self.d;
        let theta_scale = d.rope_base.powf(-2.0 / d.n_rot as f32);
        let sect_dims: usize = d.rope_sections.iter().sum();
        let (mut tt, mut th, mut tw, mut te) = (pos as f32, pos as f32, pos as f32, 0f32);
        let s = d.rope_sections;
        let mut out = Vec::with_capacity(d.n_rot / 2);
        for i0 in (0..d.n_rot).step_by(2) {
            let sector = (i0 / 2) % sect_dims;
            let theta = if sector % 3 == 1 && sector < 3 * s[1] {
                th
            } else if sector % 3 == 2 && sector < 3 * s[2] {
                tw
            } else if sector % 3 == 0 && sector < 3 * s[0] {
                tt
            } else {
                te
            };
            out.push((theta.cos(), theta.sin()));
            tt *= theta_scale;
            th *= theta_scale;
            tw *= theta_scale;
            te *= theta_scale;
        }
        out
    }

    // -----------------------------------------------------------------------------------------------------------------
    // MoE + shared expert

    /// Só a FFN (MoE com shared expert) sobre `xn`, a entrada já normalizada (`attn_post_norm`). Devolve `ffn_out`.
    pub fn ffn(&self, pool: &Pool, xn: &[f32], traco: Option<&mut Traco>) -> Res<Vec<f32>> {
        let mut traco = traco;
        let mut reg = |nome: &'static str, v: &[f32]| {
            if let Some(t) = traco.as_deref_mut() {
                t.push((nome, v.to_vec()));
            }
        };
        self.ffn_impl(pool, xn, &mut reg)
    }

    fn ffn_impl(&self, pool: &Pool, xn: &[f32], reg: &mut dyn FnMut(&'static str, &[f32])) -> Res<Vec<f32>> {
        let d = &self.d;
        let m = &self.moe;
        if xn.len() != d.n_embd {
            return Err(erro("entrada da FFN com tamanho errado"));
        }
        let mut probs = vec![0f32; d.n_expert];
        self.mv_f32_lote(&m.router, xn, &mut probs, self.lote_ffn);
        if self.emulado {
            softmax_ggml(&mut probs);
        } else {
            softmax(&mut probs);
        }
        confere_finito("probabilidades do roteador", &probs)?;
        reg("lastro.ffn_moe_probs", &probs);
        // top-k decrescente; empate fica com o índice menor
        let mut ordem: Vec<usize> = (0..d.n_expert).collect();
        ordem.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        let ids = &ordem[..d.n_usados];
        let mut pesos: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();
        reg("ffn_moe_topk", &ids.iter().map(|&i| i as f32).collect::<Vec<_>>());
        reg("ffn_moe_weights", &pesos);
        // `sum_rows` do ggml acumula em F64 (`ggml_vec_sum_f32`); o caminho do motor segue em F32
        let soma = if self.emulado { (pesos.iter().map(|&p| p as f64).sum::<f64>() as f32).max(6.103515625e-5) } else { pesos.iter().sum::<f32>().max(6.103515625e-5) };
        pesos.iter_mut().for_each(|p| *p /= soma);
        reg("ffn_moe_weights_norm", &pesos);

        let mut acc = vec![0f32; d.n_embd];
        let mut g = vec![0f32; d.n_ff_exp];
        let mut u = vec![0f32; d.n_ff_exp];
        let mut dn = vec![0f32; d.n_embd];
        for (slot, &e) in ids.iter().enumerate() {
            m.gate_exps.mv(pool, e, xn, &mut g)?;
            m.up_exps.mv(pool, e, xn, &mut u)?;
            for i in 0..d.n_ff_exp {
                g[i] = if self.emulado { silu_ggml(g[i]) } else { silu(g[i]) } * u[i];
            }
            m.down_exps.mv(pool, e, &g, &mut dn)?;
            for i in 0..d.n_embd {
                if slot == 0 {
                    acc[i] = dn[i] * pesos[slot];
                } else {
                    acc[i] += dn[i] * pesos[slot];
                }
            }
        }
        reg("lastro.ffn_moe_out", &acc);
        let mut sg = vec![0f32; d.n_ff_shexp];
        let mut su = vec![0f32; d.n_ff_shexp];
        m.gate_shexp.mv(pool, 0, xn, &mut sg)?;
        m.up_shexp.mv(pool, 0, xn, &mut su)?;
        for i in 0..d.n_ff_shexp {
            sg[i] = if self.emulado { silu_ggml(sg[i]) } else { silu(sg[i]) } * su[i];
        }
        let mut sh = vec![0f32; d.n_embd];
        m.down_shexp.mv(pool, 0, &sg, &mut sh)?;
        let porta = sigmoide(if self.emulado { dot_f32_ggml(&m.gate_inp_shexp, xn) } else { dot_f32(&m.gate_inp_shexp, xn) });
        sh.iter_mut().for_each(|v| *v *= porta);
        reg("ffn_shexp_gated", &sh);
        let out: Vec<f32> = acc.iter().zip(&sh).map(|(a, b)| a + b).collect();
        confere_finito("ffn_out", &out)?;
        reg("ffn_out", &out);
        Ok(out)
    }
}

/// Rotação dos pares `(i, i + n_rot/2)` das `n_rot` primeiras dimensões da cabeça (`GGML_ROPE_TYPE_IMROPE`); o resto não muda.
fn rope_aplica(cabeca: &mut [f32], n_rot: usize, cos_sin: &[(f32, f32)], emulado: bool) {
    let meio = n_rot / 2;
    for (ic, &(c, s)) in cos_sin.iter().enumerate() {
        let (x0, x1) = (cabeca[ic], cabeca[ic + meio]);
        // modo emulado: o GCC contrai `x0*c - x1*s` e `x0*s + x1*c` em FMA no `rotate_pairs` do ggml (confirmado contra o dump do p2)
        let (a, b) = if emulado { (x0.mul_add(c, -(x1 * s)), x0.mul_add(s, x1 * c)) } else { (x0 * c - x1 * s, x0 * s + x1 * c) };
        cabeca[ic] = a;
        cabeca[ic + meio] = b;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Só modo emulado: flash attention F16 do CPU do ggml (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`), caminho AVX2 (F32Cx8)

use cutile::half::f16 as F16;

#[inline]
fn f16_arred(x: f32) -> f32 {
    F16::from_f32(x).to_f32()
}

/// `ggml_vec_dot_f16` com SIMD AVX2/F16C/FMA: 4 acumuladores de 8 lanes (passo 32), `fmadd` em F32 sobre os F16 convertidos, redução
/// `x0 += x2, x1 += x3; x0 += x1`, soma das metades alta e baixa e dois `hadd`. Os restos (n % 32) entram em F64 no fim, como no ggml.
fn dot_f16_ggml(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    let np = n & !31;
    let mut sum = [[0f32; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, sj) in sum.iter_mut().enumerate() {
            for l in 0..8 {
                sj[l] = x[i + j * 8 + l].mul_add(y[i + j * 8 + l], sj[l]);
            }
        }
    }
    for l in 0..8 {
        sum[0][l] += sum[2][l];
        sum[1][l] += sum[3][l];
    }
    for l in 0..8 {
        sum[0][l] += sum[1][l];
    }
    let t0: Vec<f32> = (0..4).map(|l| sum[0][l] + sum[0][l + 4]).collect();
    let (a, b) = (t0[0] + t0[1], t0[2] + t0[3]);
    let mut sumf = (a + b) as f64;
    for i in np..n {
        sumf += (x[i] * y[i]) as f64;
    }
    sumf as f32
}

/// Uma cabeça de Q contra o cache (K e V já arredondados para F16): Q em F16, softmax online com o acumulador VKQ em F16
/// (`ggml_vec_scale_f16` e `ggml_vec_mad_f16`: conta em F32, arredonda a cada passo para F16), S em F32, divisão final por S.
#[allow(clippy::too_many_arguments)]
fn fa_f16_ggml(qh: &[f32], kc: &[f32], vc: &[f32], nt: usize, kv_dim: usize, hk: usize, hd: usize, escala: f32) -> Vec<f32> {
    let q16: Vec<f32> = qh.iter().map(|&v| f16_arred(v)).collect();
    let mut vkq = vec![0f32; hd]; // valores F16 guardados em f32
    let (mut m, mut s_soma) = (f32::NEG_INFINITY, 0f32);
    for t in 0..nt {
        let k = &kc[t * kv_dim + hk * hd..t * kv_dim + (hk + 1) * hd];
        let v = &vc[t * kv_dim + hk * hd..t * kv_dim + (hk + 1) * hd];
        let s = dot_f16_ggml(k, &q16) * escala;
        let (mut ms, mut vs) = (1.0f32, 1.0f32);
        if s > m {
            ms = (m - s).exp();
            m = s;
            vkq.iter_mut().for_each(|y| *y = f16_arred(*y * ms));
        } else {
            vs = (s - m).exp();
        }
        for (y, &x) in vkq.iter_mut().zip(v) {
            *y = f16_arred(x.mul_add(vs, *y));
        }
        // `S = S*ms + vs` do ggml: o GCC contrai em FMA
        s_soma = s_soma.mul_add(ms, vs);
    }
    let s_inv = if s_soma == 0.0 { 0.0 } else { 1.0 / s_soma };
    vkq.iter().map(|&y| y * s_inv).collect()
}

/// `ggml_vec_dot_f32` com AVX2+FMA: 4 acumuladores de 8 lanes (passo 32) com `fmadd`, a mesma redução do F16, e o resto (n % 32) somado
/// elemento a elemento no fim. Só modo emulado.
fn dot_f32_ggml(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    let np = n & !31;
    let mut sum = [[0f32; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, sj) in sum.iter_mut().enumerate() {
            for l in 0..8 {
                sj[l] = x[i + j * 8 + l].mul_add(y[i + j * 8 + l], sj[l]);
            }
        }
    }
    for l in 0..8 {
        sum[0][l] += sum[2][l];
        sum[1][l] += sum[3][l];
    }
    for l in 0..8 {
        sum[0][l] += sum[1][l];
    }
    let t0: Vec<f32> = (0..4).map(|l| sum[0][l] + sum[0][l + 4]).collect();
    let mut sumf = (t0[0] + t0[1]) + (t0[2] + t0[3]);
    for i in np..n {
        sumf += x[i] * y[i];
    }
    sumf
}

/// `ggml_v_expf` (AVX2+FMA), por lane: aproximação polinomial do ggml, não o `expf` da libm. Só modo emulado.
fn expf_ggml(x: f32) -> f32 {
    let f = f32::from_bits;
    let r = f(0x4b400000);
    let z = x.mul_add(f(0x3fb8aa3b), r);
    let n = z - r;
    let b = (-n).mul_add(f(0x35bfbe8e), (-n).mul_add(f(0x3f317200), x));
    let e = z.to_bits() << 23;
    let k = f(e.wrapping_add(1.0f32.to_bits()));
    let c = n.abs() > 126.0;
    let u = b * b;
    let p = (f(0x3c072010).mul_add(b, f(0x3d2b9f17))).mul_add(u, f(0x3e2aaf33).mul_add(b, f(0x3efffedb)));
    let j = p.mul_add(u, f(0x3f7ffff6) * b);
    if !c {
        return j.mul_add(k, k);
    }
    let g: u32 = if n <= 0.0 { 0x82000000 } else { 0 };
    let s1 = f(g.wrapping_add(0x7f000000));
    let s2 = f(e.wrapping_sub(g));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        s2.mul_add(j, s2) * s1
    }
}

/// `ggml_v_silu` (AVX2): `x / (1 + expf_ggml(-x))`. Só modo emulado.
fn silu_ggml(x: f32) -> f32 {
    x / (1.0 + expf_ggml(0.0 - x))
}

/// Produto de uma linha do `tinyBLAS` (llamafile, AVX2): um acumulador de 8 lanes com `fmadd` em passos de 8, resto parcial,
/// depois `hsum` ((l0+l4 + l2+l6) + (l1+l5 + l3+l7)). Só modo emulado, para matrizes com `m % 4 == 0`.
fn dot_tinyblas(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len();
    let np = n & !7;
    let mut acc = [0f32; 8];
    for i in (0..np).step_by(8) {
        for l in 0..8 {
            acc[l] = x[i + l].mul_add(y[i + l], acc[l]);
        }
    }
    if np < n {
        for l in 0..(n - np) {
            acc[l] = x[np + l].mul_add(y[np + l], acc[l]);
        }
    }
    let t: Vec<f32> = (0..4).map(|l| acc[l + 4] + acc[l]).collect();
    let u0 = t[0] + t[2];
    let u1 = t[1] + t[3];
    u0 + u1
}

/// `ggml_vec_soft_max_f32` com AVX2: `expf_ggml(x - max)` em blocos de 8, soma de cada bloco por `hsum` e das somas em F64, depois
/// multiplica por `(1/soma) as f32`. Só modo emulado.
fn softmax_ggml(x: &mut [f32]) {
    let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut soma = 0f64;
    let n8 = x.len() & !7;
    for blk in x[..n8].chunks_exact_mut(8) {
        for v in blk.iter_mut() {
            *v = expf_ggml(*v - mx);
        }
        let t: Vec<f32> = (0..4).map(|l| blk[l + 4] + blk[l]).collect();
        soma += ((t[0] + t[2]) + (t[1] + t[3])) as f64;
    }
    for v in x[n8..].iter_mut() {
        *v = (*v - mx).exp();
        soma += *v as f64;
    }
    let inv = (1.0 / soma) as f32;
    x.iter_mut().for_each(|v| *v *= inv);
}
