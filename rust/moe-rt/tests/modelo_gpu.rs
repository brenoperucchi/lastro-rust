//! G4d2: MODELO completo do Qwen3.5 na GPU (`moe_rt::modelo_gpu`: embedding, 40 camadas ENCADEADAS, `output_norm`, `lm_head`), prefill e 4 passos de
//! decode FORÇADOS com os ids do llama.cpp, nos casos p1, p2 e p4, contra (C) o CPU F32 de `qwen35_modelo::Modelo` e (D) o dump do llama.cpp.
//! Critério: `qual-runs/G4D2-MODELO-GPU-20261115/CRITERIO.md`.
//!
//! Papéis (todos se declaram ignorados sem as variáveis; `LASTRO_EXIGE_MODELOS=1` vira falha):
//! 1. `g4d2_gera_referencia_cpu` (CPU, SEM GPU, `#[ignore]`): roda o `Modelo` F32 sobre p1, p2 e p4 (prefill numa chamada, depois os passos forçados) e grava em
//!    `LASTRO_G4D2_REF/<caso>/` o embedding, por camada `l_out`, probabilidades e top-8 do roteador (`tok.bin`), `result_norm` e logits de cada passo
//!    (`passo.bin`) e os ids de entrada (`tokens.bin`). Em p1 e p2 (e só neles) grava a calibração (`LASTRO_G4D2_CALIB`): erro do CPU contra um oráculo f64 do
//!    MODELO inteiro (40 camadas encadeadas em f64, com os ids de experts do CPU, `output_norm` e `lm_head` em f64) e contra o dump. Em p4 NÃO compara nada.
//! 2. `gpu_modelo_forward_contra_cpu_e_dump` (GPU, `#[ignore]`, só com `LASTRO_GPU_TESTES=1`): o veredito.
//! 3. `gpu_modelo_erros_e_determinismo` (GPU, `#[ignore]`): recusas, falha no meio do forward, `reset` e bits iguais em duas passagens.
//! Os testes sem prefixo `gpu_` e sem `#[ignore]` rodam em CPU sempre.
use moe_rt::atn_gpu::{rope_tabela, DimsAtn, PesosAtn};
use moe_rt::cache_experts::*;
use moe_rt::camada_gpu::{PesosCamada, PesosMixer};
use moe_rt::gdn_gpu::{DimsGdn, PesosGdn};
use moe_rt::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use moe_rt::modelo_gpu::{top1_top2, DimsModelo, ErroModeloGpu, ModeloGpu, PesosModelo};
use moe_rt::moe_gpu::{DimsMoe, PesosMoe};
use moe_rt::orcamento_g4::FormatoKv;
use moe_rt::quant::{bytes_linha_q8_0, dequantiza_linha_q8_0, f32_de_bytes};
use moe_rt::qwen35_modelo::Modelo;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const D: usize = 2048;
const NV: usize = 32;
const NK: usize = 16;
const HEAD: usize = 128;
const DI: usize = NV * HEAD;
const C: usize = DI + 2 * NK * HEAD;
const DCONV: usize = 4;
const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const QD: usize = NH * HD;
const KVD: usize = NKV * HD;
const NROT: usize = 64;
const SECOES: [usize; 4] = [11, 11, 10, 0];
const NE: usize = 128;
const NU: usize = 8;
const NFF: usize = 512;
const NSH: usize = 512;
const NCAM: usize = 40;
const VOCAB: usize = 248_320;
const INTERVALO_ATENCAO: usize = 4;
/// Posições do KV da GPU por camada de atenção (múltiplo de 64; o maior caso, p2, tem 53 + 4 = 57).
const MAX_LEN: usize = 64;
/// Tokens por caso (prompt + 4 decodes): p1 5+4, p2 53+4, p4 37+4.
const TOKENS_CASOS: [(&str, usize); 3] = [("p1", 9), ("p2", 57), ("p4", 41)];
const TOKENS_TOTAL: usize = 9 + 57 + 41;
const PASSOS_TOTAL: usize = 3 * 5;
const TOKENS_CAMADA: usize = NCAM * TOKENS_TOTAL;
/// Contra o CPU: `l_out` e `topk_ids` por (token, camada); embedding contra o CPU e contra o dump por token; por passo, 4 operadores contra o CPU e 4 contra o
/// dump (`result_norm`, `logits`, `logit_abs`, `argmax`).
const MEDIDAS_ESPERADAS: usize = 2 * TOKENS_TOTAL + 2 * TOKENS_CAMADA + 8 * PASSOS_TOTAL;
/// Registro por token do `tok.bin`: embedding e, por camada, `l_out`, probabilidades e ids (f32).
const REC_CAM: usize = D + NE + NU;
const REC_TOK: usize = D + NCAM * REC_CAM;
/// Registro por passo do `passo.bin`: `result_norm` e logits.
const REC_PASSO: usize = D + VOCAB;

/// Piso do limite em L2 relativo e em erro absoluto de probabilidade: o mesmo de G2d e G4a a G4d1.
const ATOL: f64 = 1e-6;
/// Piso do limite em erro ABSOLUTO de logit (valores da ordem de 10 a 20, `ulp` de 1e-6 a 2e-6; escolhido antes de qualquer dado de calibração).
const ATOL_LOGIT: f64 = 1e-5;
/// Fator sobre a calibração CPU contra o dump (o mesmo de G2d e G4a a G4d1).
const K_D: f64 = 2.0;
/// Fator sobre a calibração CPU contra o oráculo f64 (o mesmo de G4a a G4d1).
const K_C: f64 = 8.0;

// -------------------------------------------------------------------------------------------------------------------------------
// Entradas

fn exige() -> bool {
    std::env::var("LASTRO_EXIGE_MODELOS").as_deref() == Ok("1")
}

fn home_testes() -> PathBuf {
    std::env::var_os("LASTRO_TESTES_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/lastro-testes"))
}

fn dump_dir(caso: &str) -> PathBuf {
    std::env::var_os(format!("G1_DUMP_{}", caso.to_uppercase())).map(PathBuf::from).unwrap_or_else(|| home_testes().join(format!("g1-{caso}")))
}

fn le_dump(dir: &Path, nome: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let shape = std::fs::read_to_string(dir.join(format!("{nome}.shape"))).map_err(|e| format!("{nome}.shape: {e}"))?;
    let campo = |k: &str| -> Result<String, String> { shape.split_whitespace().find_map(|t| t.strip_prefix(k)).map(|s| s.to_string()).ok_or_else(|| format!("{nome}: campo {k} ausente")) };
    let tipo = campo("type=")?;
    let nums = |s: String| -> Result<Vec<usize>, String> { s.split(',').map(|v| v.parse::<usize>().map_err(|e| format!("{nome}: {e}"))).collect() };
    let ne = nums(campo("ne=")?)?;
    let nb = nums(campo("nb=")?)?;
    if ne.len() != 4 || nb.len() != 4 || (tipo != "f32" && tipo != "i32") {
        return Err(format!("{nome}: descritor inesperado ({shape})"));
    }
    let raw = std::fs::read(dir.join(format!("{nome}.raw"))).map_err(|e| format!("{nome}.raw: {e}"))?;
    let mut out = Vec::with_capacity(ne.iter().product());
    for i3 in 0..ne[3] {
        for i2 in 0..ne[2] {
            for i1 in 0..ne[1] {
                for i0 in 0..ne[0] {
                    let o = i0 * nb[0] + i1 * nb[1] + i2 * nb[2] + i3 * nb[3];
                    let b: [u8; 4] = raw.get(o..o + 4).ok_or_else(|| format!("{nome}: leitura fora do arquivo"))?.try_into().unwrap();
                    out.push(if tipo == "f32" { f32::from_le_bytes(b) } else { i32::from_le_bytes(b) as f32 });
                }
            }
        }
    }
    Ok((ne, out))
}

/// `ids.txt` do dump: os ids do prompt e o argmax do llama.cpp de cada passo.
struct IdsDump {
    prompt: Vec<u32>,
    argmax: Vec<u32>,
}

impl IdsDump {
    fn le(dir: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(dir.join("ids.txt")).map_err(|e| format!("ids.txt: {e}"))?;
        let mut prompt = Vec::new();
        let mut argmax = Vec::new();
        for l in txt.lines() {
            if let Some(r) = l.strip_prefix("prompt_ids:") {
                prompt = r.split_whitespace().map(|v| v.parse::<u32>().map_err(|e| format!("ids.txt: {e}"))).collect::<Result<_, _>>()?;
            } else if l.starts_with("step ") {
                argmax.push(l.split_whitespace().nth(3).ok_or("ids.txt: step sem argmax")?.parse::<u32>().map_err(|e| format!("ids.txt: {e}"))?);
            }
        }
        if prompt.is_empty() || argmax.len() != 5 {
            return Err(format!("ids.txt: prompt com {} ids e {} passos (esperado 5)", prompt.len(), argmax.len()));
        }
        Ok(IdsDump { prompt, argmax })
    }

    /// Tokens por passo: o prompt e depois 1 por passo.
    fn passos(&self) -> Vec<usize> {
        vec![self.prompt.len(), 1, 1, 1, 1]
    }

    /// Os ids que entram, em ordem: o prompt e o argmax dos 4 primeiros passos (decode forçado).
    fn tokens(&self) -> Vec<u32> {
        let mut t = self.prompt.clone();
        t.extend_from_slice(&self.argmax[..4]);
        t
    }
}

/// Linha do dump que corresponde ao token `t` de um passo de `ntok` tokens, quando o dump tem `linhas` linhas (na última camada o prefill do llama.cpp
/// corta para o último token ANTES da FFN).
fn linha_dump(t: usize, ntok: usize, linhas: usize) -> Option<usize> {
    (t + linhas >= ntok).then(|| t + linhas - ntok)
}

fn f32s_le(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn grava_f32(f: &mut impl Write, v: &[f32]) {
    for x in v {
        f.write_all(&x.to_le_bytes()).expect("gravar");
    }
}

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter().map(|v| v.to_bits()).collect()
}

// -------------------------------------------------------------------------------------------------------------------------------
// Métrica

/// L2 relativo `||a - r|| / ||r||` em f64; se `||r|| = 0` vale a norma do erro. NaN/Inf em qualquer lado dá `f64::INFINITY`.
fn l2_rel(a: &[f32], r: &[f32]) -> f64 {
    assert_eq!(a.len(), r.len(), "tamanhos diferentes");
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(r) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if !num.is_finite() || !den.is_finite() {
        return f64::INFINITY;
    }
    if den > 0.0 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    }
}

fn finito(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn para_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// Erro absoluto máximo; infinito se algum lado não é finito.
fn abs_max(a: &[f32], r: &[f32]) -> f64 {
    assert_eq!(a.len(), r.len());
    if !finito(a) || !finito(r) {
        return f64::INFINITY;
    }
    a.iter().zip(r).map(|(&x, &y)| (x as f64 - y as f64).abs()).fold(0.0, f64::max)
}

// -------------------------------------------------------------------------------------------------------------------------------
// Pesos

fn f32_tensor(c: &ConjuntoGguf, nome: &str, dims: &[u64]) -> Vec<f32> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    assert_eq!(t.dims, dims, "{nome}: dims");
    f32_de_bytes(t.tipo, &c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"))).unwrap_or_else(|e| panic!("{nome}: {e}"))
}

fn q8_bytes(c: &ConjuntoGguf, nome: &str, dims: &[usize]) -> Vec<u8> {
    let t = c.tensor(nome).unwrap_or_else(|| panic!("tensor ausente: {nome}"));
    let esp: Vec<u64> = dims.iter().map(|&v| v as u64).collect();
    assert_eq!((t.tipo.0, t.dims.clone()), (8, esp), "{nome}: esperado Q8_0 {dims:?}");
    let b = c.ler_tensor_bytes(nome).unwrap_or_else(|e| panic!("{nome}: {e}"));
    let linhas: usize = dims[1..].iter().product();
    assert_eq!(b.len(), bytes_linha_q8_0(dims[0]).unwrap() * linhas, "{nome}: bytes");
    b
}

enum MixerHost {
    Gdn { qkv: Vec<u8>, gate: Vec<u8>, ssm_out: Vec<u8>, alpha: Vec<f32>, beta: Vec<f32>, conv1d: Vec<f32>, dt_bias: Vec<f32>, ssm_a: Vec<f32>, norm: Vec<f32> },
    Atn { q: Vec<u8>, k: Vec<u8>, v: Vec<u8>, o: Vec<u8>, q_norm: Vec<f32>, k_norm: Vec<f32> },
}

struct PesosHost {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: MixerHost,
    router: Vec<f32>,
    porta: Vec<f32>,
    gate_sh: Vec<u8>,
    up_sh: Vec<u8>,
    down_sh: Vec<u8>,
}

impl PesosHost {
    fn carrega(c: &ConjuntoGguf, il: usize, gdn: bool) -> Self {
        let n = |s: &str| format!("blk.{il}.{s}");
        let mixer = if gdn {
            MixerHost::Gdn {
                qkv: q8_bytes(c, &n("attn_qkv.weight"), &[D, C]),
                gate: q8_bytes(c, &n("attn_gate.weight"), &[D, DI]),
                ssm_out: q8_bytes(c, &n("ssm_out.weight"), &[DI, D]),
                alpha: f32_tensor(c, &n("ssm_alpha.weight"), &[D as u64, NV as u64]),
                beta: f32_tensor(c, &n("ssm_beta.weight"), &[D as u64, NV as u64]),
                conv1d: f32_tensor(c, &n("ssm_conv1d.weight"), &[DCONV as u64, C as u64]),
                dt_bias: f32_tensor(c, &n("ssm_dt.bias"), &[NV as u64]),
                ssm_a: f32_tensor(c, &n("ssm_a"), &[NV as u64]),
                norm: f32_tensor(c, &n("ssm_norm.weight"), &[HEAD as u64]),
            }
        } else {
            MixerHost::Atn {
                q: q8_bytes(c, &n("attn_q.weight"), &[D, 2 * QD]),
                k: q8_bytes(c, &n("attn_k.weight"), &[D, KVD]),
                v: q8_bytes(c, &n("attn_v.weight"), &[D, KVD]),
                o: q8_bytes(c, &n("attn_output.weight"), &[QD, D]),
                q_norm: f32_tensor(c, &n("attn_q_norm.weight"), &[HD as u64]),
                k_norm: f32_tensor(c, &n("attn_k_norm.weight"), &[HD as u64]),
            }
        };
        PesosHost {
            attn_norm: f32_tensor(c, &n("attn_norm.weight"), &[D as u64]),
            post_norm: f32_tensor(c, &n("post_attention_norm.weight"), &[D as u64]),
            mixer,
            router: f32_tensor(c, &n("ffn_gate_inp.weight"), &[D as u64, NE as u64]),
            porta: f32_tensor(c, &n("ffn_gate_inp_shexp.weight"), &[D as u64]),
            gate_sh: q8_bytes(c, &n("ffn_gate_shexp.weight"), &[D, NSH]),
            up_sh: q8_bytes(c, &n("ffn_up_shexp.weight"), &[D, NSH]),
            down_sh: q8_bytes(c, &n("ffn_down_shexp.weight"), &[NSH, D]),
        }
    }

    fn pesos(&self) -> PesosCamada<'_> {
        let mixer = match &self.mixer {
            MixerHost::Gdn { qkv, gate, ssm_out, alpha, beta, conv1d, dt_bias, ssm_a, norm } => PesosMixer::Gdn {
                qkv,
                gate,
                ssm_out,
                alpha,
                beta,
                nucleo: PesosGdn { conv1d, dt_bias, ssm_a, norm },
            },
            MixerHost::Atn { q, k, v, o, q_norm, k_norm } => PesosMixer::Atn { q, k, v, o, nucleo: PesosAtn { q_norm, k_norm } },
        };
        PesosCamada { attn_norm: &self.attn_norm, post_norm: &self.post_norm, mixer, moe: PesosMoe { router: &self.router, gate_inp_shexp: &self.porta, gate_shexp: &self.gate_sh, up_shexp: &self.up_sh, down_shexp: &self.down_sh } }
    }
}

struct Exps {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

fn carrega_exps(c: &ConjuntoGguf, il: usize) -> Exps {
    let n = |s: &str| format!("blk.{il}.{s}");
    Exps {
        gate: q8_bytes(c, &n("ffn_gate_exps.weight"), &[D, NFF, NE]),
        up: q8_bytes(c, &n("ffn_up_exps.weight"), &[D, NFF, NE]),
        down: q8_bytes(c, &n("ffn_down_exps.weight"), &[NFF, D, NE]),
    }
}

fn fatia_expert(b: &[u8], e: usize, linhas: usize, colunas: usize) -> &[u8] {
    let por = linhas * bytes_linha_q8_0(colunas).unwrap();
    &b[e * por..(e + 1) * por]
}

/// Camadas de atenção do Groot: `full_attention_interval` 4, a última de cada quatro (3, 7, ..., 39).
fn eh_gdn(il: usize) -> bool {
    (il + 1) % INTERVALO_ATENCAO != 0
}

/// As dimensões do GGUF têm de ser as do critério (senão SEM PROVA).
fn confere_dims(p: &ParamsQwen35Moe) {
    assert_eq!(
        (p.camadas_sem_mtp() as usize, p.embedding_length as usize, p.expert_count as usize, p.expert_used_count as usize, p.expert_feed_forward_length as usize, p.expert_shared_feed_forward_length as usize),
        (NCAM, D, NE, NU, NFF, NSH),
        "SEM PROVA: dimensões do GGUF diferentes das do critério"
    );
    assert_eq!((p.head_count as usize, p.head_count_kv as usize, p.key_length as usize, p.rope_dimension_count as usize), (NH, NKV, HD, NROT));
    assert_eq!(p.rope_dimension_sections, SECOES.map(|s| s as u32).to_vec());
    assert_eq!((p.ssm_conv_kernel as usize, p.ssm_group_count as usize, p.ssm_time_step_rank as usize, p.ssm_state_size as usize, p.ssm_inner_size as usize), (DCONV, NK, NV, HEAD, DI));
    assert_eq!(p.full_attention_interval, Some(INTERVALO_ATENCAO as u32), "SEM PROVA: full_attention_interval");
    for il in 0..NCAM {
        assert_eq!(p.camada_recorrente(il as u32).unwrap(), eh_gdn(il), "camada {il}: recorrência do GGUF diferente da regra 4 em 4");
    }
}

fn dims_modelo(p: &ParamsQwen35Moe, n_vocab: usize) -> DimsModelo {
    let eps = p.rms_eps as f32;
    DimsModelo {
        n_embd: D,
        n_vocab,
        eps,
        n_camadas: p.camadas_sem_mtp() as usize,
        intervalo_atencao: p.full_attention_interval.unwrap_or(0) as usize,
        gdn: DimsGdn { d_conv: DCONV, n_k: NK, n_v: NV, head: HEAD, eps },
        atn: DimsAtn { n_head: NH, n_kv: NKV, head: HD, n_rot: NROT, rope_base: p.rope_freq_base as f32, sections: SECOES, eps, max_len: MAX_LEN, formato: FormatoKv::F32 },
        moe: DimsMoe { n_embd: D, n_expert: NE, n_usados: NU, n_ff_exp: NFF, n_ff_shexp: NSH },
    }
}

/// Bytes de VRAM dos pesos pelo ÍNDICE do GGUF: tudo que não é expert das camadas do tronco, mais `token_embd`, `output` e `output_norm`.
fn vram_pelo_indice(c: &ConjuntoGguf, n_camadas: usize) -> u64 {
    let mut t = 0u64;
    for ti in c.tensores() {
        let nome = ti.nome.as_str();
        let global = ["token_embd.weight", "output.weight", "output_norm.weight"].contains(&nome);
        let de_camada = nome.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()).is_some_and(|il| il < n_camadas);
        if global || (de_camada && !nome.contains("_exps.")) {
            t += ti.bytes().expect("bytes do tensor");
        }
    }
    t
}

// -------------------------------------------------------------------------------------------------------------------------------
// Referência CPU em disco (gerada por `g4d2_gera_referencia_cpu`)

/// A referência CPU de um caso: `tok` com `REC_TOK` floats por token, `passo` com `REC_PASSO` por passo, `tokens` com os ids de entrada.
#[derive(Default, Clone)]
struct RefCaso {
    tok: Vec<f32>,
    passo: Vec<f32>,
    tokens: Vec<u32>,
}

impl RefCaso {
    fn n_tokens(&self) -> usize {
        self.tokens.len()
    }
    fn tok(&self, t: usize) -> &[f32] {
        &self.tok[t * REC_TOK..(t + 1) * REC_TOK]
    }
    fn emb(&self, t: usize) -> &[f32] {
        &self.tok(t)[..D]
    }
    fn cam(&self, t: usize, il: usize) -> &[f32] {
        &self.tok(t)[D + il * REC_CAM..D + (il + 1) * REC_CAM]
    }
    fn l_out(&self, t: usize, il: usize) -> &[f32] {
        &self.cam(t, il)[..D]
    }
    fn probs(&self, t: usize, il: usize) -> &[f32] {
        &self.cam(t, il)[D..D + NE]
    }
    fn ids(&self, t: usize, il: usize) -> Vec<usize> {
        self.cam(t, il)[D + NE..].iter().map(|&v| v as usize).collect()
    }
    fn norm(&self, st: usize) -> &[f32] {
        &self.passo[st * REC_PASSO..st * REC_PASSO + D]
    }
    fn logits(&self, st: usize) -> &[f32] {
        &self.passo[st * REC_PASSO + D..(st + 1) * REC_PASSO]
    }
    /// Confere tamanhos e finitude; erro descreve o problema.
    fn confere(&self, n_tokens: usize, n_passos: usize) -> Result<(), String> {
        if self.tokens.len() != n_tokens || self.tok.len() != n_tokens * REC_TOK || self.passo.len() != n_passos * REC_PASSO {
            return Err(format!("tamanhos {} tokens, {} floats de tok, {} de passo (esperado {n_tokens}, {}, {})", self.tokens.len(), self.tok.len(), self.passo.len(), n_tokens * REC_TOK, n_passos * REC_PASSO));
        }
        if !finito(&self.tok) || !finito(&self.passo) {
            return Err("referência não finita".into());
        }
        Ok(())
    }
    fn grava(&self, dir: &Path) {
        std::fs::create_dir_all(dir).expect("pasta da referência");
        let mut f = std::io::BufWriter::new(std::fs::File::create(dir.join("tok.bin")).expect("tok.bin"));
        grava_f32(&mut f, &self.tok);
        f.flush().unwrap();
        let mut f = std::io::BufWriter::new(std::fs::File::create(dir.join("passo.bin")).expect("passo.bin"));
        grava_f32(&mut f, &self.passo);
        f.flush().unwrap();
        let tb: Vec<u8> = self.tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("tokens.bin"), tb).expect("tokens.bin");
    }
    fn le(dir: &Path) -> Result<Self, String> {
        let lê = |n: &str| std::fs::read(dir.join(n)).map_err(|e| format!("{}: {e}", dir.join(n).display()));
        let tokens = lê("tokens.bin")?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(RefCaso { tok: f32s_le(&lê("tok.bin")?), passo: f32s_le(&lê("passo.bin")?), tokens })
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Oráculo f64 do MODELO inteiro (escrito aqui, independente do CPU e da GPU). As projeções Q8_0 são dequantizadas (exato em f32) e somadas em f64; os ids
// de experts são os do CPU (isolam o arredondamento F32 das contas do salto discreto do top-8). A entrada de cada camada é a saída f64 da anterior.

fn trabalhadores() -> usize {
    std::env::var("LASTRO_G4D2_TRAB").ok().and_then(|s| s.parse().ok()).filter(|&n| n >= 1).unwrap_or(16)
}

/// Produto Q8_0 x f64, as linhas repartidas entre os trabalhadores (cada linha é somada em ordem, por uma thread só: o resultado não depende do número de
/// trabalhadores).
fn gemv_q8_f64(bytes: &[u8], linhas: usize, colunas: usize, x: &[f64]) -> Vec<f64> {
    let por = bytes_linha_q8_0(colunas).unwrap();
    let linha = |r: usize| -> f64 {
        let w = dequantiza_linha_q8_0(&bytes[r * por..(r + 1) * por], colunas).unwrap();
        w.iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()
    };
    let nt = trabalhadores();
    let mut out = vec![0f64; linhas];
    if nt <= 1 || linhas < 64 {
        for (r, o) in out.iter_mut().enumerate() {
            *o = linha(r);
        }
        return out;
    }
    let bloco = linhas.div_ceil(nt);
    std::thread::scope(|sc| {
        for (k, o) in out.chunks_mut(bloco).enumerate() {
            let linha = &linha;
            sc.spawn(move || {
                for (i, v) in o.iter_mut().enumerate() {
                    *v = linha(k * bloco + i);
                }
            });
        }
    });
    out
}

fn matvec_f32_f64(w: &[f32], linhas: usize, colunas: usize, x: &[f64]) -> Vec<f64> {
    (0..linhas).map(|r| w[r * colunas..(r + 1) * colunas].iter().zip(x).map(|(&a, &b)| a as f64 * b).sum()).collect()
}

fn rms_f64(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + eps as f64).sqrt();
    x.iter().zip(w).map(|(v, &wi)| v * r * wi as f64).collect()
}

fn silu64(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

struct EstadoGdn64 {
    conv: Vec<f64>,
    ssm: Vec<f64>,
}

#[derive(Default)]
struct KvF64 {
    kc: Vec<f64>,
    vc: Vec<f64>,
}

enum EstadoOraculo {
    Gdn(EstadoGdn64),
    Atn(KvF64),
}

impl EstadoOraculo {
    fn novo(gdn: bool) -> Self {
        if gdn {
            EstadoOraculo::Gdn(EstadoGdn64 { conv: vec![0.0; C * (DCONV - 1)], ssm: vec![0.0; NV * HEAD * HEAD] })
        } else {
            EstadoOraculo::Atn(KvF64::default())
        }
    }
}

/// O núcleo GDN em f64 (a fórmula de `qwen35.rs::Camada::gdn`), das projeções `qkv`, `z`, `alpha`, `beta` (f64) até `gn` (entrada de `ssm_out`).
#[allow(clippy::too_many_arguments)]
fn gdn_f64(st: &mut EstadoGdn64, dt_bias: &[f32], ssm_a: &[f32], conv1d: &[f32], norm: &[f32], eps: f32, qkv: &[f64], z: &[f64], alpha: &[f64], beta: &[f64]) -> Vec<f64> {
    let eps = eps as f64;
    let ds = DCONV - 1;
    let gate: Vec<f64> = (0..NV)
        .map(|h| {
            let x = alpha[h] + dt_bias[h] as f64;
            (if x > 20.0 { x } else { x.exp().ln_1p() }) * ssm_a[h] as f64
        })
        .collect();
    let bsig: Vec<f64> = beta.iter().map(|&b| 1.0 / (1.0 + (-b).exp())).collect();
    let mut cs = vec![0f64; C];
    for c in 0..C {
        let est = &mut st.conv[c * ds..(c + 1) * ds];
        let w = &conv1d[c * DCONV..(c + 1) * DCONV];
        let mut s = 0f64;
        for i in 0..ds {
            s += est[i] * w[i] as f64;
        }
        s += qkv[c] * w[ds] as f64;
        cs[c] = silu64(s);
        est.copy_within(1.., 0);
        est[ds - 1] = qkv[c];
    }
    let l2 = |x: &[f64]| -> Vec<f64> {
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + eps).sqrt();
        x.iter().map(|v| v * r).collect()
    };
    let nk = NK * HEAD;
    let qs: Vec<Vec<f64>> = (0..NK).map(|h| l2(&cs[h * HEAD..(h + 1) * HEAD])).collect();
    let ks: Vec<Vec<f64>> = (0..NK).map(|h| l2(&cs[nk + h * HEAD..nk + (h + 1) * HEAD])).collect();
    let escala = 1.0 / (HEAD as f64).sqrt();
    let mut gdn_out = vec![0f64; DI];
    for h in 0..NV {
        let (q, k) = (&qs[h % NK], &ks[h % NK]);
        let v = &cs[2 * nk + h * HEAD..2 * nk + (h + 1) * HEAD];
        let est = &mut st.ssm[h * HEAD * HEAD..(h + 1) * HEAD * HEAD];
        let eg = gate[h].exp();
        est.iter_mut().for_each(|s| *s *= eg);
        for j in 0..HEAD {
            let linha = &mut est[j * HEAD..(j + 1) * HEAD];
            let kd: f64 = linha.iter().zip(k).map(|(a, b)| a * b).sum();
            let delta = (v[j] - kd) * bsig[h];
            for i in 0..HEAD {
                linha[i] += k[i] * delta;
            }
            gdn_out[h * HEAD + j] = linha.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() * escala;
        }
    }
    let mut gn = vec![0f64; DI];
    for h in 0..NV {
        let x = &gdn_out[h * HEAD..(h + 1) * HEAD];
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / HEAD as f64 + eps).sqrt();
        for j in 0..HEAD {
            gn[h * HEAD + j] = x[j] * r * norm[j] as f64 * silu64(z[h * HEAD + j]);
        }
    }
    gn
}

/// O núcleo da atenção em f64 (norma por cabeça, IMRoPE com a MESMA tabela F32 promovida, cache, GQA, porta), de `qfull`, `kraw`, `vraw` (f64) até
/// `att_porta` (entrada de `attn_output`).
#[allow(clippy::too_many_arguments)]
fn atn_f64(kv: &mut KvF64, q_norm: &[f32], k_norm: &[f32], eps: f32, tab: &[f32], qfull: &[f64], kraw: &[f64], vraw: &[f64]) -> Vec<f64> {
    let meio = NROT / 2;
    let eps = eps as f64;
    let norma = |x: &[f64], w: &[f32]| -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let r = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(&v, &wi)| v * r * wi as f64).collect()
    };
    let mut qn = Vec::with_capacity(QD);
    let mut porta = Vec::with_capacity(QD);
    for h in 0..NH {
        let src = &qfull[h * HD * 2..(h + 1) * HD * 2];
        qn.extend(norma(&src[..HD], q_norm));
        porta.extend_from_slice(&src[HD..]);
    }
    let mut kn = Vec::with_capacity(KVD);
    for h in 0..NKV {
        kn.extend(norma(&kraw[h * HD..(h + 1) * HD], k_norm));
    }
    let rot = |x: &[f64]| -> Vec<f64> {
        let mut o = x.to_vec();
        for cab in o.chunks_mut(HD) {
            for ic in 0..meio {
                let (c, s) = (tab[ic] as f64, tab[meio + ic] as f64);
                let (x0, x1) = (cab[ic], cab[ic + meio]);
                cab[ic] = x0 * c - x1 * s;
                cab[ic + meio] = x0 * s + x1 * c;
            }
        }
        o
    };
    let (qr, kr) = (rot(&qn), rot(&kn));
    kv.kc.extend_from_slice(&kr);
    kv.vc.extend_from_slice(vraw);
    let nt = kv.kc.len() / KVD;
    let escala = 1.0 / (HD as f64).sqrt();
    let mut att = vec![0f64; QD];
    for h in 0..NH {
        let hk = h / (NH / NKV);
        let qh = &qr[h * HD..(h + 1) * HD];
        let sc: Vec<f64> = (0..nt).map(|t| kv.kc[t * KVD + hk * HD..t * KVD + (hk + 1) * HD].iter().zip(qh).map(|(a, b)| a * b).sum::<f64>() * escala).collect();
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        for t in 0..nt {
            let w = e[t] / z;
            for i in 0..HD {
                att[h * HD + i] += w * kv.vc[t * KVD + hk * HD + i];
            }
        }
    }
    att.iter().zip(&porta).map(|(a, g)| a * (1.0 / (1.0 + (-g).exp()))).collect()
}

struct SaidaOraculo {
    probs: Vec<f64>,
    l_out: Vec<f64>,
}

/// A camada inteira em f64 para um token: `x` (f64, a saída f64 da camada anterior) até `l_out`, com o estado do oráculo e os ids de experts do CPU.
#[allow(clippy::too_many_arguments)]
fn oraculo_camada(st: &mut EstadoOraculo, p: &PesosHost, e: &Exps, eps: f32, base: f32, pos: usize, x: &[f64], ids: &[usize]) -> SaidaOraculo {
    let xn = rms_f64(x, &p.attn_norm, eps);
    let saida = match (&mut *st, &p.mixer) {
        (EstadoOraculo::Gdn(s), MixerHost::Gdn { qkv, gate, ssm_out, alpha, beta, conv1d, dt_bias, ssm_a, norm }) => {
            let (q, z) = (gemv_q8_f64(qkv, C, D, &xn), gemv_q8_f64(gate, DI, D, &xn));
            let (a, b) = (matvec_f32_f64(alpha, NV, D, &xn), matvec_f32_f64(beta, NV, D, &xn));
            let gn = gdn_f64(s, dt_bias, ssm_a, conv1d, norm, eps, &q, &z, &a, &b);
            gemv_q8_f64(ssm_out, D, DI, &gn)
        }
        (EstadoOraculo::Atn(kv), MixerHost::Atn { q, k, v, o, q_norm, k_norm }) => {
            let (qf, kr, vr) = (gemv_q8_f64(q, 2 * QD, D, &xn), gemv_q8_f64(k, KVD, D, &xn), gemv_q8_f64(v, KVD, D, &xn));
            let tab = rope_tabela(pos, base, NROT, SECOES);
            let ap = atn_f64(kv, q_norm, k_norm, eps, &tab, &qf, &kr, &vr);
            gemv_q8_f64(o, D, QD, &ap)
        }
        _ => panic!("estado do oráculo de outro tipo de camada"),
    };
    let x1: Vec<f64> = x.iter().zip(&saida).map(|(a, b)| a + b).collect();
    let xn2 = rms_f64(&x1, &p.post_norm, eps);
    let logits = matvec_f32_f64(&p.router, NE, D, &xn2);
    let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|&l| (l - mx).exp()).collect();
    let z: f64 = ex.iter().sum();
    let probs: Vec<f64> = ex.iter().map(|v| v / z).collect();
    let soma: f64 = ids.iter().map(|&i| probs[i]).sum::<f64>().max(6.103515625e-5);
    let mut acc = vec![0f64; D];
    for &i in ids {
        let g = gemv_q8_f64(fatia_expert(&e.gate, i, NFF, D), NFF, D, &xn2);
        let u = gemv_q8_f64(fatia_expert(&e.up, i, NFF, D), NFF, D, &xn2);
        let h: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| silu64(a) * b).collect();
        let dn = gemv_q8_f64(fatia_expert(&e.down, i, D, NFF), D, NFF, &h);
        for k in 0..D {
            acc[k] += dn[k] * (probs[i] / soma);
        }
    }
    let g = gemv_q8_f64(&p.gate_sh, NSH, D, &xn2);
    let u = gemv_q8_f64(&p.up_sh, NSH, D, &xn2);
    let h: Vec<f64> = g.iter().zip(&u).map(|(&a, &b)| silu64(a) * b).collect();
    let sh = gemv_q8_f64(&p.down_sh, D, NSH, &h);
    let porta = 1.0 / (1.0 + (-p.porta.iter().zip(&xn2).map(|(&a, &b)| a as f64 * b).sum::<f64>()).exp());
    let l_out: Vec<f64> = (0..D).map(|k| x1[k] + (acc[k] + sh[k] * porta)).collect();
    SaidaOraculo { probs, l_out }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Regras do critério (funções puras, testadas em CPU)

/// Troca de conjunto de experts (regra do quase-empate do G2a com limite da calibração, como em G4c e G4d1): `(trocas, legal)`. `legal` exige cada id
/// trocado a no máximo `lim` da fronteira (média do 8º e do 9º) nas probabilidades do CPU.
fn troca_de_conjunto(probs_cpu: &[f32], a: &[usize], b: &[usize], lim: f64) -> (usize, bool) {
    let (sa, sb): (BTreeSet<usize>, BTreeSet<usize>) = (a.iter().copied().collect(), b.iter().copied().collect());
    let troca: Vec<usize> = sa.symmetric_difference(&sb).copied().collect();
    if troca.is_empty() {
        return (0, true);
    }
    let mut ord = probs_cpu.to_vec();
    ord.sort_by(|x, y| y.partial_cmp(x).unwrap());
    let fronteira = (ord[NU - 1] as f64 + ord[NU] as f64) / 2.0;
    let legal = troca.iter().all(|&i| (probs_cpu[i] as f64 - fronteira).abs() <= lim);
    (troca.len() / 2, legal)
}

/// Trocas de experts da GPU contra o CPU num caso, na ordem (token, camada). Uma troca em `(t0, l0)` contamina `(t, il)` com `t >= t0` e `il >= l0`: o
/// estado das camadas `>= l0` (GDN, KV) e tudo que vem depois no mesmo token andaram com um conjunto de experts diferente, e deixam de ser arredondamento.
#[derive(Default)]
struct Contaminacao(Vec<(usize, usize)>);

impl Contaminacao {
    fn marca(&mut self, t: usize, il: usize) {
        self.0.push((t, il));
    }
    fn camada_contaminada(&self, t: usize, il: usize) -> bool {
        self.0.iter().any(|&(t0, l0)| t0 <= t && il >= l0)
    }
    /// A saída do modelo (`result_norm`, logits) do token `t` depende de todas as camadas: contaminada por qualquer troca em token `<= t`.
    fn token_contaminado(&self, t: usize) -> bool {
        self.0.iter().any(|&(t0, _)| t0 <= t)
    }
}

/// `(valor, legal)` do argmax da GPU contra o do CPU: valor 1 se diferem; a diferença é legal se a margem top1-top2 do CPU cabe em duas vezes o limite
/// de erro absoluto de logit (cada um dos dois logits pode andar o limite).
fn argmax_contra_cpu(gpu: u32, cpu: u32, margem_cpu: f32, lim_abs_c: f64) -> (f64, bool) {
    let v = if gpu == cpu { 0.0 } else { 1.0 };
    (v, v == 0.0 || (margem_cpu as f64) <= 2.0 * lim_abs_c)
}

/// `(valor, legal)` do argmax da GPU contra o do dump: valor 1 se diferem; legal se o CPU F32 também difere do dump (divergência já presente no CPU) ou se
/// a margem do dump cabe em duas vezes o limite D de erro absoluto de logit.
fn argmax_contra_dump(gpu: u32, dump: u32, cpu: u32, margem_dump: f32, lim_abs_d: f64) -> (f64, bool) {
    let v = if gpu == dump { 0.0 } else { 1.0 };
    (v, v == 0.0 || cpu != dump || (margem_dump as f64) <= 2.0 * lim_abs_d)
}

// -------------------------------------------------------------------------------------------------------------------------------
// Calibração

type CalibLida = BTreeMap<(isize, String, String), f64>;

/// As chaves que a calibração agregada tem de ter: por camada `l_out`/f64, `l_out`/dump_info (informativa), `probs_abs`/f64 e a contagem informativa; e as
/// globais (camada -1).
fn chaves_calib() -> Vec<(isize, &'static str, &'static str)> {
    let mut v = Vec::new();
    for il in 0..NCAM as isize {
        v.extend([(il, "l_out", "f64"), (il, "l_out", "dump_info"), (il, "probs_abs", "f64"), (il, "ids_cpu_dump_diferentes", "info")]);
    }
    v.extend([
        (-1, "embedding", "dump"),
        (-1, "result_norm", "f64"),
        (-1, "result_norm", "dump"),
        (-1, "logits", "f64"),
        (-1, "logits", "dump"),
        (-1, "logit_abs", "f64"),
        (-1, "logit_abs", "dump"),
        (-1, "argmax_cpu_dump_diferente", "info"),
    ]);
    v
}

fn le_tsv_calib(caminho: &Path) -> CalibLida {
    let txt = std::fs::read_to_string(caminho).unwrap_or_else(|e| panic!("SEM PROVA: calibração {}: {e}", caminho.display()));
    let mut m = BTreeMap::new();
    for l in txt.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = l.split('\t').collect();
        assert_eq!(f.len(), 4, "SEM PROVA: linha da calibração mal formada: {l}");
        m.insert((f[0].parse().expect("camada"), f[1].to_string(), f[2].to_string()), f[3].parse().expect("valor"));
    }
    m
}

/// Chaves esperadas que faltam, ou chaves a mais.
fn calib_incompleta(c: &CalibLida) -> Vec<String> {
    let esp: BTreeSet<(isize, String, String)> = chaves_calib().into_iter().map(|(a, b, d)| (a, b.to_string(), d.to_string())).collect();
    let tem: BTreeSet<(isize, String, String)> = c.keys().cloned().collect();
    let mut r: Vec<String> = esp.difference(&tem).map(|k| format!("falta {k:?}")).collect();
    r.extend(tem.difference(&esp).map(|k| format!("sobra {k:?}")));
    r.extend(c.iter().filter(|(_, v)| !v.is_finite() || **v < 0.0).map(|(k, v)| format!("valor inválido {k:?}: {v}")));
    r
}

fn calib(c: &CalibLida, il: isize, op: &str, referencia: &str) -> f64 {
    *c.get(&(il, op.to_string(), referencia.to_string())).unwrap_or_else(|| panic!("SEM PROVA: calibração sem ({il}, {op}, {referencia})"))
}

/// Limites do critério. `cpu`: `max(piso, K_C * calibração contra o oráculo f64)`; `dump`: `max(piso, K_D * calibração contra o dump)`.
struct Limites<'a>(&'a CalibLida);

impl Limites<'_> {
    fn l_out_c(&self, il: usize) -> f64 {
        ATOL.max(K_C * calib(self.0, il as isize, "l_out", "f64"))
    }
    /// Erro ABSOLUTO de probabilidade admitido para a regra do quase-empate da camada `il`.
    fn prob(&self, il: usize) -> f64 {
        ATOL.max(K_C * calib(self.0, il as isize, "probs_abs", "f64"))
    }
    fn norm_c(&self) -> f64 {
        ATOL.max(K_C * calib(self.0, -1, "result_norm", "f64"))
    }
    fn norm_d(&self) -> f64 {
        ATOL.max(K_D * calib(self.0, -1, "result_norm", "dump"))
    }
    fn logits_c(&self) -> f64 {
        ATOL.max(K_C * calib(self.0, -1, "logits", "f64"))
    }
    fn logits_d(&self) -> f64 {
        ATOL.max(K_D * calib(self.0, -1, "logits", "dump"))
    }
    fn logit_abs_c(&self) -> f64 {
        ATOL_LOGIT.max(K_C * calib(self.0, -1, "logit_abs", "f64"))
    }
    fn logit_abs_d(&self) -> f64 {
        ATOL_LOGIT.max(K_D * calib(self.0, -1, "logit_abs", "dump"))
    }
    fn embedding_d(&self) -> f64 {
        ATOL.max(K_D * calib(self.0, -1, "embedding", "dump"))
    }
}

struct Medida {
    caso: String,
    il: isize,
    op: &'static str,
    referencia: &'static str,
    passo: usize,
    token: usize,
    valor: f64,
    limite: f64,
    /// Conjunto de experts diferente por quase-empate legal (ou o que vem depois dele): medida registrada, fora do limite.
    troca: bool,
}

impl Medida {
    fn status(&self) -> &'static str {
        // NaN/Inf reprovam sempre, também numa troca legal (a dispensa vale só para valores finitos)
        if !self.valor.is_finite() {
            "ACIMA"
        } else if self.troca {
            "troca"
        } else if self.valor <= self.limite {
            "ok"
        } else {
            "ACIMA"
        }
    }
}

fn reprovadas(medidas: &[Medida]) -> Vec<String> {
    medidas
        .iter()
        .filter(|m| m.status() == "ACIMA")
        .map(|m| format!("{} L{} s{} t{} {} contra {}: {:.3e} > {:.3e}", m.caso, m.il, m.passo, m.token, m.op, m.referencia, m.valor, m.limite))
        .collect()
}

// -------------------------------------------------------------------------------------------------------------------------------
// Dump por passo

/// O que o dump tem de uma camada num passo (`linhas`: 1 por token, ou 1 só na última camada do prefill).
struct DumpCamada {
    linhas: usize,
    topk: Vec<f32>,
    l_out: Vec<f32>,
}

fn dump_camada(dir: &Path, s: usize, il: usize, ntok: usize) -> Result<DumpCamada, String> {
    let (ne_l, l_out) = le_dump(dir, &format!("s{s}-l_out-{il}"))?;
    let (ne_t, topk) = le_dump(dir, &format!("s{s}-ffn_moe_topk-{il}"))?;
    if ne_l[0] != D || ne_t[0] != NU || ne_l[1] != ne_t[1] || !(ne_l[1] == ntok || ne_l[1] == 1) || l_out.len() != D * ne_l[1] || topk.len() != NU * ne_t[1] {
        return Err(format!("s{s}-*-{il}: formas {ne_l:?} e {ne_t:?} para {ntok} tokens"));
    }
    if !finito(&l_out) || topk.iter().any(|v| *v < 0.0 || *v >= NE as f32 || v.fract() != 0.0) {
        return Err(format!("s{s}-*-{il}: dump não finito ou com id de expert inválido"));
    }
    Ok(DumpCamada { linhas: ne_l[1], topk, l_out })
}

/// Entrada do passo no dump (`model.input_embed`, `ntok` linhas), `result_norm` e `result_output` do último token.
struct DumpPasso {
    emb: Vec<f32>,
    norm: Vec<f32>,
    logits: Vec<f32>,
}

fn dump_passo(dir: &Path, s: usize, ntok: usize) -> Result<DumpPasso, String> {
    let (ne, emb) = le_dump(dir, &format!("s{s}-model.input_embed"))?;
    if ne[0] != D || ne[1] != ntok || emb.len() != D * ntok {
        return Err(format!("s{s}-model.input_embed: forma {ne:?} para {ntok} tokens"));
    }
    let (nn, norm) = le_dump(dir, &format!("s{s}-result_norm"))?;
    let (nl, logits) = le_dump(dir, &format!("s{s}-result_output"))?;
    if nn[..2] != [D, 1] || nl[..2] != [VOCAB, 1] || norm.len() != D || logits.len() != VOCAB {
        return Err(format!("s{s}: result_norm {nn:?} ou result_output {nl:?} com forma inesperada"));
    }
    if !finito(&emb) || !finito(&norm) || !finito(&logits) {
        return Err(format!("s{s}: dump não finito"));
    }
    Ok(DumpPasso { emb, norm, logits })
}

// -------------------------------------------------------------------------------------------------------------------------------
// (1) Gerador da referência CPU e da calibração (SEM GPU)

type Calib = BTreeMap<(isize, &'static str, &'static str), f64>;

fn atualiza(c: &mut Calib, il: isize, op: &'static str, referencia: &'static str, v: f64) {
    let e = c.entry((il, op, referencia)).or_insert(0.0);
    *e = e.max(v);
}

/// Roda o `Modelo` F32 sobre o caso e devolve a referência (também usada pela calibração).
fn roda_cpu(m: &mut Modelo, ids: &IdsDump) -> RefCaso {
    m.reset();
    let mut r = RefCaso { tokens: ids.tokens(), ..Default::default() };
    let mut off = 0usize;
    for (st, &n) in ids.passos().iter().enumerate() {
        let ent = &r.tokens[off..off + n].to_vec();
        let sa = m.avanca_traco(ent).expect("avanca_traco");
        assert_eq!(sa.tokens.len(), n);
        for (k, &id) in ent.iter().enumerate() {
            r.tok.extend(m.embedding(id).expect("embedding"));
            let tt = &sa.tokens[k];
            for il in 0..NCAM {
                assert_eq!((tt.topk[il].len(), tt.probs[il].len()), (NU, NE));
                r.tok.extend_from_slice(&tt.l_out[il]);
                r.tok.extend_from_slice(&tt.probs[il]);
                r.tok.extend(tt.topk[il].iter().map(|&v| v as f32));
            }
        }
        r.passo.extend_from_slice(&sa.result_norm);
        r.passo.extend_from_slice(&sa.logits);
        off += n;
        eprintln!("  passo {st}: {n} tokens ({:.1} s no último)", m.tempos_por_token().last().copied().unwrap_or(0.0));
    }
    r.confere(r.tokens.len(), 5).expect("a referência do CPU deve ser finita e do tamanho certo");
    r
}

/// Calibração de um caso (SÓ p1 e p2): erro do CPU contra o oráculo f64 do modelo inteiro e contra o dump. Nada daqui sai de GPU.
fn calibra_caso(c: &ConjuntoGguf, p: &ParamsQwen35Moe, dir: &Path, ids: &IdsDump, r: &RefCaso) -> Calib {
    let passos = ids.passos();
    let ntok = r.n_tokens();
    let (eps, base) = (p.rms_eps as f32, p.rope_freq_base as f32);
    let mut cal = Calib::new();
    // --- contra o dump (D)
    let tinfo = |cal: &mut Calib, il: isize, op: &'static str, v: f64| {
        *cal.entry((il, op, "info")).or_insert(0.0) += v;
    };
    for il in 0..NCAM as isize {
        for (op, rf) in [("l_out", "dump_info"), ("l_out", "f64"), ("probs_abs", "f64")] {
            cal.insert((il, op, rf), 0.0);
        }
        cal.insert((il, "ids_cpu_dump_diferentes", "info"), 0.0);
    }
    cal.insert((-1, "argmax_cpu_dump_diferente", "info"), 0.0);
    let mut off = 0usize;
    for (st, &n) in passos.iter().enumerate() {
        let dp = dump_passo(dir, st, n).unwrap_or_else(|e| panic!("{e}"));
        for k in 0..n {
            atualiza(&mut cal, -1, "embedding", "dump", l2_rel(r.emb(off + k), &dp.emb[k * D..(k + 1) * D]));
        }
        let tn = st;
        atualiza(&mut cal, -1, "result_norm", "dump", l2_rel(r.norm(tn), &dp.norm));
        atualiza(&mut cal, -1, "logits", "dump", l2_rel(r.logits(tn), &dp.logits));
        atualiza(&mut cal, -1, "logit_abs", "dump", abs_max(r.logits(tn), &dp.logits));
        let (ac, _, _) = top1_top2(r.logits(tn)).expect("logits do CPU");
        let (ad, _, _) = top1_top2(&dp.logits).expect("logits do dump");
        assert_eq!(ad, ids.argmax[st], "o argmax do result_output do dump difere do ids.txt (passo {st})");
        if ac != ad {
            tinfo(&mut cal, -1, "argmax_cpu_dump_diferente", 1.0);
        }
        for il in 0..NCAM {
            let dc = dump_camada(dir, st, il, n).unwrap_or_else(|e| panic!("{e}"));
            for k in 0..n {
                if let Some(row) = linha_dump(k, n, dc.linhas) {
                    atualiza(&mut cal, il as isize, "l_out", "dump_info", l2_rel(r.l_out(off + k, il), &dc.l_out[row * D..(row + 1) * D]));
                    let ids_d: Vec<usize> = dc.topk[row * NU..(row + 1) * NU].iter().map(|&v| v as usize).collect();
                    if troca_de_conjunto(r.probs(off + k, il), &r.ids(off + k, il), &ids_d, 0.0).0 > 0 {
                        tinfo(&mut cal, il as isize, "ids_cpu_dump_diferentes", 1.0);
                    }
                }
            }
        }
        off += n;
    }
    // --- contra o oráculo f64 (C): camada a camada sobre todos os tokens (o estado de uma camada só depende da sua própria história)
    let mut ent64: Vec<Vec<f64>> = (0..ntok).map(|t| r.emb(t).iter().map(|&v| v as f64).collect()).collect();
    for il in 0..NCAM {
        let gdn = eh_gdn(il);
        let (ph, exps) = (PesosHost::carrega(c, il, gdn), carrega_exps(c, il));
        let mut ora = EstadoOraculo::novo(gdn);
        let mut saida64: Vec<Vec<f64>> = Vec::with_capacity(ntok);
        for t in 0..ntok {
            let o = oraculo_camada(&mut ora, &ph, &exps, eps, base, t, &ent64[t], &r.ids(t, il));
            atualiza(&mut cal, il as isize, "l_out", "f64", l2_rel(r.l_out(t, il), &para_f32(&o.l_out)));
            atualiza(&mut cal, il as isize, "probs_abs", "f64", abs_max(r.probs(t, il), &para_f32(&o.probs)));
            saida64.push(o.l_out);
        }
        ent64 = saida64;
        eprintln!("  oráculo f64: camada {il} pronta");
    }
    let out_norm = f32_tensor(c, "output_norm.weight", &[D as u64]);
    let lm_head = q8_bytes(c, "output.weight", &[D, VOCAB]);
    let mut off = 0usize;
    for (st, &n) in passos.iter().enumerate() {
        let tl = off + n - 1;
        let norm64 = rms_f64(&ent64[tl], &out_norm, eps);
        let logits64 = gemv_q8_f64(&lm_head, VOCAB, D, &norm64);
        atualiza(&mut cal, -1, "result_norm", "f64", l2_rel(r.norm(st), &para_f32(&norm64)));
        atualiza(&mut cal, -1, "logits", "f64", l2_rel(r.logits(st), &para_f32(&logits64)));
        atualiza(&mut cal, -1, "logit_abs", "f64", abs_max(r.logits(st), &para_f32(&logits64)));
        off += n;
    }
    cal
}

#[test]
#[ignore = "CPU pesado: só com GROOT_GGUF e LASTRO_G4D2_REF (opcional: LASTRO_G4D2_CASOS, LASTRO_G4D2_CALIB, LASTRO_G4D2_TRAB)"]
fn g4d2_gera_referencia_cpu() {
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4D2_REF").map(PathBuf::from);
    let (Some(gguf), Some(raiz)) = (gguf, raiz) else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF/LASTRO_G4D2_REF ausentes");
        eprintln!("IGNORADO: GROOT_GGUF ou LASTRO_G4D2_REF ausente");
        return;
    };
    let casos: Vec<String> = std::env::var("LASTRO_G4D2_CASOS").unwrap_or_else(|_| "p1,p2,p4".into()).split(',').map(|s| s.trim().to_string()).collect();
    for caso in &casos {
        assert!(TOKENS_CASOS.iter().any(|(n, _)| n == caso), "caso {caso:?}: use p1, p2 ou p4");
    }
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    confere_dims(&p);
    let t0 = std::time::Instant::now();
    let mut m = Modelo::carrega_com_threads(&c, &p, 8).expect("carregar o modelo CPU");
    eprintln!("modelo CPU carregado ({:.0} s)", t0.elapsed().as_secs_f64());
    let mut refs: BTreeMap<String, (IdsDump, RefCaso)> = BTreeMap::new();
    for caso in &casos {
        let dir = dump_dir(caso);
        let ids = IdsDump::le(&dir).unwrap_or_else(|e| panic!("dump de {caso}: {e}"));
        let esp = TOKENS_CASOS.iter().find(|(n, _)| n == caso).unwrap().1;
        assert_eq!(ids.tokens().len(), esp, "{caso}: tokens do dump");
        eprintln!("caso {caso}: {} tokens", esp);
        let r = roda_cpu(&mut m, &ids);
        r.grava(&raiz.join(caso));
        refs.insert(caso.clone(), (ids, r));
    }
    drop(m);
    if let Some(d) = std::env::var_os("LASTRO_G4D2_CALIB") {
        for caso in ["p1", "p2"] {
            let Some((ids, r)) = refs.get(caso) else { continue };
            let cal = calibra_caso(&c, &p, &dump_dir(caso), ids, r);
            let mut txt = String::from("caso\tcamada\top\treferencia\tl2_rel_max\n");
            for ((il, op, rf), v) in &cal {
                txt.push_str(&format!("{caso}\t{il}\t{op}\t{rf}\t{v:.10e}\n"));
            }
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(Path::new(&d).join(format!("calib-{caso}.tsv")), txt).expect("gravar calibração");
            eprintln!("calibração de {caso} gravada ({:.0} s)", t0.elapsed().as_secs_f64());
        }
    }
}

// -------------------------------------------------------------------------------------------------------------------------------
// Testes de CPU (rodam sempre)

#[test]
fn contagens_do_criterio() {
    assert_eq!(TOKENS_TOTAL, TOKENS_CASOS.iter().map(|(_, n)| n).sum::<usize>());
    assert_eq!(TOKENS_TOTAL, 107);
    assert_eq!(TOKENS_CAMADA, 4280);
    assert_eq!(MEDIDAS_ESPERADAS, 2 * 107 + 2 * 4280 + 8 * 15);
    assert_eq!(MEDIDAS_ESPERADAS, 8_894);
    assert_eq!(REC_CAM, 2184);
    assert_eq!(REC_TOK, 2048 + 40 * 2184);
    assert_eq!(REC_TOK, 89_408);
    assert_eq!(REC_PASSO, 250_368);
    assert_eq!((0..NCAM).filter(|&i| eh_gdn(i)).count(), 30);
    assert_eq!((0..NCAM).filter(|&i| !eh_gdn(i)).collect::<Vec<_>>(), vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
    assert!(57 <= MAX_LEN && MAX_LEN % 64 == 0);
    // 40 camadas x 4 chaves + 8 globais
    assert_eq!(chaves_calib().len(), 40 * 4 + 8);
    assert_eq!(chaves_calib().iter().collect::<BTreeSet<_>>().len(), 168);
    assert_eq!(linha_dump(2, 5, 5), Some(2));
    assert_eq!(linha_dump(3, 5, 1), None);
    assert_eq!(linha_dump(4, 5, 1), Some(0));
}

#[test]
fn metrica_l2_relativa_e_nao_finito() {
    assert_eq!(l2_rel(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
    assert!((l2_rel(&[2.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-12);
    assert_eq!(l2_rel(&[3.0, 4.0], &[0.0, 0.0]), 5.0);
    assert_eq!(l2_rel(&[f32::NAN], &[1.0]), f64::INFINITY);
    assert_eq!(l2_rel(&[1.0], &[f32::INFINITY]), f64::INFINITY);
    assert_eq!(abs_max(&[1.0, f32::NAN], &[1.0, 1.0]), f64::INFINITY);
    assert_eq!(abs_max(&[1.0, 2.5], &[1.0, 2.0]), 0.5);
}

fn calib_sintetica() -> CalibLida {
    chaves_calib().into_iter().map(|(il, op, rf)| ((il, op.to_string(), rf.to_string()), 0.0)).collect()
}

#[test]
fn limites_usam_piso_fator_e_a_calibracao_certa() {
    let mut m = calib_sintetica();
    assert!(calib_incompleta(&m).is_empty());
    m.insert((0, "l_out".into(), "f64".into()), 1e-5);
    m.insert((0, "probs_abs".into(), "f64".into()), 2e-6);
    m.insert((-1, "result_norm".into(), "f64".into()), 1e-5);
    m.insert((-1, "result_norm".into(), "dump".into()), 1e-2);
    m.insert((-1, "logits".into(), "f64".into()), 1e-5);
    m.insert((-1, "logits".into(), "dump".into()), 1e-2);
    m.insert((-1, "logit_abs".into(), "f64".into()), 1e-3);
    m.insert((-1, "logit_abs".into(), "dump".into()), 0.1);
    m.insert((-1, "embedding".into(), "dump".into()), 5e-7);
    let l = Limites(&m);
    assert!((l.l_out_c(0) - 8e-5).abs() < 1e-18);
    assert_eq!(l.l_out_c(1), ATOL);
    assert!((l.prob(0) - 1.6e-5).abs() < 1e-18);
    assert!((l.norm_c() - 8e-5).abs() < 1e-18 && (l.norm_d() - 2e-2).abs() < 1e-15);
    assert!((l.logits_c() - 8e-5).abs() < 1e-18 && (l.logits_d() - 2e-2).abs() < 1e-15);
    assert!((l.logit_abs_c() - 8e-3).abs() < 1e-15 && (l.logit_abs_d() - 0.2).abs() < 1e-15);
    // o piso de logit é absoluto e diferente do piso relativo
    let z = calib_sintetica();
    assert_eq!(Limites(&z).logit_abs_c(), ATOL_LOGIT);
    assert_eq!(Limites(&z).embedding_d(), ATOL);
    assert_eq!(l.embedding_d(), ATOL);
    // a calibração incompleta, com chave a mais ou com valor ruim é apontada
    let mut ruim = calib_sintetica();
    ruim.remove(&(5, "l_out".to_string(), "f64".to_string()));
    ruim.insert((99, "x".into(), "y".into()), 1.0);
    ruim.insert((6, "l_out".into(), "f64".into()), f64::NAN);
    assert_eq!(calib_incompleta(&ruim).len(), 3);
}

#[test]
fn quase_empate_so_vale_para_ids_trocados_na_fronteira() {
    let mut probs = vec![0.0f32; NE];
    for (i, p) in [0.24, 0.2, 0.1, 0.08, 0.07, 0.06, 0.05, 0.04004, 0.04].iter().enumerate() {
        probs[i] = *p;
    }
    let base: Vec<usize> = (0..8).collect();
    assert_eq!(troca_de_conjunto(&probs, &base, &base, 1e-7), (0, true));
    let outro = vec![0, 1, 2, 3, 4, 5, 6, 8];
    assert_eq!(troca_de_conjunto(&probs, &base, &outro, 1e-4), (1, true));
    assert_eq!(troca_de_conjunto(&probs, &base, &outro, 1e-6), (1, false));
    let ruim = vec![127, 1, 2, 3, 4, 5, 6, 7];
    assert!(!troca_de_conjunto(&probs, &base, &ruim, 1e-4).1);
}

#[test]
fn contaminacao_vale_da_troca_em_diante_em_tokens_e_camadas() {
    let mut c = Contaminacao::default();
    assert!(!c.camada_contaminada(0, 0) && !c.token_contaminado(100));
    c.marca(10, 7);
    // antes da troca (token anterior) e camadas acima não existem; a camada da troca e as seguintes do mesmo token sim
    assert!(!c.camada_contaminada(9, 39) && !c.token_contaminado(9));
    assert!(!c.camada_contaminada(10, 6));
    assert!(c.camada_contaminada(10, 7) && c.camada_contaminada(10, 39));
    // tokens seguintes: as camadas abaixo da troca ficam intactas (o estado delas não mudou), as de cima não
    assert!(!c.camada_contaminada(11, 6) && c.camada_contaminada(11, 7) && c.camada_contaminada(50, 20));
    // a saída final do token depende de todas as camadas
    assert!(c.token_contaminado(10) && c.token_contaminado(11));
    c.marca(12, 2);
    assert!(c.camada_contaminada(12, 2) && !c.camada_contaminada(12, 1) && c.camada_contaminada(13, 2));
}

#[test]
fn regras_do_argmax() {
    // contra o CPU: igual passa; diferente só vale se a margem do CPU cabe em 2 x limite
    assert_eq!(argmax_contra_cpu(5, 5, 0.01, 0.0), (0.0, true));
    assert_eq!(argmax_contra_cpu(5, 6, 0.01, 0.01), (1.0, true));
    assert_eq!(argmax_contra_cpu(5, 6, 0.0201, 0.01), (1.0, false));
    assert_eq!(argmax_contra_cpu(5, 6, 0.02, 0.01), (1.0, true));
    // contra o dump: igual passa; diferente vale se o CPU também difere do dump ou a margem do dump cabe em 2 x limite D
    assert_eq!(argmax_contra_dump(5, 5, 7, 9.0, 0.0), (0.0, true));
    assert_eq!(argmax_contra_dump(5, 6, 7, 9.0, 0.0), (1.0, true));
    assert_eq!(argmax_contra_dump(5, 6, 6, 9.0, 0.0), (1.0, false));
    assert_eq!(argmax_contra_dump(5, 6, 6, 0.3, 0.2), (1.0, true));
    assert_eq!(argmax_contra_dump(5, 6, 6, 0.41, 0.2), (1.0, false));
}

#[test]
fn medida_com_troca_fica_fora_do_limite_mas_nan_continua_acima() {
    let m = |valor: f64, troca: bool| Medida { caso: "p1".into(), il: 0, op: "l_out", referencia: "cpu", passo: 0, token: 0, valor, limite: 1e-6, troca };
    assert_eq!(m(1e-7, false).status(), "ok");
    assert_eq!(m(1e-3, false).status(), "ACIMA");
    assert_eq!(m(0.5, true).status(), "troca");
    for ruim in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for troca in [false, true] {
            assert_eq!(m(ruim, troca).status(), "ACIMA", "{ruim} troca={troca}");
        }
    }
    assert_eq!(reprovadas(&[m(0.5, true), m(1e-7, false)]).len(), 0);
    assert_eq!(reprovadas(&[m(f64::NAN, true), m(1e-3, false)]).len(), 2);
}

#[test]
fn referencia_em_disco_vai_e_volta_com_os_mesmos_bits() {
    let mut r = RefCaso { tokens: vec![7, 9], ..Default::default() };
    for t in 0..2usize {
        let mut v: Vec<f32> = (0..REC_TOK).map(|i| (i + t) as f32 * 0.25 - 3.0).collect();
        // os ids vão como f32 e voltam como usize
        for il in 0..NCAM {
            for k in 0..NU {
                v[D + il * REC_CAM + D + NE + k] = (il + k + t) as f32;
            }
        }
        r.tok.extend(v);
    }
    for st in 0..5usize {
        r.passo.extend((0..REC_PASSO).map(|i| (i + st) as f32 * 0.5));
    }
    r.confere(2, 5).unwrap();
    assert!(r.confere(3, 5).is_err());
    let dir = std::env::temp_dir().join(format!("g4d2-ref-teste-{}", std::process::id()));
    r.grava(&dir);
    let l = RefCaso::le(&dir).unwrap();
    assert_eq!((bits(&l.tok), bits(&l.passo), &l.tokens), (bits(&r.tok), bits(&r.passo), &r.tokens));
    assert_eq!(l.ids(1, 3), vec![4, 5, 6, 7, 8, 9, 10, 11]);
    assert_eq!(l.emb(1)[0], r.tok[REC_TOK]);
    assert_eq!(l.norm(2)[0], r.passo[2 * REC_PASSO]);
    assert_eq!(l.logits(2).len(), VOCAB);
    assert_eq!(l.l_out(0, 0).len(), D);
    assert_eq!(l.probs(0, 0).len(), NE);
    std::fs::remove_dir_all(&dir).expect("limpar a pasta temporária");
}

#[test]
fn oraculo_rms_f64_tem_media_quadratica_do_peso_e_gdn_zero_com_entrada_zero() {
    let x: Vec<f64> = (0..8).map(|i| i as f64 - 3.5).collect();
    let w = vec![2.0f32; 8];
    let y = rms_f64(&x, &w, 1e-6);
    let ms: f64 = y.iter().map(|v| v * v).sum::<f64>() / 8.0;
    assert!((ms - 4.0).abs() < 1e-4, "{ms}");
    let mut st = EstadoGdn64 { conv: vec![0.0; C * (DCONV - 1)], ssm: vec![0.0; NV * HEAD * HEAD] };
    let (dt, a, cv, nm) = (vec![0.1f32; NV], vec![-0.5f32; NV], vec![0.25f32; C * DCONV], vec![1.0f32; HEAD]);
    let gn = gdn_f64(&mut st, &dt, &a, &cv, &nm, 1e-6, &vec![0.0; C], &vec![0.0; DI], &vec![0.0; NV], &vec![0.0; NV]);
    assert!(gn.iter().all(|&v| v == 0.0));
    assert!(st.ssm.iter().all(|&v| v == 0.0));
}

#[test]
fn oraculo_da_atencao_com_uma_posicao_devolve_v_vezes_a_porta() {
    let mut kv = KvF64::default();
    let qn = vec![1.0f32; HD];
    let tab: Vec<f32> = (0..NROT).map(|i| if i < NROT / 2 { 1.0 } else { 0.0 }).collect();
    let mut qfull = vec![0f64; NH * HD * 2];
    for h in 0..NH {
        for i in 0..HD {
            qfull[h * HD * 2 + i] = 0.1 * (i as f64 + 1.0);
            qfull[h * HD * 2 + HD + i] = 0.0;
        }
    }
    let k = vec![0.3f64; KVD];
    let v: Vec<f64> = (0..KVD).map(|i| i as f64).collect();
    let o = atn_f64(&mut kv, &qn, &qn, 1e-6, &tab, &qfull, &k, &v);
    for h in 0..NH {
        let hk = h / (NH / NKV);
        for i in 0..HD {
            assert!((o[h * HD + i] - 0.5 * v[hk * HD + i]).abs() < 1e-9);
        }
    }
    assert_eq!(kv.kc.len(), KVD);
}

#[test]
fn gemv_f64_nao_depende_do_numero_de_trabalhadores() {
    // 70 linhas de 64 colunas Q8_0: escalas e quantizações determinísticas
    let (linhas, colunas) = (70usize, 64usize);
    let por = bytes_linha_q8_0(colunas).unwrap();
    let mut b = vec![0u8; linhas * por];
    for (i, byte) in b.iter_mut().enumerate() {
        *byte = ((i * 37 + 11) % 251) as u8;
    }
    for r in 0..linhas {
        for blk in 0..colunas / 32 {
            // escala f16 finita e pequena (0x3000 = 0.125 em f16)
            b[r * por + blk * 34] = 0x00;
            b[r * por + blk * 34 + 1] = 0x30;
        }
    }
    let x: Vec<f64> = (0..colunas).map(|i| i as f64 * 0.1 - 3.0).collect();
    // `trabalhadores()` lê o ambiente: aqui só se confere contra a conta serial direta
    let y = gemv_q8_f64(&b, linhas, colunas, &x);
    for r in 0..linhas {
        let w = dequantiza_linha_q8_0(&b[r * por..(r + 1) * por], colunas).unwrap();
        let esp: f64 = w.iter().zip(&x).map(|(&a, &c)| a as f64 * c).sum();
        assert_eq!(y[r].to_bits(), esp.to_bits(), "linha {r}");
    }
}

#[test]
fn dims_do_modelo_a_partir_dos_parametros_validam() {
    let p = ParamsQwen35Moe {
        block_count: 41,
        embedding_length: D as u32,
        head_count: NH as u32,
        head_count_kv: NKV as u32,
        key_length: HD as u32,
        value_length: None,
        expert_count: NE as u32,
        expert_used_count: NU as u32,
        expert_feed_forward_length: NFF as u32,
        expert_shared_feed_forward_length: NSH as u32,
        ssm_conv_kernel: DCONV as u32,
        ssm_state_size: HEAD as u32,
        ssm_group_count: NK as u32,
        ssm_time_step_rank: NV as u32,
        ssm_inner_size: DI as u32,
        full_attention_interval: Some(4),
        rope_dimension_count: NROT as u32,
        rope_dimension_sections: SECOES.map(|s| s as u32).to_vec(),
        rope_freq_base: 1e7,
        rms_eps: 1e-6,
        nextn_predict_layers: 1,
        recurrent_layers: None,
    };
    confere_dims(&p);
    let d = dims_modelo(&p, VOCAB);
    d.valida().unwrap();
    assert_eq!((d.n_camadas, d.intervalo_atencao, d.atn.max_len), (40, 4, 64));
    assert_eq!(d.bytes_tabela_vocab(), Some(540_344_320));
    // 2 tabelas + output_norm + 30 camadas GDN e 10 de atenção
    assert_eq!(d.bytes_vram_pesos(), Some(2 * 540_344_320 + 8192 + 30 * d.dims_camada(0).bytes_vram_pesos().unwrap() + 10 * d.dims_camada(3).bytes_vram_pesos().unwrap()));
}

#[test]
fn vram_de_pesos_bate_com_o_indice_do_gguf() {
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let Some(gguf) = gguf else {
        assert!(!exige(), "LASTRO_EXIGE_MODELOS=1 e GROOT_GGUF ausente");
        eprintln!("IGNORADO: GROOT_GGUF ausente");
        return;
    };
    let c = ConjuntoGguf::abrir(&gguf).expect("abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    confere_dims(&p);
    let t = c.tensor("token_embd.weight").expect("token_embd");
    assert_eq!((t.tipo.0, t.dims.clone()), (8, vec![D as u64, VOCAB as u64]));
    let d = dims_modelo(&p, VOCAB);
    d.valida().unwrap();
    // a conta do módulo (embedding, output_norm, lm_head e tudo que não é expert das 40 camadas, inclusive os núcleos e as normas) é a do índice do arquivo
    assert_eq!(d.bytes_vram_pesos().unwrap() as u64, vram_pelo_indice(&c, NCAM));
}

/// Embedding contra o CPU: 0 se os bits são iguais (inclusive +0.0 contra -0.0 NÃO é igual), 1 se algum difere. Limite 0, sem dispensa.
fn embedding_contra_cpu(gpu: &[f32], cpu: &[f32]) -> f64 {
    if gpu.len() == cpu.len() && bits(gpu) == bits(cpu) {
        0.0
    } else {
        1.0
    }
}

/// As 8 medidas de um passo (último token `t_last`): `result_norm`, `logits`, `logit_abs` e `argmax`, contra o CPU e contra o dump. `contam`
/// (passo contaminado por troca legal de experts) isenta SÓ as medidas contra o CPU e o argmax contra o dump; `result_norm`, `logits` e `logit_abs`
/// contra o dump nunca são isentos. Erro se algum logit não é finito ou faltam dois valores.
#[allow(clippy::too_many_arguments)]
fn medidas_do_passo(caso: &str, st: usize, t_last: usize, g: (&[f32], &[f32]), c: (&[f32], &[f32]), d: (&[f32], &[f32]), contam: bool, lim: &Limites) -> Result<Vec<Medida>, String> {
    let (Some((a_g, _, _)), Some((a_c, c1, c2)), Some((a_d, d1, d2))) = (top1_top2(g.1), top1_top2(c.1), top1_top2(d.1)) else {
        return Err("logits sem top-2 finito".into());
    };
    let mut v = Vec::with_capacity(8);
    let mut anota = |op: &'static str, referencia: &'static str, valor: f64, limite: f64, troca: bool| {
        v.push(Medida { caso: caso.to_string(), il: -1, op, referencia, passo: st, token: t_last, valor, limite, troca });
    };
    anota("result_norm", "cpu", l2_rel(g.0, c.0), lim.norm_c(), contam);
    anota("result_norm", "dump", l2_rel(g.0, d.0), lim.norm_d(), false);
    anota("logits", "cpu", l2_rel(g.1, c.1), lim.logits_c(), contam);
    anota("logits", "dump", l2_rel(g.1, d.1), lim.logits_d(), false);
    anota("logit_abs", "cpu", abs_max(g.1, c.1), lim.logit_abs_c(), contam);
    anota("logit_abs", "dump", abs_max(g.1, d.1), lim.logit_abs_d(), false);
    let (v_c, legal_c) = argmax_contra_cpu(a_g, a_c, c1 - c2, lim.logit_abs_c());
    anota("argmax", "cpu", v_c, 0.0, v_c > 0.0 && (legal_c || contam));
    let (v_d, legal_d) = argmax_contra_dump(a_g, a_d, a_c, d1 - d2, lim.logit_abs_d());
    anota("argmax", "dump", v_d, 0.0, v_d > 0.0 && (legal_d || contam));
    Ok(v)
}

#[test]
fn embedding_compara_bits_e_o_par_zero_positivo_negativo_reprova() {
    let a = [1.0f32, 0.0, -2.5];
    assert_eq!(embedding_contra_cpu(&a, &a), 0.0);
    assert_eq!(embedding_contra_cpu(&a, &[1.0, 0.0, -2.5000002]), 1.0);
    assert_eq!(embedding_contra_cpu(&[0.0], &[-0.0]), 1.0);
    assert_eq!(embedding_contra_cpu(&[0.0], &[0.0, 0.0]), 1.0);
    let m = |valor: f64| Medida { caso: "p1".into(), il: -1, op: "embedding", referencia: "cpu", passo: 0, token: 0, valor, limite: 0.0, troca: false };
    assert!(reprovadas(&[m(embedding_contra_cpu(&[0.0], &[-0.0]))]).len() == 1);
    assert!(reprovadas(&[m(embedding_contra_cpu(&a, &a))]).is_empty());
}

fn logits_sinteticos(n: usize, topo: usize, delta: f32) -> Vec<f32> {
    (0..n).map(|i| if i == topo { 10.0 + delta } else { (i % 7) as f32 * 0.1 }).collect()
}

#[test]
fn medidas_do_passo_contaminado_isenta_so_cpu_e_argmax_contra_o_dump() {
    let cal = calib_sintetica();
    let lim = Limites(&cal);
    let norm = vec![1.0f32; 16];
    let base = logits_sinteticos(64, 5, 0.0);
    let por = |ms: &[Medida], op: &str, rf: &str| ms.iter().find(|m| m.op == op && m.referencia == rf).map(|m| m.status()).unwrap();
    // passo contaminado, erro finito grande em tudo contra as duas referências (argmax igual)
    let ruim_n: Vec<f32> = norm.iter().map(|v| v + 1000.0).collect();
    let ruim_l = logits_sinteticos(64, 5, 1000.0);
    let ms = medidas_do_passo("p1", 0, 8, (&ruim_n, &ruim_l), (&norm, &base), (&norm, &base), true, &lim).unwrap();
    assert_eq!(ms.len(), 8);
    for op in ["result_norm", "logits", "logit_abs"] {
        assert_eq!(por(&ms, op, "cpu"), "troca", "{op} contra o CPU continua isento");
        assert_eq!(por(&ms, op, "dump"), "ACIMA", "{op} contra o dump nunca é isento");
    }
    let rep = reprovadas(&ms);
    assert_eq!(rep.len(), 3, "{rep:?}");
    // dentro do limite: ok, nunca troca, contra o dump
    let ms = medidas_do_passo("p1", 0, 8, (&norm, &base), (&norm, &base), (&norm, &base), true, &lim).unwrap();
    for op in ["result_norm", "logits", "logit_abs", "argmax"] {
        assert_eq!(por(&ms, op, "dump"), "ok");
        assert_eq!(por(&ms, op, "cpu"), if op == "argmax" { "ok" } else { "troca" });
    }
    // argmax diferente, passo contaminado: isento contra CPU e contra o dump; sem contaminação segue a regra (margem grande: ACIMA)
    let outro = logits_sinteticos(64, 9, 0.0);
    let ms = medidas_do_passo("p1", 0, 8, (&norm, &outro), (&norm, &base), (&norm, &base), true, &lim).unwrap();
    assert_eq!((por(&ms, "argmax", "cpu"), por(&ms, "argmax", "dump")), ("troca", "troca"));
    let ms = medidas_do_passo("p1", 0, 8, (&norm, &outro), (&norm, &base), (&norm, &base), false, &lim).unwrap();
    assert_eq!((por(&ms, "argmax", "cpu"), por(&ms, "argmax", "dump")), ("ACIMA", "ACIMA"));
    // NaN/Inf: o passo não produz medidas (SEM PROVA no teste); com NaN só no result_norm da GPU, reprova nas duas referências, também contaminado
    let mut nan_n = norm.clone();
    nan_n[3] = f32::NAN;
    let ms = medidas_do_passo("p1", 0, 8, (&nan_n, &base), (&norm, &base), (&norm, &base), true, &lim).unwrap();
    assert_eq!(por(&ms, "result_norm", "cpu"), "ACIMA");
    assert_eq!(por(&ms, "result_norm", "dump"), "ACIMA");
    let mut inf_l = base.clone();
    inf_l[0] = f32::INFINITY;
    assert!(medidas_do_passo("p1", 0, 8, (&norm, &inf_l), (&norm, &base), (&norm, &base), true, &lim).is_err());
}

// -------------------------------------------------------------------------------------------------------------------------------
// (2) e (3): GPU

fn sessao() -> Option<Arc<cuda_core::Stream>> {
    if std::env::var("LASTRO_GPU_TESTES").as_deref() != Ok("1") {
        eprintln!("IGNORADO: LASTRO_GPU_TESTES=1 não definida (o teste de GPU não tocou o device)");
        return None;
    }
    match cuda_core::Device::new(0) {
        Ok(d) => {
            d.bind_to_thread().expect("bind_to_thread");
            Some(d.new_stream().expect("stream"))
        }
        Err(e) => {
            eprintln!("IGNORADO: sem GPU ({e:?})");
            None
        }
    }
}

/// Erro de CUDA ou de lançamento no código sob teste: o critério classifica como REPROVA (não é falta de insumo).
fn falha_gpu(msg: &str) -> ! {
    println!("VEREDITO: REPROVA (erro de GPU: {msg})");
    panic!("REPROVA: erro de GPU: {msg}");
}

fn cache_gpu(f: &Arc<FonteExperts>, s: &Arc<cuda_core::Stream>, slots: u64, pouso: u64) -> CacheExperts<DispositivoCuda> {
    let item = f.bytes_expert(0);
    let dev = DispositivoCuda::novo(s.clone(), 16 << 20).unwrap_or_else(|e| falha_gpu(&format!("dispositivo: {e}")));
    let cfg = ConfigCache { orcamento_bytes: slots * item, pouso_bytes: pouso * item, politica: PoliticaCache::SemDespejoNoPrefill, registrar_eventos: false };
    CacheExperts::novo(f.clone(), cfg, dev).unwrap_or_else(|e| falha_gpu(&format!("cache: {e}")))
}

/// Pesos do Groot no host (as 40 camadas, embedding, `output_norm` e `lm_head`).
struct PesosGroot {
    embd: Vec<u8>,
    out_norm: Vec<f32>,
    output: Vec<u8>,
    camadas: Vec<PesosHost>,
}

impl PesosGroot {
    fn carrega(c: &ConjuntoGguf) -> Self {
        PesosGroot {
            embd: q8_bytes(c, "token_embd.weight", &[D, VOCAB]),
            out_norm: f32_tensor(c, "output_norm.weight", &[D as u64]),
            output: q8_bytes(c, "output.weight", &[D, VOCAB]),
            camadas: (0..NCAM).map(|il| PesosHost::carrega(c, il, eh_gdn(il))).collect(),
        }
    }
    fn pesos(&self) -> PesosModelo<'_> {
        PesosModelo { token_embd: &self.embd, output_norm: &self.out_norm, output: &self.output, camadas: self.camadas.iter().map(|h| h.pesos()).collect() }
    }
}

fn modelo_gpu(s: &Arc<cuda_core::Stream>, c: &ConjuntoGguf, p: &ParamsQwen35Moe, pg: &PesosGroot) -> ModeloGpu {
    let d = dims_modelo(p, VOCAB);
    let m = ModeloGpu::novo(s, d, &pg.pesos()).unwrap_or_else(|e| falha_gpu(&format!("ModeloGpu::novo: {e}")));
    // a VRAM de pesos declarada, a medida pelos tensores e a do índice do arquivo são a mesma conta
    if Some(m.vram_pesos()) != d.bytes_vram_pesos() || m.vram_pesos() as u64 != vram_pelo_indice(c, NCAM) {
        println!("VEREDITO: REPROVA (VRAM de pesos medida {} diferente da declarada {:?} ou do índice do GGUF {})", m.vram_pesos(), d.bytes_vram_pesos(), vram_pelo_indice(c, NCAM));
        panic!("REPROVA: VRAM de pesos");
    }
    m
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_modelo_forward_contra_cpu_e_dump() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let raiz = std::env::var_os("LASTRO_G4D2_REF").map(PathBuf::from);
    let calib_p = std::env::var_os("LASTRO_G4D2_CALIB_TSV").map(PathBuf::from);
    let (Some(gguf), Some(raiz), Some(calib_p)) = (gguf, raiz, calib_p) else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF, LASTRO_G4D2_REF ou LASTRO_G4D2_CALIB_TSV ausente)");
        panic!("SEM PROVA: variáveis ausentes");
    };
    let casos: Vec<String> = std::env::var("LASTRO_G4D2_CASOS").unwrap_or_else(|_| "p1,p2,p4".into()).split(',').map(|s| s.trim().to_string()).collect();
    let cal = le_tsv_calib(&calib_p);
    let falta = calib_incompleta(&cal);
    if !falta.is_empty() {
        println!("VEREDITO: SEM PROVA (calibração incompleta)");
        for f in &falta {
            println!("SEM-PROVA calibração: {f}");
        }
        panic!("SEM PROVA: calibração incompleta");
    }
    let lim = Limites(&cal);
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    confere_dims(&p);
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.expect("SEM PROVA: fonte do Groot"));
    let t0 = std::time::Instant::now();
    let pg = PesosGroot::carrega(&c);
    let mut modelo = modelo_gpu(&s, &c, &p, &pg);
    println!("modelo na GPU: {} bytes de pesos ({:.0} s para subir)", modelo.vram_pesos(), t0.elapsed().as_secs_f64());
    // 64 slots (214 MB) e 16 de pouso atravessando as 40 camadas: o cache faz acertos, faltas com despejo no decode e bypass no prefill; não muda nenhum número
    let mut cache = cache_gpu(&f, &s, 64, 16);
    let mut medidas: Vec<Medida> = Vec::new();
    let mut sem_prova: Vec<String> = Vec::new();
    let (mut tokens, mut trocas_gc, mut marcas_cd, mut ids_gd) = (0usize, 0usize, 0usize, 0usize);
    let mut deriva: BTreeMap<usize, f64> = BTreeMap::new();
    for caso in &casos {
        let dir = dump_dir(caso);
        let ids = match IdsDump::le(&dir) {
            Ok(i) => i,
            Err(e) => {
                sem_prova.push(format!("{caso}: dump: {e}"));
                continue;
            }
        };
        let passos = ids.passos();
        let ntok: usize = passos.iter().sum();
        let esperado = TOKENS_CASOS.iter().find(|(n, _)| n == caso).map(|x| x.1);
        let rf = match RefCaso::le(&raiz.join(caso)) {
            Ok(r) if r.confere(ntok, 5).is_ok() && Some(ntok) == esperado && r.tokens == ids.tokens() => r,
            Ok(r) => {
                sem_prova.push(format!("{caso}: referência com problema: {:?} (tokens do dump {ntok}, esperado {esperado:?}, ids iguais {})", r.confere(ntok, 5).err(), r.tokens == ids.tokens()));
                continue;
            }
            Err(e) => {
                sem_prova.push(format!("{caso}: referência ausente: {e}"));
                continue;
            }
        };
        modelo.reset(&s).unwrap_or_else(|e| falha_gpu(&format!("reset: {e}")));
        let tokens_entrada = ids.tokens();
        let mut cont = Contaminacao::default();
        let mut off = 0usize;
        let mut ok_caso = true;
        for (st, &n) in passos.iter().enumerate() {
            let dp = match dump_passo(&dir, st, n) {
                Ok(d) => d,
                Err(e) => {
                    sem_prova.push(format!("{caso} s{st}: {e}"));
                    ok_caso = false;
                    break;
                }
            };
            let ent = &tokens_entrada[off..off + n];
            let saidas = if st == 0 { modelo.prefill(&s, &mut cache, ent) } else { modelo.decode(&s, &mut cache, ent[0]).map(|o| vec![o]) };
            let saidas = saidas.unwrap_or_else(|e| falha_gpu(&format!("{caso} s{st}: {e}")));
            assert_eq!(saidas.len(), n);
            tokens += n;
            let mut dumps: Vec<DumpCamada> = Vec::with_capacity(NCAM);
            for il in 0..NCAM {
                match dump_camada(&dir, st, il, n) {
                    Ok(d) => dumps.push(d),
                    Err(e) => {
                        sem_prova.push(format!("{caso} s{st} L{il}: {e}"));
                        ok_caso = false;
                    }
                }
            }
            if !ok_caso {
                break;
            }
            for (k, so) in saidas.iter().enumerate() {
                let t = off + k;
                let mut anota = |il: isize, op: &'static str, referencia: &'static str, valor: f64, limite: f64, troca: bool| {
                    medidas.push(Medida { caso: caso.clone(), il, op, referencia, passo: st, token: t, valor, limite, troca });
                };
                // embedding: exato contra o CPU (mesma dequantização) e dentro do limite D contra o dump
                anota(-1, "embedding", "cpu", embedding_contra_cpu(&so.embedding, rf.emb(t)), 0.0, false);
                anota(-1, "embedding", "dump", l2_rel(&so.embedding, &dp.emb[k * D..(k + 1) * D]), lim.embedding_d(), false);
                for il in 0..NCAM {
                    let tr = &so.camadas[il];
                    let (probs_c, ids_cpu) = (rf.probs(t, il), rf.ids(t, il));
                    let (nd, legal) = troca_de_conjunto(probs_c, &tr.ids, &ids_cpu, lim.prob(il));
                    let contam_antes = cont.camada_contaminada(t, il);
                    if nd > 0 {
                        trocas_gc += 1;
                        cont.marca(t, il);
                    }
                    let troca_ids = nd > 0 && (legal || contam_antes);
                    let contam = cont.camada_contaminada(t, il);
                    anota(il as isize, "topk_ids", "cpu", nd as f64, 0.0, troca_ids);
                    let m = if finito(&tr.l_out) { l2_rel(&tr.l_out, rf.l_out(t, il)) } else { f64::INFINITY };
                    anota(il as isize, "l_out", "cpu", m, lim.l_out_c(il), contam);
                    // relato (sem limite): contra o dump, onde há linha
                    if let Some(row) = linha_dump(k, n, dumps[il].linhas) {
                        let dl = &dumps[il].l_out[row * D..(row + 1) * D];
                        let e = deriva.entry(il).or_insert(0.0);
                        *e = e.max(l2_rel(&tr.l_out, dl));
                        let ids_d: Vec<usize> = dumps[il].topk[row * NU..(row + 1) * NU].iter().map(|&v| v as usize).collect();
                        if troca_de_conjunto(probs_c, &tr.ids, &ids_d, 0.0).0 > 0 {
                            ids_gd += 1;
                        }
                        if troca_de_conjunto(probs_c, &ids_cpu, &ids_d, 0.0).0 > 0 {
                            marcas_cd += 1;
                        }
                    }
                }
            }
            // saída do passo: o último token
            let t_last = off + n - 1;
            let so = &saidas[n - 1];
            let (Some(g_norm), Some(g_log)) = (so.result_norm.as_ref(), so.logits.as_ref()) else {
                falha_gpu(&format!("{caso} s{st}: o último token não trouxe result_norm e logits"));
            };
            let contam_tok = cont.token_contaminado(t_last);
            let (c_norm, c_log) = (rf.norm(st), rf.logits(st));
            let (Some((a_g, _, _)), Some((a_c, c1, c2)), Some((a_d, d1, d2))) = (top1_top2(g_log), top1_top2(c_log), top1_top2(&dp.logits)) else {
                sem_prova.push(format!("{caso} s{st}: logits sem top-2 finito"));
                break;
            };
            if a_d != ids.argmax[st] {
                sem_prova.push(format!("{caso} s{st}: o argmax do result_output do dump ({a_d}) difere do ids.txt ({})", ids.argmax[st]));
                break;
            }
            match medidas_do_passo(caso, st, t_last, (g_norm, g_log), (c_norm, c_log), (&dp.norm, &dp.logits), contam_tok, &lim) {
                Ok(v) => medidas.extend(v),
                Err(e) => {
                    sem_prova.push(format!("{caso} s{st}: {e}"));
                    break;
                }
            }
            println!("{caso} s{st}: argmax gpu {a_g} cpu {a_c} dump {a_d}; margem cpu {:.4} dump {:.4}; tokens contaminados por troca de experts: {}", c1 - c2, d1 - d2, contam_tok);
            off += n;
        }
        if !ok_caso {
            continue;
        }
        eprintln!("{caso} feito ({:.0} s)", t0.elapsed().as_secs_f64());
    }
    let d = cache.diagnostico();
    let preso = (d.lotes_abertos, d.pinos, d.pouso_ocupados) != (0, 0, 0);
    let mut tsv = String::from("caso\tcamada\tpasso\ttoken\top\treferencia\tvalor\tlimite\tstatus\n");
    for m in &medidas {
        tsv.push_str(&format!("{}\t{}\t{}\t{}\t{}\t{}\t{:.6e}\t{:.6e}\t{}\n", m.caso, m.il, m.passo, m.token, m.op, m.referencia, m.valor, m.limite, m.status()));
    }
    let acima = reprovadas(&medidas);
    if let Some(sai) = std::env::var_os("LASTRO_G4D2_SAIDA") {
        std::fs::write(sai, &tsv).expect("gravar a tabela");
    }
    let mut razao: BTreeMap<(&str, &str), f64> = BTreeMap::new();
    for m in medidas.iter().filter(|m| !m.troca && m.limite > 0.0) {
        let e = razao.entry((m.op, m.referencia)).or_insert(0.0);
        *e = e.max(m.valor / m.limite);
    }
    for ((op, r), v) in &razao {
        println!("RAZAO-MAX {op} contra {r}: {v:.3} do limite");
    }
    let mut isentas: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for m in medidas.iter().filter(|m| m.status() == "troca") {
        *isentas.entry((m.op, m.referencia)).or_insert(0) += 1;
    }
    for ((op, r), n) in &isentas {
        println!("ISENTAS-POR-TROCA {op} contra {r}: {n} (relato)");
    }
    for (il, v) in &deriva {
        println!("DERIVA-DUMP L{il} l_out contra o dump (relato, sem limite): {v:.3e}");
    }
    println!(
        "medidas: {}; acima do limite: {}; tokens: {tokens}; trocas de conjunto de experts (GPU, CPU): {trocas_gc}; token-camadas com top-8 da GPU diferente do dump (relato): {ids_gd}; token-camadas com a marca CPU-dump (relato): {marcas_cd}; tempo {:.0} s",
        medidas.len(),
        acima.len(),
        t0.elapsed().as_secs_f64()
    );
    println!("cache: {:?}; diagnostico: {d:?}", cache.metricas());
    if !sem_prova.is_empty() {
        println!("VEREDITO: SEM PROVA");
        for m in &sem_prova {
            println!("SEM-PROVA {m}");
        }
        panic!("SEM PROVA: {} problema(s) de insumo", sem_prova.len());
    }
    if casos == ["p1", "p2", "p4"] && medidas.len() != MEDIDAS_ESPERADAS {
        println!("VEREDITO: SEM PROVA (medidas {} em vez de {MEDIDAS_ESPERADAS})", medidas.len());
        panic!("SEM PROVA: contagem de medidas {} diferente de {MEDIDAS_ESPERADAS}", medidas.len());
    }
    if medidas.is_empty() {
        println!("VEREDITO: SEM PROVA (nenhuma medida)");
        panic!("SEM PROVA: nenhuma medida");
    }
    if preso {
        println!("VEREDITO: REPROVA (o cache terminou com lote, pino ou pouso preso: {d:?})");
        panic!("REPROVA: lote preso");
    }
    if !acima.is_empty() {
        println!("VEREDITO: REPROVA");
        for a in acima.iter().take(40) {
            println!("ACIMA {a}");
        }
        panic!("REPROVA: {} medida(s) acima do limite", acima.len());
    }
    println!("VEREDITO: PASSA");
}

#[test]
#[ignore = "GPU: só com LASTRO_GPU_TESTES=1 (janela controlada)"]
fn gpu_modelo_erros_e_determinismo() {
    let Some(s) = sessao() else { return };
    let gguf = std::env::var_os("GROOT_GGUF").map(PathBuf::from).filter(|p| p.exists());
    let Some(gguf) = gguf else {
        println!("VEREDITO: SEM PROVA (GROOT_GGUF ausente)");
        panic!("SEM PROVA: GROOT_GGUF ausente");
    };
    let c = ConjuntoGguf::abrir(&gguf).expect("SEM PROVA: abrir o Groot");
    let p = ParamsQwen35Moe::de_conjunto(&c).expect("parâmetros");
    confere_dims(&p);
    // SAFETY: o GGUF do modelo é somente leitura e nenhum teste o altera.
    let f = Arc::new(unsafe { FonteExperts::de_conjunto(&c, NCAM) }.expect("SEM PROVA: fonte do Groot"));
    let pg = PesosGroot::carrega(&c);
    let mut m = modelo_gpu(&s, &c, &p, &pg);
    let mut cache = cache_gpu(&f, &s, 32, 16);
    let nada_preso = |cache: &CacheExperts<DispositivoCuda>, quando: &str| {
        let d = cache.diagnostico();
        assert_eq!((d.lotes_abertos, d.pinos, d.pouso_ocupados), (0, 0, 0), "{quando}: lote, pino ou pouso preso: {d:?}");
    };
    let prompt = [32u32, 6511, 2899];
    let decodes = [194_830u32, 3825];
    // 1. recusas ANTES de qualquer lançamento: não mudam o estado nem inutilizam o modelo
    assert!(matches!(m.prefill(&s, &mut cache, &[]), Err(ErroModeloGpu::Forma(_))), "sequência vazia");
    assert!(matches!(m.prefill(&s, &mut cache, &[1, VOCAB as u32]), Err(ErroModeloGpu::Forma(_))), "id fora do vocabulário no fim da sequência");
    assert!(matches!(m.decode(&s, &mut cache, VOCAB as u32), Err(ErroModeloGpu::Forma(_))), "id fora do vocabulário");
    assert!(matches!(m.decode(&s, &mut cache, u32::MAX), Err(ErroModeloGpu::Forma(_))), "id u32::MAX");
    assert!(matches!(m.prefill(&s, &mut cache, &vec![1u32; MAX_LEN + 1]), Err(ErroModeloGpu::Forma(_))), "sequência além da capacidade");
    assert!(matches!(m.embedding(&s, VOCAB as u32), Err(ErroModeloGpu::Forma(_))), "embedding fora do vocabulário");
    assert!(!m.inutilizado() && m.posicao() == 0, "as recusas não podem mudar o estado");
    assert!((0..NCAM).all(|il| m.camada(il).is_some_and(|c| c.posicoes() == 0 && !c.inutilizada())), "as recusas não podem avançar nenhuma camada");
    nada_preso(&cache, "depois das recusas");
    // 2. o embedding da GPU é bit a bit o do CPU (mesma dequantização) para ids de pontas do vocabulário
    for id in [0u32, 1, 32, 6511, 194_830, (VOCAB - 1) as u32] {
        let g = m.embedding(&s, id).unwrap_or_else(|e| falha_gpu(&format!("embedding {id}: {e}")));
        let por = bytes_linha_q8_0(D).unwrap();
        let esp = dequantiza_linha_q8_0(&pg.embd[id as usize * por..(id as usize + 1) * por], D).unwrap();
        assert_eq!(bits(&g), bits(&esp), "embedding do id {id}");
    }
    // 3. duas passagens com reset: bits iguais (acertos e faltas do cache dão os mesmos bits)
    let passa = |m: &mut ModeloGpu, cache: &mut CacheExperts<DispositivoCuda>| -> Vec<Vec<u32>> {
        let mut v = Vec::new();
        let saidas = m.prefill(&s, cache, &prompt).unwrap_or_else(|e| falha_gpu(&format!("prefill: {e}")));
        let u = saidas.last().unwrap();
        v.push(bits(u.result_norm.as_ref().unwrap()));
        v.push(bits(u.logits.as_ref().unwrap()));
        for &id in &decodes {
            let o = m.decode(&s, cache, id).unwrap_or_else(|e| falha_gpu(&format!("decode: {e}")));
            v.push(bits(&o.camadas.last().unwrap().l_out));
            v.push(bits(o.logits.as_ref().unwrap()));
        }
        v
    };
    let a = passa(&mut m, &mut cache);
    assert_eq!(m.posicao(), prompt.len() + decodes.len());
    assert!((0..NCAM).filter(|&il| m.dims().camada_eh_atencao(il)).all(|il| m.camada(il).unwrap().posicoes() == prompt.len() + decodes.len()), "cada camada de atenção tem de ter as posições do modelo");
    m.reset(&s).unwrap_or_else(|e| falha_gpu(&format!("reset: {e}")));
    assert!(!m.inutilizado() && m.posicao() == 0);
    let b = passa(&mut m, &mut cache);
    assert_eq!(a, b, "duas passagens com reset deram bits diferentes");
    nada_preso(&cache, "depois das passagens");
    // 4. a capacidade do KV: encher até `MAX_LEN` posições, a próxima é RECUSADA sem tocar a GPU (não inutiliza), e o reset recupera
    m.reset(&s).unwrap();
    for t in 0..MAX_LEN {
        m.prefill(&s, &mut cache, &[(t % 1000) as u32 + 1]).unwrap_or_else(|e| falha_gpu(&format!("token {t} de {MAX_LEN}: {e}")));
    }
    assert_eq!(m.posicao(), MAX_LEN);
    assert!(matches!(m.decode(&s, &mut cache, 5), Err(ErroModeloGpu::Forma(_))), "o token além de max_len deveria ser recusado");
    assert!(!m.inutilizado() && m.posicao() == MAX_LEN, "a recusa por capacidade não pode inutilizar nem avançar");
    m.reset(&s).unwrap();
    assert_eq!(passa(&mut m, &mut cache), a, "depois do reset a sequência nova tem de dar os bits da primeira");
    nada_preso(&cache, "depois da capacidade");
    // 5. falha no MEIO do forward (depois da camada 17, que é GDN, e depois da 19, de atenção): o modelo fica inutilizado, o passo seguinte volta `Inutil`,
    //    e o reset leva à sequência nova com os mesmos bits
    for k in [17usize, 19] {
        m.reset(&s).unwrap();
        m.prefill(&s, &mut cache, &prompt[..2]).unwrap_or_else(|e| falha_gpu(&format!("prefill antes da falha: {e}")));
        m.injeta_falha_apos_camada(Some(k));
        assert!(m.decode(&s, &mut cache, 7).is_err(), "a falha injetada deveria dar erro");
        assert!(m.inutilizado(), "um erro no meio do forward tem de inutilizar o modelo");
        assert!(matches!(m.decode(&s, &mut cache, 7), Err(ErroModeloGpu::Inutil)), "Inutil no passo seguinte");
        assert!(matches!(m.prefill(&s, &mut cache, &[7]), Err(ErroModeloGpu::Inutil)), "Inutil no prefill seguinte");
        nada_preso(&cache, "depois da falha no meio");
        m.reset(&s).unwrap_or_else(|e| falha_gpu(&format!("reset depois da falha: {e}")));
        assert!(!m.inutilizado());
        assert_eq!(passa(&mut m, &mut cache), a, "depois da falha na camada {k} e do reset a sequência nova tem de dar os mesmos bits");
    }
    // 6. reset que falha no fim (depois de as camadas terem mudado de estado): o modelo fica inutilizado, o passo seguinte volta `Inutil`
    m.reset(&s).unwrap();
    m.prefill(&s, &mut cache, &prompt).unwrap();
    assert!(m.reset_com_falha_injetada(&s).is_err());
    assert!(m.inutilizado(), "o reset que falha tem de deixar o modelo inutilizado");
    assert!(matches!(m.decode(&s, &mut cache, 7), Err(ErroModeloGpu::Inutil)));
    m.reset(&s).unwrap_or_else(|e| falha_gpu(&format!("reset completo: {e}")));
    assert!(!m.inutilizado());
    assert_eq!(passa(&mut m, &mut cache), a, "depois do reset completo a sequência nova tem de dar os mesmos bits");
    nada_preso(&cache, "no fim");
    println!("erros e determinismo: ok");
}
