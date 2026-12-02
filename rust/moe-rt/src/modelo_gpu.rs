//! G4d2: o MODELO completo do Qwen3.5 (`qwen35moe`, Groot) na GPU: embedding (tabela Q8_0 na VRAM), as 40 camadas do tronco
//! ([`CamadaGpu`] do G4d1, encadeadas), `output_norm` e `lm_head` (Q8_0, kernel do G1g), com o forward de prefill e de decode (token a token,
//! como o CPU). Plano e critério: `qual-runs/G4D2-MODELO-GPU-20261115/`.
//!
//! # O que este módulo faz
//! - Embedding: a linha Q8_0 do token é copiada da tabela que está na VRAM (cópia device para device) e dequantizada no host com a mesma função
//!   do CPU (`quant::dequantiza_linha_q8_0`), então o resultado é idêntico bit a bit ao `Modelo::embedding` do CPU. Nenhum kernel novo.
//! - 40 camadas: cada uma é uma [`CamadaGpu`] com pesos e estado próprios (GDN ou KV F32), todas compartilhando UM [`CamadaRascunho`] e UM cache de
//!   experts do G3b (o chamador cria o cache; ele atravessa as camadas).
//! - `output_norm`: o kernel `cam_rms` do G4d1 (divisão IEEE). `lm_head`: `gemv_q8` do G1g sobre `n_vocab` linhas.
//!
//! # Contas e fronteiras
//! As somas residuais e as viagens ao host que o G4d1 já tem continuam as mesmas (módulos congelados de G4a a G4c, G4d1 não foram alterados). O
//! `l_out` de uma camada sobe de novo à GPU como entrada da seguinte. Velocidade (retirar os trajetos pelo host e os `sync_on` por lançamento) é a G4e.
//!
//! # Estado e erro
//! - Nenhuma função daqui entra em pânico por entrada ou forma inválida: tudo volta como [`ErroModeloGpu`]; aritmética de tamanhos com `checked_*`.
//! - As recusas de entrada (id fora do vocabulário, sequência vazia, capacidade do KV) acontecem ANTES de qualquer lançamento: não mudam estado e não
//!   inutilizam o modelo. Um erro depois do primeiro lançamento de um token deixa o modelo INUTILIZADO ([`ErroModeloGpu::Inutil`]) até [`ModeloGpu::reset`],
//!   porque o estado de algumas camadas já andou e o das outras não.
//! - [`ModeloGpu::reset`] marca o modelo como inutilizado ANTES de resetar a primeira camada e só tira a marca depois que as 40 deram certo.
//!
//! # VRAM
//! [`DimsModelo::bytes_vram_pesos`] conta, com `checked_*`: a tabela de embedding, `output_norm`, o `lm_head` e, por camada, tudo que
//! [`DimsCamada::bytes_vram_pesos`] conta (normas, projeções, `alpha`/`beta`, núcleos da GDN e da atenção, roteador, shared expert). Os experts ficam no
//! cache, fora desta conta.
#![allow(unsafe_code)]
use crate::cache_experts::{CacheExperts, DispositivoCuda};
use crate::cache_sim::Fase;
use crate::camada_gpu::{cam_kernels, CamadaGpu, CamadaRascunho, DimsCamada, DimsMixer, ErroCamadaGpu, PesosCamada};
use crate::gdn_gpu::DimsGdn;
use crate::atn_gpu::DimsAtn;
use crate::moe_gpu::DimsMoe;
use crate::encadeia::{EsperaStream, Lanc, Lanca, Pendencia};
use crate::gemv_despacho::{gemv_q8_sel, gemv_q8_sel_l};
use crate::q8_gpu::bytes_linha;
use crate::quant::dequantiza_linha_q8_0;
use cuda_core::Stream;
use crate::perfil_g6::{Op as OpPerfil, SyncOp};
use cutile::prelude::*;
use cutile::tensor::PartitionMut;
use std::sync::Arc;

/// Limite do número de camadas aceito (folga larga sobre as 40 do Groot).
pub const MAX_CAMADAS: usize = 1024;

// ---------------------------------------------------------------------------------------------------------------------------------
// Erros

#[derive(Debug)]
pub enum ErroModeloGpu {
    /// Entrada ou dimensão recusada (não toca a GPU nem o estado).
    Forma(String),
    Cuda(String),
    /// Erro de uma camada (índice e causa).
    Camada { il: usize, erro: ErroCamadaGpu },
    /// O modelo falhou depois de mudar estado: chame `reset` antes de qualquer novo passo.
    Inutil,
}

impl std::fmt::Display for ErroModeloGpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ErroModeloGpu::Forma(m) => write!(f, "modelo_gpu: {m}"),
            ErroModeloGpu::Cuda(e) => write!(f, "modelo_gpu: {e}"),
            ErroModeloGpu::Camada { il, erro } => write!(f, "modelo_gpu (camada {il}): {erro}"),
            ErroModeloGpu::Inutil => write!(f, "modelo_gpu: modelo inutilizado por um erro anterior (chame reset)"),
        }
    }
}

impl std::error::Error for ErroModeloGpu {}

fn cuda<E: std::fmt::Debug>(e: E) -> ErroModeloGpu {
    ErroModeloGpu::Cuda(format!("{e:?}"))
}

fn forma(m: impl Into<String>) -> ErroModeloGpu {
    ErroModeloGpu::Forma(m.into())
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Dimensões

/// Dimensões do modelo (lidas do GGUF pelo chamador). A camada `il` é de atenção se `(il + 1) % intervalo_atencao == 0` e GDN nas demais (a regra do
/// `ParamsQwen35Moe::camada_recorrente`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DimsModelo {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub n_camadas: usize,
    pub intervalo_atencao: usize,
    pub gdn: DimsGdn,
    pub atn: DimsAtn,
    pub moe: DimsMoe,
}

/// Bytes de uma matriz Q8_0 `linhas x colunas` que o kernel endereça com `i32`: `None` se transborda ou passa de 2 GiB.
fn bytes_tabela(linhas: usize, colunas: usize) -> Option<usize> {
    let t = linhas.checked_mul(bytes_linha(colunas).ok()?)?;
    (t <= i32::MAX as usize).then_some(t)
}

impl DimsModelo {
    /// A camada `il` é de atenção? (`intervalo_atencao` 0 nunca é de atenção e é recusado em `valida`.)
    pub fn camada_eh_atencao(&self, il: usize) -> bool {
        self.intervalo_atencao != 0 && (il + 1) % self.intervalo_atencao == 0
    }

    /// Dimensões da camada `il` (sem conferir `il < n_camadas`).
    pub fn dims_camada(&self, il: usize) -> DimsCamada {
        let mixer = if self.camada_eh_atencao(il) { DimsMixer::Atn(self.atn) } else { DimsMixer::Gdn(self.gdn) };
        DimsCamada { n_embd: self.n_embd, eps: self.eps, mixer, moe: self.moe }
    }

    /// Quantas camadas são de atenção.
    pub fn n_atencao(&self) -> usize {
        (0..self.n_camadas).filter(|&il| self.camada_eh_atencao(il)).count()
    }

    /// Posições que o KV guarda (`atn.max_len`) quando há camada de atenção; sem camada de atenção não há limite de posição.
    pub fn capacidade(&self) -> usize {
        if self.n_atencao() > 0 {
            self.atn.max_len
        } else {
            usize::MAX
        }
    }

    /// Bytes de uma matriz Q8_0 `[n_vocab][n_embd]` (embedding e `lm_head`); `None` se transborda ou passa de 2 GiB.
    pub fn bytes_tabela_vocab(&self) -> Option<usize> {
        bytes_tabela(self.n_vocab, self.n_embd)
    }

    /// Confere o que os kernels e o host supõem; erro (nunca pânico) se não vale.
    pub fn valida(&self) -> Result<(), ErroModeloGpu> {
        if self.n_camadas == 0 || self.n_camadas > MAX_CAMADAS {
            return Err(forma(format!("n_camadas {} fora de 1..={MAX_CAMADAS}", self.n_camadas)));
        }
        if self.intervalo_atencao == 0 {
            return Err(forma("intervalo_atencao 0"));
        }
        if self.n_vocab < 2 || self.n_vocab > u32::MAX as usize {
            return Err(forma(format!("n_vocab {} precisa estar em 2..=2^32-1", self.n_vocab)));
        }
        if self.n_embd == 0 || !self.n_embd.is_power_of_two() || self.n_embd > (1 << 20) {
            return Err(forma(format!("n_embd {} precisa ser potência de dois até 2^20", self.n_embd)));
        }
        self.bytes_tabela_vocab().ok_or_else(|| forma(format!("a tabela {}x{} Q8_0 transborda ou passa de 2 GiB", self.n_vocab, self.n_embd)))?;
        for il in 0..self.n_camadas {
            self.dims_camada(il).valida().map_err(|erro| ErroModeloGpu::Camada { il, erro })?;
        }
        self.bytes_vram_pesos().ok_or_else(|| forma("bytes dos pesos transbordam"))?;
        Ok(())
    }

    /// Bytes de VRAM dos pesos do modelo: embedding (Q8_0), `output_norm` (F32), `lm_head` (Q8_0) e os pesos de cada camada (inclusive os núcleos da
    /// GDN e da atenção e as normas; sem os experts, que vivem no cache). `None` se transborda.
    pub fn bytes_vram_pesos(&self) -> Option<usize> {
        let tabela = self.bytes_tabela_vocab()?;
        let mut t = tabela.checked_mul(2)?.checked_add(self.n_embd.checked_mul(4)?)?;
        for il in 0..self.n_camadas {
            t = t.checked_add(self.dims_camada(il).bytes_vram_pesos()?)?;
        }
        Some(t)
    }
}

/// Pesos do modelo no layout do GGUF: `token_embd.weight` e `output.weight` Q8_0 `[n_vocab][n_embd]`, `output_norm.weight` F32 `[n_embd]` e as
/// camadas na ordem.
pub struct PesosModelo<'a> {
    pub token_embd: &'a [u8],
    pub output_norm: &'a [f32],
    pub output: &'a [u8],
    pub camadas: Vec<PesosCamada<'a>>,
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Ajudantes

fn sobe_bytes(s: &Arc<Stream>, b: &[u8]) -> Result<Tensor<u8>, ErroModeloGpu> {
    api::copy_host_vec_to_device(&Arc::new(b.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda)
}

fn sobe(s: &Arc<Stream>, v: &[f32]) -> Result<Tensor<f32>, ErroModeloGpu> {
    api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_op(s, OpPerfil::Sobe).map_err(cuda)
}

fn zeros(s: &Arc<Stream>, n: usize) -> Result<Tensor<f32>, ErroModeloGpu> {
    api::zeros::<f32>(&[n]).sync_op(s, OpPerfil::Aloca).map_err(cuda)
}

fn baixa(s: &Arc<Stream>, t: &Tensor<f32>, n: usize) -> Result<Vec<f32>, ErroModeloGpu> {
    let total: usize = t.shape().iter().map(|&v| v as usize).product();
    if n == 0 || n > total {
        return Err(forma(format!("leitura de {n} floats de um tensor de {total}")));
    }
    // unidade A: com `LASTRO_RASCUNHO=fixo` a descida é direta (sem tensor temporário nem cópia device-para-device)
    if crate::rascunho_fixo::fixo().map_err(forma)? {
        return crate::rascunho_fixo::baixa_direta(s, t, n).map_err(forma);
    }
    let tmp = api::zeros::<f32>(&[n]).sync_op(s, OpPerfil::Aloca).map_err(cuda)?;
    // SAFETY: `tmp` tem `n` floats e `t` tem `total >= n`; a cópia é na mesma stream e o `sync_on` abaixo espera.
    unsafe { cuda_core::memcpy_dtod_async::<f32>(tmp.device_pointer().cu_deviceptr() as u64, t.device_pointer().cu_deviceptr() as u64, n, s).map_err(cuda)? };
    api::copy_device_to_host_vec(&Arc::new(tmp)).sync_op(s, OpPerfil::Baixa).map_err(cuda)
}

fn confere_finito(nome: &str, v: &[f32]) -> Result<(), ErroModeloGpu> {
    match v.iter().position(|x| !x.is_finite()) {
        None => Ok(()),
        Some(i) => Err(forma(format!("{nome}: valor não finito no índice {i}"))),
    }
}

fn addr(t: &Tensor<u8>) -> u64 {
    t.device_pointer().cu_deviceptr() as u64
}

fn bytes_do_tensor_u8(t: &Tensor<u8>) -> usize {
    t.shape().iter().map(|&v| v as usize).product()
}

/// Marca `inutil` antes de `reset` rodar e só a limpa se ele terminar com sucesso.
fn reset_marcando(inutil: &mut bool, reset: impl FnOnce() -> Result<(), ErroModeloGpu>) -> Result<(), ErroModeloGpu> {
    *inutil = true;
    reset()?;
    *inutil = false;
    Ok(())
}

/// Recusa de uma sequência de entrada ANTES de tocar a GPU ou o estado: vazia, id fora do vocabulário ou que passa da capacidade do KV.
pub fn confere_sequencia(ids: &[u32], n_vocab: usize, pos: usize, capacidade: usize) -> Result<(), ErroModeloGpu> {
    if ids.is_empty() {
        return Err(forma("sequência vazia"));
    }
    if let Some(&ruim) = ids.iter().find(|&&i| i as usize >= n_vocab) {
        return Err(forma(format!("token {ruim} fora do vocabulário ({n_vocab})")));
    }
    let fim = pos.checked_add(ids.len()).ok_or_else(|| forma("posição transborda"))?;
    if fim > capacidade {
        return Err(forma(format!("{} tokens a partir da posição {pos} passam da capacidade do KV ({capacidade})", ids.len())));
    }
    Ok(())
}

/// Índice do maior valor e os dois maiores valores; empate fica com o índice menor (como o `argmax` do llama.cpp). `None` se há menos de dois
/// valores ou algum não é finito.
pub fn top1_top2(v: &[f32]) -> Option<(u32, f32, f32)> {
    if v.len() < 2 || v.len() > u32::MAX as usize || v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let (mut i1, mut t1, mut t2) = (0usize, v[0], f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x > t1 {
            t2 = t1;
            t1 = x;
            i1 = i;
        } else if x > t2 {
            t2 = x;
        }
    }
    Some((i1 as u32, t1, t2))
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Saídas

/// O que uma camada produziu num token (cópias no host).
#[derive(Clone, Debug)]
pub struct TracoCamada {
    pub l_out: Vec<f32>,
    /// Ids do top-8 do roteador, na ordem do roteador.
    pub ids: Vec<usize>,
    pub probs: Vec<f32>,
}

/// O que o modelo produziu para um token.
#[derive(Clone, Debug)]
pub struct SaidaToken {
    /// A linha do embedding (a entrada da camada 0).
    pub embedding: Vec<f32>,
    /// Uma entrada por camada.
    pub camadas: Vec<TracoCamada>,
    /// `rms(x_final) * output_norm` e os logits (`n_vocab`); só no token pedido.
    pub result_norm: Option<Vec<f32>>,
    pub logits: Option<Vec<f32>>,
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Modelo

/// O modelo na GPU: pesos e estado próprios. Campos privados.
pub struct ModeloGpu {
    d: DimsModelo,
    embd: Tensor<u8>,
    out_norm: Tensor<f32>,
    lm_head: Tensor<u8>,
    camadas: Vec<CamadaGpu>,
    rasc: CamadaRascunho,
    x: Tensor<f32>,
    xn: Tensor<f32>,
    logits: Tensor<f32>,
    por_linha: usize,
    pos: usize,
    geracao: u64,
    inutil: bool,
    vram_pesos: usize,
    /// SÓ TESTE: falha injetada depois da camada `k` do próximo token.
    falha_apos: Option<usize>,
}

impl ModeloGpu {
    /// Sobe os pesos (embedding, `output_norm`, `lm_head` e as camadas) e zera o estado.
    pub fn novo(s: &Arc<Stream>, d: DimsModelo, w: &PesosModelo) -> Result<Self, ErroModeloGpu> {
        d.valida()?;
        let e = d.n_embd;
        let tabela = d.bytes_tabela_vocab().ok_or_else(|| forma("tabela do vocabulário inválida"))?;
        for (nome, b) in [("token_embd", w.token_embd), ("output", w.output)] {
            if b.len() != tabela {
                return Err(forma(format!("{nome} com {} bytes, esperado {tabela} ({}x{e} Q8_0)", b.len(), d.n_vocab)));
            }
        }
        if w.output_norm.len() != e {
            return Err(forma(format!("output_norm com {} valores, esperado {e}", w.output_norm.len())));
        }
        confere_finito("output_norm", w.output_norm)?;
        if w.camadas.len() != d.n_camadas {
            return Err(forma(format!("{} camadas de pesos, esperado {}", w.camadas.len(), d.n_camadas)));
        }
        let declarado = d.bytes_vram_pesos().ok_or_else(|| forma("bytes dos pesos transbordam"))?;
        let por_linha = bytes_linha(e).map_err(|er| forma(er.to_string()))?;
        let embd = sobe_bytes(s, w.token_embd)?;
        let lm_head = sobe_bytes(s, w.output)?;
        let out_norm = sobe(s, w.output_norm)?;
        let mut camadas = Vec::with_capacity(d.n_camadas);
        for (il, pc) in w.camadas.iter().enumerate() {
            camadas.push(CamadaGpu::novo(s, d.dims_camada(il), il, pc).map_err(|erro| ErroModeloGpu::Camada { il, erro })?);
        }
        let n_gdn = d.n_camadas - d.n_atencao();
        let rasc = CamadaRascunho::novo(
            s,
            e,
            d.eps,
            (n_gdn > 0).then_some(d.gdn),
            (d.n_atencao() > 0).then_some(d.atn),
            d.moe,
        )
        .map_err(|erro| forma(format!("rascunho: {erro}")))?;
        // a conta que o módulo guarda: os tensores próprios (medidos pela forma) mais os das camadas (a conta de cada `DimsCamada`)
        let proprios = bytes_do_tensor_u8(&embd).checked_add(bytes_do_tensor_u8(&lm_head)).and_then(|t| t.checked_add(e.checked_mul(4)?)).ok_or_else(|| forma("bytes transbordam"))?;
        let mut vram_pesos = proprios;
        for c in &camadas {
            vram_pesos = vram_pesos.checked_add(c.dims().bytes_vram_pesos().ok_or_else(|| forma("bytes de uma camada transbordam"))?).ok_or_else(|| forma("bytes transbordam"))?;
        }
        if vram_pesos != declarado {
            return Err(forma(format!("VRAM de pesos medida {vram_pesos} diferente da declarada {declarado}")));
        }
        Ok(Self {
            d,
            embd,
            out_norm,
            lm_head,
            camadas,
            rasc,
            x: zeros(s, e)?,
            xn: zeros(s, e)?,
            logits: zeros(s, d.n_vocab)?,
            por_linha,
            pos: 0,
            geracao: 1,
            inutil: false,
            vram_pesos,
            falha_apos: None,
        })
    }

    /// R3 (`LASTRO_R3=on`): liga a tabela expert→endereço em todas as camadas e os kernels no rascunho. Exige o cache em residência total
    /// (`CacheExperts::preload_all`); chame de novo se trocar de cache.
    pub fn enable_resident(&mut self, s: &Arc<Stream>, cache: &CacheExperts<DispositivoCuda>) -> Result<(), ErroModeloGpu> {
        let addresses = cache.address_table().ok_or_else(|| forma("R3: o cache não está em residência total (chame preload_all)"))?;
        for (il, c) in self.camadas.iter_mut().enumerate() {
            c.enable_resident(s, &addresses, cache.instance_id()).map_err(|erro| ErroModeloGpu::Camada { il, erro })?;
        }
        self.rasc.enable_resident(s).map_err(|erro| forma(format!("rascunho: {erro}")))?;
        Ok(())
    }

    pub fn dims(&self) -> DimsModelo {
        self.d
    }

    /// Bytes de VRAM dos pesos do modelo (a mesma conta de [`DimsModelo::bytes_vram_pesos`], conferida contra os tensores na construção).
    pub fn vram_pesos(&self) -> usize {
        self.vram_pesos
    }

    /// Tokens já consumidos na sequência atual.
    pub fn posicao(&self) -> usize {
        self.pos
    }

    pub fn inutilizado(&self) -> bool {
        self.inutil
    }

    /// Camada `il` (só leitura: estado, posições).
    pub fn camada(&self, il: usize) -> Option<&CamadaGpu> {
        self.camadas.get(il)
    }

    /// SÓ TESTE: o próximo token falha (erro `Forma`) depois de a camada `k` terminar, pelo caminho normal de erro.
    #[doc(hidden)]
    pub fn injeta_falha_apos_camada(&mut self, k: Option<usize>) {
        self.falha_apos = k;
    }

    /// Sequência nova: estado de todas as camadas zerado e posição 0. O modelo é marcado como INUTILIZADO antes de o reset da primeira camada
    /// começar e a marca só sai depois de as camadas terem dado certo.
    pub fn reset(&mut self, s: &Arc<Stream>) -> Result<(), ErroModeloGpu> {
        let (camadas, pos) = (&mut self.camadas, &mut self.pos);
        reset_marcando(&mut self.inutil, || {
            for (il, c) in camadas.iter_mut().enumerate() {
                c.reset(s).map_err(|erro| ErroModeloGpu::Camada { il, erro })?;
            }
            *pos = 0;
            Ok(())
        })
    }

    /// SÓ TESTE: o reset real das camadas seguido de uma falha injetada, pelo mesmo caminho de marca de [`Self::reset`].
    #[doc(hidden)]
    pub fn reset_com_falha_injetada(&mut self, s: &Arc<Stream>) -> Result<(), ErroModeloGpu> {
        let (camadas, pos) = (&mut self.camadas, &mut self.pos);
        reset_marcando(&mut self.inutil, || {
            for (il, c) in camadas.iter_mut().enumerate() {
                c.reset(s).map_err(|erro| ErroModeloGpu::Camada { il, erro })?;
            }
            *pos = 0;
            Err(forma("falha injetada depois de o reset das camadas ter mudado o estado"))
        })
    }

    /// A linha de embedding do token `id`: copia os bytes da linha Q8_0 da tabela da VRAM e dequantiza no host (a conta do CPU). Erro se `id` está fora
    /// do vocabulário. Não muda estado.
    pub fn embedding(&self, s: &Arc<Stream>, id: u32) -> Result<Vec<f32>, ErroModeloGpu> {
        let _perfil = crate::perfil_g6::escopo(crate::perfil_g6::Comp::Embedding);
        let i = id as usize;
        if i >= self.d.n_vocab {
            return Err(forma(format!("token {id} fora do vocabulário ({})", self.d.n_vocab)));
        }
        let por = self.por_linha;
        let off = i.checked_mul(por).ok_or_else(|| forma("deslocamento da linha transborda"))?;
        let tabela = bytes_do_tensor_u8(&self.embd);
        if off.checked_add(por).is_none_or(|fim| fim > tabela) {
            return Err(forma("linha do embedding fora da tabela"));
        }
        let tmp = sobe_bytes(s, &vec![0u8; por])?;
        // SAFETY: a linha `[off, off + por)` está dentro da tabela (conferido acima, `id < n_vocab`); `tmp` tem `por` bytes; a cópia é na mesma stream e
        // o `sync_on` abaixo espera.
        unsafe { cuda_core::memcpy_dtod_async::<u8>(addr(&tmp), addr(&self.embd) + off as u64, por, s).map_err(cuda)? };
        let bytes = api::copy_device_to_host_vec(&Arc::new(tmp)).sync_op(s, OpPerfil::Baixa).map_err(cuda)?;
        let _cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::Embedding);
        dequantiza_linha_q8_0(&bytes, self.d.n_embd).map_err(|e| forma(e.to_string()))
    }

    /// Processa `ids` em ordem como PREFILL (cache de experts sem despejo), a partir da posição atual, e devolve um [`SaidaToken`] por token; só o
    /// ÚLTIMO traz `result_norm` e logits. A sequência é conferida por inteiro antes de qualquer lançamento ([`confere_sequencia`]).
    pub fn prefill(&mut self, s: &Arc<Stream>, cache: &mut CacheExperts<DispositivoCuda>, ids: &[u32]) -> Result<Vec<SaidaToken>, ErroModeloGpu> {
        if self.inutil {
            return Err(ErroModeloGpu::Inutil);
        }
        confere_sequencia(ids, self.d.n_vocab, self.pos, self.d.capacidade())?;
        let mut saidas = Vec::with_capacity(ids.len());
        for (n, &id) in ids.iter().enumerate() {
            saidas.push(self.token(s, cache, id, Fase::Prefill, n + 1 == ids.len())?);
        }
        Ok(saidas)
    }

    /// Um token de DECODE (cache LRU) com `result_norm` e logits. Os ids são os que o chamador força (o decode forçado do critério).
    ///
    /// Só aceita o cache com o dispositivo CUDA REAL (os endereços dos slots vão para kernels `unsafe` que não conferem limites): com um dispositivo
    /// simulado o código não compila.
    ///
    /// ```compile_fail
    /// use moe_rt::cache_experts::{CacheExperts, Dispositivo, ErroCache};
    /// use moe_rt::modelo_gpu::ModeloGpu;
    /// struct Falso;
    /// impl Dispositivo for Falso {
    ///     fn alocar(&mut self, _: u64) -> Result<u64, ErroCache> { Ok(0) }
    ///     fn staging_bytes(&self) -> u64 { 0 }
    ///     fn copiar_para_device(&mut self, _: u64, _: &[&[u8]]) -> Result<(), ErroCache> { Ok(()) }
    ///     fn sincronizar(&mut self) -> Result<(), ErroCache> { Ok(()) }
    ///     fn ler_device(&mut self, _: u64, _: &mut [u8]) -> Result<(), ErroCache> { Ok(()) }
    /// }
    /// fn f(m: &mut ModeloGpu, s: &std::sync::Arc<cuda_core::Stream>, c: &mut CacheExperts<Falso>) {
    ///     let _ = m.decode(s, c, 1);
    /// }
    /// ```
    ///
    /// A mesma chamada com o dispositivo CUDA real compila:
    ///
    /// ```no_run
    /// use moe_rt::cache_experts::{CacheExperts, DispositivoCuda};
    /// use moe_rt::modelo_gpu::ModeloGpu;
    /// fn f(m: &mut ModeloGpu, s: &std::sync::Arc<cuda_core::Stream>, c: &mut CacheExperts<DispositivoCuda>) {
    ///     let _ = m.decode(s, c, 1);
    /// }
    /// ```
    pub fn decode(&mut self, s: &Arc<Stream>, cache: &mut CacheExperts<DispositivoCuda>, id: u32) -> Result<SaidaToken, ErroModeloGpu> {
        if self.inutil {
            return Err(ErroModeloGpu::Inutil);
        }
        confere_sequencia(&[id], self.d.n_vocab, self.pos, self.d.capacidade())?;
        self.token(s, cache, id, Fase::Decode, true)
    }

    /// Um token pelas camadas. Um erro aqui inutiliza o modelo (o estado de parte das camadas já andou).
    fn token(&mut self, s: &Arc<Stream>, cache: &mut CacheExperts<DispositivoCuda>, id: u32, fase: Fase, com_logits: bool) -> Result<SaidaToken, ErroModeloGpu> {
        let _perfil_token = crate::perfil_g6::mede(crate::perfil_g6::Op::Token);
        crate::perfil_seg::inicia(fase == Fase::Decode && com_logits).map_err(forma)?;
        crate::event_profile::begin_step(fase == Fase::Decode && com_logits).map_err(forma)?;
        let r = self.token_interno(s, cache, id, fase, com_logits);
        crate::perfil_seg::termina(r.is_ok());
        crate::event_profile::end_step(r.is_ok());
        if r.is_err() {
            self.inutil = true;
            // SAFETY: só espera a stream; lançamentos pendentes não podem sobreviver a tensores soltos no erro.
            let _ = unsafe { s.synchronize() };
        }
        r
    }

    fn token_interno(&mut self, s: &Arc<Stream>, cache: &mut CacheExperts<DispositivoCuda>, id: u32, fase: Fase, com_logits: bool) -> Result<SaidaToken, ErroModeloGpu> {
        let e = self.d.n_embd;
        let embedding = self.embedding(s, id)?;
        confere_finito("embedding", &embedding)?;
        let mut x = embedding.clone();
        let mut traco = Vec::with_capacity(self.camadas.len());
        crate::perfil_seg::marca(crate::perfil_seg::Seg::Embedding);
        let falha_apos = self.falha_apos.take();
        for il in 0..self.camadas.len() {
            let geracao = self.geracao;
            self.geracao = self.geracao.checked_add(1).ok_or_else(|| forma("contador de gerações transborda"))?;
            crate::perfil_g6::define_camada(Some(il));
            let o = {
                let _perfil_camada = crate::perfil_g6::mede(crate::perfil_g6::Op::Camada);
                self.camadas[il].passo(s, &mut self.rasc, cache, &x, fase, geracao).map_err(|erro| ErroModeloGpu::Camada { il, erro })?
            };
            let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::Outro);
            x = o.l_out.clone();
            traco.push(TracoCamada { l_out: o.l_out, ids: o.roteamento.ids().to_vec(), probs: o.roteamento.probs().to_vec() });
            drop(_perfil_cpu);
            crate::perfil_seg::marca(crate::perfil_seg::Seg::HostCamada);
            if falha_apos == Some(il) {
                return Err(forma(format!("falha injetada depois da camada {il}")));
            }
        }
        crate::perfil_g6::define_camada(None);
        self.pos += 1;
        if !com_logits {
            return Ok(SaidaToken { embedding, camadas: traco, result_norm: None, logits: None });
        }
        let _perfil_head = crate::perfil_g6::escopo(crate::perfil_g6::Comp::LmHead);
        // `LASTRO_ENCADEIA` é lida UMA vez na cauda do token (como em `CamadaGpu::passo_interno`); `ref` devolve `Sync` e o código abaixo é o de sempre
        let primeira = self.camadas.first().ok_or_else(|| forma("modelo sem camadas"))?;
        let lanc = crate::encadeia::lanc_do_passo(|| primeira.prereq_encadeia()).map_err(forma)?;
        if lanc == Lanc::Async {
            return self.cauda_encadeada(s, &x, embedding, traco);
        }
        if crate::rascunho_fixo::fixo().map_err(forma)? {
            crate::rascunho_fixo::sobe_em(s, &mut self.x, &x).map_err(forma)?;
        } else {
            self.x = sobe(s, &x)?;
        }
        // SAFETY: `unchecked_accesses`; `xn`, `x` e `out_norm` têm `n_embd` floats (construção), `n_embd` é potência de dois (`valida`); campos privados;
        // o lançamento espera a stream.
        unsafe {
            cam_kernels::cam_rms((&mut self.xn).partition([e]), &self.x, &self.out_norm, self.d.eps).generics(vec![e.to_string()]).sync_op(s, OpPerfil::Kernel).map_err(cuda)?;
        }
        let result_norm = baixa(s, &self.xn, e)?;
        confere_finito("result_norm", &result_norm)?;
        // SAFETY: `output` `[n_vocab][n_embd]` tem exatamente `bytes_tabela_vocab` bytes (conferido em `novo`, cabe em 2 GiB) e vive em `self`; o endereço de
        // `cudaMalloc` é alinhado; `xn` tem `n_embd` floats e `logits` tem `n_vocab`; o lançamento espera a stream.
        unsafe { gemv_q8_sel(s, addr(&self.lm_head), self.d.n_vocab, e, &self.xn, &mut self.logits).map_err(|er| ErroModeloGpu::Cuda(er.to_string()))? };
        let logits = baixa(s, &self.logits, self.d.n_vocab)?;
        let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::LmHead);
        confere_finito("logits", &logits)?;
        drop(_perfil_cpu);
        Ok(SaidaToken { embedding, camadas: traco, result_norm: Some(result_norm), logits: Some(logits) })
    }

    /// G16 etapa 4 (`LASTRO_ENCADEIA=on`): a cauda do modelo encadeada: subida de `x` enfileirada, norma final e gemv da cabeça sem esperar, e UMA descida
    /// (`result_norm` e logits, `baixa_varias`). Mesmos kernels e argumentos da cauda de `ref`.
    fn cauda_encadeada(&mut self, s: &Arc<Stream>, x: &[f32], embedding: Vec<f32>, traco: Vec<TracoCamada>) -> Result<SaidaToken, ErroModeloGpu> {
        let e = self.d.n_embd;
        let mut pend = Pendencia::nova(EsperaStream(s));
        pend.lancou();
        // SAFETY: `x` (parâmetro) vive e não é escrito até a `baixa_varias` abaixo, que espera a stream; `self.x` tem `n_embd` floats (conferido por `enfileira_em`).
        unsafe { crate::rascunho_fixo::enfileira_em(s, &mut self.x, x).map_err(forma)? };
        // SAFETY: `unchecked_accesses`; `xn`, `x` e `out_norm` têm `n_embd` floats (construção), `n_embd` é potência de dois (`valida`); campos privados que vivem
        // até a `baixa_varias`; `output` `[n_vocab][n_embd]` tem exatamente `bytes_tabela_vocab` bytes (conferido em `novo`) e vive em `self`; `xn` tem `n_embd` floats e
        // `logits` tem `n_vocab`.
        unsafe {
            cam_kernels::cam_rms((&mut self.xn).partition([e]), &self.x, &self.out_norm, self.d.eps).generics(vec![e.to_string()]).lanca(s, Lanc::Async, OpPerfil::Kernel).map_err(cuda)?;
            gemv_q8_sel_l(s, Lanc::Async, addr(&self.lm_head), self.d.n_vocab, e, &self.xn, &mut self.logits).map_err(|er| ErroModeloGpu::Cuda(er.to_string()))?;
        }
        let mut v = crate::rascunho_fixo::baixa_varias(s, &[(&self.xn, e), (&self.logits, self.d.n_vocab)]).map_err(forma)?.into_iter();
        pend.esperou();
        let (Some(result_norm), Some(logits)) = (v.next(), v.next()) else {
            return Err(forma("baixa_varias devolveu menos de dois vetores"));
        };
        confere_finito("result_norm", &result_norm)?;
        let _perfil_cpu = crate::perfil_g6::cpu(crate::perfil_g6::Comp::LmHead);
        confere_finito("logits", &logits)?;
        drop(_perfil_cpu);
        crate::perfil_seg::marca(crate::perfil_seg::Seg::Cauda);
        Ok(SaidaToken { embedding, camadas: traco, result_norm: Some(result_norm), logits: Some(logits) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orcamento_g4::FormatoKv;

    fn groot() -> DimsModelo {
        DimsModelo {
            n_embd: 2048,
            n_vocab: 248_320,
            eps: 1e-6,
            n_camadas: 40,
            intervalo_atencao: 4,
            gdn: DimsGdn { d_conv: 4, n_k: 16, n_v: 32, head: 128, eps: 1e-6 },
            atn: DimsAtn { n_head: 16, n_kv: 2, head: 256, n_rot: 64, rope_base: 1e7, sections: [11, 11, 10, 0], eps: 1e-6, max_len: 64, formato: FormatoKv::F32 },
            moe: DimsMoe { n_embd: 2048, n_expert: 128, n_usados: 8, n_ff_exp: 512, n_ff_shexp: 512 },
        }
    }

    #[test]
    fn groot_valida_e_a_vram_de_pesos_soma_tudo() {
        let d = groot();
        d.valida().unwrap();
        assert_eq!((d.n_atencao(), d.n_camadas - d.n_atencao()), (10, 30));
        assert_eq!((0..40).filter(|&i| d.camada_eh_atencao(i)).collect::<Vec<_>>(), vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        // tabela 248.320 x 2.048 em Q8_0: 248.320 x 2.176 bytes
        let tabela = 248_320usize * 2176;
        assert_eq!(tabela, 540_344_320);
        assert_eq!(d.bytes_tabela_vocab(), Some(tabela));
        let (g, a) = (d.dims_camada(0).bytes_vram_pesos().unwrap(), d.dims_camada(3).bytes_vram_pesos().unwrap());
        assert_eq!(d.bytes_vram_pesos(), Some(2 * tabela + 2048 * 4 + 30 * g + 10 * a));
        assert_eq!(d.capacidade(), 64);
    }

    #[test]
    fn dimensoes_recusadas_sem_panic() {
        let d = groot();
        for r in [
            DimsModelo { n_camadas: 0, ..d },
            DimsModelo { n_camadas: MAX_CAMADAS + 1, ..d },
            DimsModelo { intervalo_atencao: 0, ..d },
            DimsModelo { n_vocab: 0, ..d },
            DimsModelo { n_vocab: 1, ..d },
            DimsModelo { n_vocab: usize::MAX, ..d },
            DimsModelo { n_vocab: 1 << 24, ..d },
            DimsModelo { n_embd: 0, ..d },
            DimsModelo { n_embd: 1000, ..d },
            DimsModelo { n_embd: usize::MAX, ..d },
            DimsModelo { eps: f32::NAN, ..d },
            DimsModelo { eps: 1e-5, ..d },
            DimsModelo { moe: DimsMoe { n_embd: 1024, ..d.moe }, ..d },
            DimsModelo { atn: DimsAtn { formato: FormatoKv::F16, ..d.atn }, ..d },
        ] {
            assert!(r.valida().is_err(), "{r:?}");
        }
        // a conta com tabela enorme não transborda em silêncio
        assert!(DimsModelo { n_vocab: usize::MAX, ..d }.bytes_vram_pesos().is_none());
    }

    #[test]
    fn sem_camada_de_atencao_nao_ha_limite_de_posicao_e_tudo_atencao_vale() {
        let d = DimsModelo { n_camadas: 3, ..groot() };
        d.valida().unwrap();
        assert_eq!(d.n_atencao(), 0);
        assert_eq!(d.capacidade(), usize::MAX);
        let tudo = DimsModelo { intervalo_atencao: 1, n_camadas: 2, ..groot() };
        tudo.valida().unwrap();
        assert_eq!(tudo.n_atencao(), 2);
    }

    #[test]
    fn sequencia_recusada_antes_de_tocar_a_gpu() {
        assert!(confere_sequencia(&[], 10, 0, 64).is_err());
        assert!(confere_sequencia(&[10], 10, 0, 64).is_err());
        assert!(confere_sequencia(&[3, 9], 10, 0, 64).is_ok());
        assert!(confere_sequencia(&[3; 64], 10, 0, 64).is_ok());
        assert!(confere_sequencia(&[3; 65], 10, 0, 64).is_err());
        assert!(confere_sequencia(&[3], 10, 64, 64).is_err());
        assert!(confere_sequencia(&[3], 10, 63, 64).is_ok());
        assert!(confere_sequencia(&[3, 3], 10, usize::MAX, usize::MAX).is_err());
        assert!(confere_sequencia(&[3, 3], 10, 5, usize::MAX).is_ok());
    }

    #[test]
    fn top1_top2_desempata_pelo_menor_indice_e_recusa_nao_finito() {
        assert_eq!(top1_top2(&[1.0, 3.0, 2.0]), Some((1, 3.0, 2.0)));
        assert_eq!(top1_top2(&[3.0, 3.0, 1.0]), Some((0, 3.0, 3.0)));
        assert_eq!(top1_top2(&[1.0, 5.0, 5.0, 4.0]), Some((1, 5.0, 5.0)));
        assert_eq!(top1_top2(&[2.0, 1.0]), Some((0, 2.0, 1.0)));
        assert_eq!(top1_top2(&[1.0]), None);
        assert_eq!(top1_top2(&[]), None);
        assert_eq!(top1_top2(&[1.0, f32::NAN]), None);
        assert_eq!(top1_top2(&[f32::INFINITY, 1.0]), None);
    }

    #[test]
    fn reset_marca_antes_e_so_limpa_no_sucesso() {
        let mut inutil = false;
        let mut viu_marca = false;
        reset_marcando(&mut inutil, || Ok(())).unwrap();
        assert!(!inutil);
        // falha no meio: a marca fica e estava ligada durante o reset
        let r = reset_marcando(&mut inutil, || {
            viu_marca = true;
            Err(forma("camada 17 falhou"))
        });
        assert!(r.is_err() && inutil && viu_marca);
        // continua inutilizado se o reset seguinte falha, e se recupera quando dá certo
        assert!(reset_marcando(&mut inutil, || Err(forma("x"))).is_err() && inutil);
        reset_marcando(&mut inutil, || Ok(())).unwrap();
        assert!(!inutil);
    }

    #[test]
    fn bytes_tabela_recusa_zero_nao_multiplo_e_mais_de_2_gib() {
        assert_eq!(bytes_tabela(8, 64), Some(8 * 2 * 34));
        assert_eq!(bytes_tabela(8, 0), None);
        assert_eq!(bytes_tabela(8, 33), None);
        assert_eq!(bytes_tabela(usize::MAX, 64), None);
        assert_eq!(bytes_tabela(1 << 24, 4096), None);
    }
}
