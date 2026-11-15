//! G4 (sem GPU): estado por tipo de camada e orçamento de VRAM completo, como funções puras.
//!
//! Nada aqui aloca memória de dispositivo nem lê pesos: só aritmética sobre tamanhos (lidos do índice do GGUF, de
//! [`ParamsQwen35Moe`] ou do `config.json` do Granite). Quem aloca de verdade é a janela GPU do G4, depois.
//!
//! - [`PlanoEstado`]: um [`EstadoCamada`] por camada do tronco. `qwen35moe`: atenção (KV com cabeça 256) só nas camadas de
//!   atenção e estado GDN + conv em F32 nas lineares. Granite: toda camada é de atenção. O formato do KV é parâmetro
//!   ([`FormatoKv`]); por decisão do Breno (14/11/2026) o padrão é F32 até medir contexto longo.
//! - [`InventarioBytes`]: bytes por componente a partir de (nome, bytes) de cada tensor.
//! - [`orcamento`]: residente + KV + estado + workspace + cache de experts + pouso, contra a VRAM declarada.
use crate::gguf::{ConjuntoGguf, ParamsQwen35Moe};
use crate::model::Config as GraniteConfig;

/// Formato dos elementos do KV cache. O estado GDN e a conv são sempre F32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatoKv {
    F32,
    F16,
}

impl FormatoKv {
    pub fn bytes(self) -> u64 {
        match self {
            FormatoKv::F32 => 4,
            FormatoKv::F16 => 2,
        }
    }
}

/// O que uma camada guarda entre tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EstadoCamada {
    /// KV cache: `kv_heads * (dim_k + dim_v)` elementos por token.
    Atencao { kv_heads: u64, dim_k: u64, dim_v: u64 },
    /// Gated DeltaNet: janela da convolução (`conv_canais * (d_conv - 1)`) e matriz por cabeça (`n_v_heads * head_v * head_k`), F32.
    Gdn { conv_elems: u64, ssm_elems: u64 },
}

impl EstadoCamada {
    pub fn eh_atencao(&self) -> bool {
        matches!(self, EstadoCamada::Atencao { .. })
    }

    /// Elementos de K e V por token (0 para GDN).
    /// `None` se a conta transborda u64.
    pub fn kv_elems_por_token(&self) -> Option<u64> {
        match *self {
            EstadoCamada::Atencao { kv_heads, dim_k, dim_v } => kv_heads.checked_mul(dim_k.checked_add(dim_v)?),
            EstadoCamada::Gdn { .. } => Some(0),
        }
    }

    /// Bytes de KV para `ctx` tokens (0 para GDN: não cresce com o contexto). `None` se transborda u64 (nunca dá a volta).
    pub fn bytes_kv(&self, ctx: u64, fmt: FormatoKv) -> Option<u64> {
        self.kv_elems_por_token()?.checked_mul(ctx)?.checked_mul(fmt.bytes())
    }

    /// Bytes de estado recorrente, F32, constantes (0 para atenção). `None` se transborda u64.
    pub fn bytes_gdn(&self) -> Option<u64> {
        match *self {
            EstadoCamada::Gdn { conv_elems, ssm_elems } => conv_elems.checked_add(ssm_elems)?.checked_mul(4),
            EstadoCamada::Atencao { .. } => Some(0),
        }
    }
}

/// Estado de todas as camadas do tronco, na ordem.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanoEstado {
    pub camadas: Vec<EstadoCamada>,
}

impl PlanoEstado {
    /// `qwen35moe`: tudo lido de `p` (camadas do tronco, sem a MTP; tipo da camada por `camada_recorrente`).
    pub fn de_params(p: &ParamsQwen35Moe) -> Result<Self, String> {
        if p.ssm_time_step_rank == 0 || p.ssm_inner_size % p.ssm_time_step_rank != 0 {
            return Err("ssm.time_step_rank zero ou que não divide ssm.inner_size".into());
        }
        let (d_inner, head_k) = (p.ssm_inner_size as u64, p.ssm_state_size as u64);
        let head_v = d_inner / p.ssm_time_step_rank as u64;
        let estouro = || "estado GDN transborda u64".to_string();
        let conv_canais = (p.ssm_group_count as u64)
            .checked_mul(2)
            .and_then(|x| x.checked_mul(head_k))
            .and_then(|x| x.checked_add(d_inner))
            .ok_or_else(estouro)?;
        let gdn = EstadoCamada::Gdn {
            conv_elems: conv_canais.checked_mul((p.ssm_conv_kernel as u64).saturating_sub(1)).ok_or_else(estouro)?,
            ssm_elems: (p.ssm_time_step_rank as u64).checked_mul(head_v).and_then(|x| x.checked_mul(head_k)).ok_or_else(estouro)?,
        };
        let dim_k = p.key_length as u64;
        let atn = EstadoCamada::Atencao { kv_heads: p.head_count_kv as u64, dim_k, dim_v: p.value_length.map_or(dim_k, u64::from) };
        let camadas = (0..p.camadas_sem_mtp())
            .map(|i| p.camada_recorrente(i).map(|r| if r { gdn.clone() } else { atn.clone() }).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { camadas })
    }

    /// Granite: toda camada é de atenção (K e V com `head_dim`), sem estado recorrente.
    pub fn de_granite(c: &GraniteConfig) -> Self {
        let a = EstadoCamada::Atencao { kv_heads: c.kv_heads as u64, dim_k: c.head_dim as u64, dim_v: c.head_dim as u64 };
        Self { camadas: vec![a; c.layers] }
    }

    pub fn n_atencao(&self) -> usize {
        self.camadas.iter().filter(|c| c.eh_atencao()).count()
    }

    pub fn n_gdn(&self) -> usize {
        self.camadas.len() - self.n_atencao()
    }

    /// KV total para `ctx` tokens, só nas camadas de atenção.
    pub fn bytes_kv(&self, ctx: u64, fmt: FormatoKv) -> Option<u64> {
        self.camadas.iter().try_fold(0u64, |a, c| a.checked_add(c.bytes_kv(ctx, fmt)?))
    }

    /// Estado GDN + conv total (F32, não depende do contexto).
    pub fn bytes_gdn(&self) -> Option<u64> {
        self.camadas.iter().try_fold(0u64, |a, c| a.checked_add(c.bytes_gdn()?))
    }

    /// Bytes de KV por token (soma das camadas de atenção): o custo marginal do contexto.
    pub fn kv_bytes_por_token(&self, fmt: FormatoKv) -> Option<u64> {
        self.bytes_kv(1, fmt)
    }
}

/// Bytes por componente do modelo, agrupados pelo nome do tensor (só o tronco entra; blocos `>= n_camadas` são a MTP).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InventarioBytes {
    /// Tensores de cada camada que não são os três de experts (atenção, GDN, normas, roteador, shared expert).
    pub denso: u64,
    /// Os três tensores de experts (`ffn_{gate,up,down}_exps`) de todas as camadas.
    pub experts: u64,
    pub output: u64,
    pub output_norm: u64,
    pub embedding: u64,
    pub outros: u64,
    /// Blocos fora do tronco (camada MTP), ignorados.
    pub mtp_ignorado: u64,
}

const EXPERTS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

fn soma(acc: &mut u64, bytes: u64) -> Result<(), String> {
    *acc = acc.checked_add(bytes).ok_or_else(|| "soma de bytes do inventário transborda u64".to_string())?;
    Ok(())
}

impl InventarioBytes {
    pub fn de_tensores<'a>(n_camadas: usize, tensores: impl IntoIterator<Item = (&'a str, u64)>) -> Result<Self, String> {
        let mut inv = Self::default();
        for (nome, bytes) in tensores {
            let Some(resto) = nome.strip_prefix("blk.") else {
                match nome {
                    "output.weight" => soma(&mut inv.output, bytes)?,
                    "output_norm.weight" => soma(&mut inv.output_norm, bytes)?,
                    "token_embd.weight" => soma(&mut inv.embedding, bytes)?,
                    _ => soma(&mut inv.outros, bytes)?,
                }
                continue;
            };
            let (idx, tensor) = resto.split_once('.').ok_or_else(|| format!("nome '{nome}' sem tensor"))?;
            let il: usize = idx.parse().map_err(|_| format!("camada '{idx}' em '{nome}' não é número"))?;
            if il >= n_camadas {
                soma(&mut inv.mtp_ignorado, bytes)?;
            } else if EXPERTS.contains(&tensor) {
                soma(&mut inv.experts, bytes)?;
            } else {
                soma(&mut inv.denso, bytes)?;
            }
        }
        Ok(inv)
    }

    /// Lê os tamanhos do índice do GGUF (nenhum dado de tensor é lido).
    pub fn de_gguf(c: &ConjuntoGguf, n_camadas: usize) -> Result<Self, String> {
        let mut v = Vec::new();
        for t in c.tensores() {
            v.push((t.nome.as_str(), t.bytes().map_err(|e| e.to_string())?));
        }
        Self::de_tensores(n_camadas, v)
    }
}

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;

/// Parâmetros declarados (não medidos) do orçamento.
#[derive(Clone, Debug)]
pub struct ParamsOrcamento {
    pub vram_total: u64,
    pub contexto_tokens: u64,
    pub formato_kv: FormatoKv,
    pub embedding_na_gpu: bool,
    /// Contexto CUDA, cuBLAS e fragmentação (declarado).
    pub folga: u64,
    /// Área de pouso do bypass na VRAM (G3b: `ConfigCache::pouso_bytes`).
    pub pouso: u64,
    /// Tokens por passo do prefill (define o workspace de ativações).
    pub tokens_por_passo: u64,
}

/// Larguras (em elementos F32 por posição) das ativações vivas num passo, somadas: um limite superior simples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LargurasWorkspace {
    /// Quantos vetores de `n_embd` (x, xn, residual, saída do bloco, saída do MoE, acumulador).
    pub vetores_embd: u64,
    /// Projeções da atenção (Q com gate, K, V, saída) ou da GDN (qkv, z, beta, alpha, saída), o que for maior.
    pub mixer: u64,
    /// Shared expert (gate, up) + roteador + `top_k` experts (gate, up, ativação).
    pub ffn: u64,
}

impl LargurasWorkspace {
    /// Os campos de u32 do arquivo em u64 não transbordam nestas contas; `None` só se algo absurdo ainda assim transbordar.
    pub fn de_params(p: &ParamsQwen35Moe) -> Option<Self> {
        let (nh, kv, dk) = (p.head_count as u64, p.head_count_kv as u64, p.key_length as u64);
        let atn = nh.checked_mul(dk)?.checked_mul(3)?.checked_add(kv.checked_mul(dk)?.checked_mul(2)?)?;
        let d_inner = p.ssm_inner_size as u64;
        let conv = d_inner.checked_add((p.ssm_group_count as u64).checked_mul(2)?.checked_mul(p.ssm_state_size as u64)?)?;
        let gdn = conv.checked_mul(2)?.checked_add(d_inner.checked_mul(2)?)?.checked_add((p.ssm_time_step_rank as u64).checked_mul(2)?)?;
        let ffn = (p.expert_shared_feed_forward_length as u64)
            .checked_mul(2)?
            .checked_add(p.expert_count as u64)?
            .checked_add((p.expert_used_count as u64).checked_mul(3)?.checked_mul(p.expert_feed_forward_length as u64)?)?;
        Some(Self { vetores_embd: 6, mixer: atn.max(gdn), ffn })
    }

    /// Bytes de ativação por posição do passo (F32). `None` se transborda u64.
    pub fn bytes_por_posicao(&self, n_embd: u64) -> Option<u64> {
        self.vetores_embd.checked_mul(n_embd)?.checked_add(self.mixer)?.checked_add(self.ffn)?.checked_mul(4)
    }
}

/// Workspace do passo: ativações de `tokens_por_passo` posições + logits de uma posição (só a última sai no prefill).
/// `None` se transborda u64.
pub fn bytes_workspace(l: &LargurasWorkspace, n_embd: u64, vocab: u64, tokens_por_passo: u64) -> Option<u64> {
    tokens_por_passo.checked_mul(l.bytes_por_posicao(n_embd)?)?.checked_add(vocab.checked_mul(4)?)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Orcamento {
    pub vram_total: u64,
    pub denso: u64,
    pub output_e_norm: u64,
    pub embedding: u64,
    pub kv: u64,
    pub estado_gdn: u64,
    pub workspace: u64,
    pub folga: u64,
    pub pouso: u64,
    pub residente_total: u64,
    /// O que sobra para os pools do cache de experts (0 se o residente nem cabe).
    pub sobra_cache: u64,
    /// O residente passa da VRAM.
    pub estoura: bool,
    /// Algum produto ou soma transbordou u64 (o orçamento não é confiável; `estoura` também é `true`).
    pub invalido: bool,
}

/// Soma tudo menos o cache de experts e diz quanto sobra para ele. Função pura, com toda conta verificada: se algum produto ou
/// soma transborda u64, o componente e o `residente_total` ficam em `u64::MAX`, `invalido` e `estoura` são `true` e `sobra_cache`
/// é 0 (nunca um valor que deu a volta). Um `workspace` que o chamador não conseguiu calcular (`None`) entra como `u64::MAX`.
pub fn orcamento(inv: &InventarioBytes, estado: &PlanoEstado, workspace: Option<u64>, p: &ParamsOrcamento) -> Orcamento {
    let mut invalido = false;
    let mut v = |x: Option<u64>| {
        x.unwrap_or_else(|| {
            invalido = true;
            u64::MAX
        })
    };
    let denso = v(inv.denso.checked_add(inv.outros));
    let output_e_norm = v(inv.output.checked_add(inv.output_norm));
    let embedding = if p.embedding_na_gpu { inv.embedding } else { 0 };
    let kv = v(estado.bytes_kv(p.contexto_tokens, p.formato_kv));
    let estado_gdn = v(estado.bytes_gdn());
    let workspace = v(workspace);
    let residente = v([denso, output_e_norm, embedding, kv, estado_gdn, workspace, p.folga, p.pouso].iter().try_fold(0u64, |a, &x| a.checked_add(x)));
    Orcamento {
        vram_total: p.vram_total,
        denso,
        output_e_norm,
        embedding,
        kv,
        estado_gdn,
        workspace,
        folga: p.folga,
        pouso: p.pouso,
        residente_total: residente,
        sobra_cache: p.vram_total.saturating_sub(residente),
        estoura: invalido || residente > p.vram_total,
        invalido,
    }
}

/// Maior contexto (em tokens) cujo orçamento deixa pelo menos `cache_minimo` bytes para o cache de experts; `None` se o
/// orçamento base (contexto 0) é inválido ou nem com contexto 0 sobra isso. Os pools do cache cedem espaço quando o KV cresce.
pub fn contexto_maximo(inv: &InventarioBytes, estado: &PlanoEstado, workspace: Option<u64>, p: &ParamsOrcamento, cache_minimo: u64) -> Option<u64> {
    let base = orcamento(inv, estado, workspace, &ParamsOrcamento { contexto_tokens: 0, ..p.clone() });
    if base.invalido {
        return None;
    }
    let livre = base.vram_total.checked_sub(base.residente_total)?.checked_sub(cache_minimo)?;
    let por_token = estado.kv_bytes_por_token(p.formato_kv)?;
    Some(if por_token == 0 { u64::MAX } else { livre / por_token })
}

/// Granite: bytes de pesos BF16 calculados do `config.json` (embedding amarrado; atenção, roteador, `inter` por expert, normas).
/// `None` se a conta transborda u64.
pub fn granite_bytes_pesos_bf16(c: &GraniteConfig) -> Option<u64> {
    let (h, d, inter) = (c.hidden as u64, c.head_dim as u64, c.inter as u64);
    let (heads, kvh, ex) = (c.heads as u64, c.kv_heads as u64, c.experts as u64);
    let atn = heads.checked_mul(d)?.checked_mul(h)?.checked_add(kvh.checked_mul(d)?.checked_mul(h)?.checked_mul(2)?)?.checked_add(h.checked_mul(heads)?.checked_mul(d)?)?;
    let moe = ex.checked_mul(inter.checked_mul(h)?.checked_mul(3)?)?.checked_add(ex.checked_mul(h)?)?;
    let camada = atn.checked_add(moe)?.checked_add(h.checked_mul(2)?)?;
    (c.vocab as u64).checked_mul(h)?.checked_add((c.layers as u64).checked_mul(camada)?)?.checked_add(h)?.checked_mul(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params_groot() -> ParamsQwen35Moe {
        ParamsQwen35Moe {
            block_count: 41,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv: 2,
            key_length: 256,
            value_length: Some(256),
            expert_count: 128,
            expert_used_count: 8,
            expert_feed_forward_length: 512,
            expert_shared_feed_forward_length: 512,
            ssm_conv_kernel: 4,
            ssm_state_size: 128,
            ssm_group_count: 16,
            ssm_time_step_rank: 32,
            ssm_inner_size: 4096,
            full_attention_interval: Some(4),
            rope_dimension_count: 64,
            rope_dimension_sections: vec![11, 11, 10, 0],
            rope_freq_base: 1e7,
            rms_eps: 1e-6,
            nextn_predict_layers: 1,
            recurrent_layers: None,
        }
    }

    #[test]
    fn estado_por_tipo_de_camada() {
        let e = PlanoEstado::de_params(&params_groot()).unwrap();
        assert_eq!((e.camadas.len(), e.n_atencao(), e.n_gdn()), (40, 10, 30));
        // atenção só em (i+1)%4==0
        assert!(e.camadas.iter().enumerate().all(|(i, c)| c.eh_atencao() == ((i + 1) % 4 == 0)));
        // K 2x256 + V 2x256 por token e camada de atenção
        assert_eq!(e.camadas[3].kv_elems_por_token(), Some(1024));
        assert_eq!(e.camadas[0].kv_elems_por_token(), Some(0));
        // GDN: conv 3 x 8192, ssm 32 x 128 x 128, F32
        assert_eq!(e.camadas[0].bytes_gdn(), Some((3 * 8192 + 32 * 128 * 128) as u64 * 4));
        assert_eq!(e.camadas[3].bytes_gdn(), Some(0));
        assert_eq!(e.bytes_gdn(), Some(30 * (3 * 8192 + 32 * 128 * 128) as u64 * 4));
        assert_eq!(e.bytes_gdn(), Some(65_863_680)); // confere com qual-runs/G3A-SIMULADOR-20261114/vram.tsv
        assert_eq!(e.bytes_kv(4096, FormatoKv::F16), Some(83_886_080)); // idem
        assert_eq!(e.bytes_kv(4096, FormatoKv::F32), Some(2 * 83_886_080));
        // GDN não cresce com o contexto, KV é linear nele
        assert_eq!(e.bytes_kv(0, FormatoKv::F32), Some(0));
        assert_eq!(e.bytes_kv(8192, FormatoKv::F32), Some(2 * e.bytes_kv(4096, FormatoKv::F32).unwrap()));
        assert_eq!(e.kv_bytes_por_token(FormatoKv::F32), Some(10 * 1024 * 4));
    }

    #[test]
    fn recorrente_pelo_array_do_arquivo() {
        let mut p = params_groot();
        p.block_count = 5;
        p.nextn_predict_layers = 1;
        p.recurrent_layers = Some(vec![true, true, false, false, false]);
        let e = PlanoEstado::de_params(&p).unwrap();
        assert_eq!((e.camadas.len(), e.n_atencao(), e.n_gdn()), (4, 2, 2));
        p.ssm_time_step_rank = 0;
        assert!(PlanoEstado::de_params(&p).is_err());
    }

    #[test]
    fn value_length_ausente_usa_key_length() {
        let mut p = params_groot();
        p.value_length = None;
        assert_eq!(PlanoEstado::de_params(&p).unwrap().camadas[3].kv_elems_por_token(), Some(1024));
    }

    #[test]
    fn inventario_agrupa_por_nome() {
        let t = [
            ("token_embd.weight", 100u64),
            ("output.weight", 90),
            ("output_norm.weight", 1),
            ("rope_freqs.weight", 2),
            ("blk.0.attn_q.weight", 10),
            ("blk.0.ffn_gate_exps.weight", 1000),
            ("blk.0.ffn_up_exps.weight", 1000),
            ("blk.0.ffn_down_exps.weight", 1000),
            ("blk.1.ffn_gate_inp.weight", 5),
            ("blk.2.attn_q.weight", 7),
            ("blk.2.ffn_gate_exps.weight", 50),
        ];
        let i = InventarioBytes::de_tensores(2, t).unwrap();
        assert_eq!(i, InventarioBytes { denso: 15, experts: 3000, output: 90, output_norm: 1, embedding: 100, outros: 2, mtp_ignorado: 57 });
        assert!(InventarioBytes::de_tensores(2, [("blk.x.attn_q.weight", 1u64)]).is_err());
        assert!(InventarioBytes::de_tensores(2, [("blk.3", 1u64)]).is_err());
    }

    fn inv_sintetico() -> InventarioBytes {
        InventarioBytes { denso: 1000, experts: 5000, output: 100, output_norm: 10, embedding: 200, outros: 5, mtp_ignorado: 0 }
    }

    #[test]
    fn orcamento_soma_e_sobra() {
        let e = PlanoEstado { camadas: vec![EstadoCamada::Atencao { kv_heads: 1, dim_k: 2, dim_v: 2 }, EstadoCamada::Gdn { conv_elems: 3, ssm_elems: 5 }] };
        let p = ParamsOrcamento { vram_total: 10_000, contexto_tokens: 10, formato_kv: FormatoKv::F32, embedding_na_gpu: true, folga: 300, pouso: 50, tokens_por_passo: 1 };
        let o = orcamento(&inv_sintetico(), &e, Some(40), &p);
        assert_eq!((o.denso, o.output_e_norm, o.embedding, o.kv, o.estado_gdn), (1005, 110, 200, 4 * 10 * 4, 32));
        assert_eq!(o.residente_total, 1005 + 110 + 200 + 160 + 32 + 40 + 300 + 50);
        assert_eq!(o.sobra_cache, 10_000 - o.residente_total);
        assert!(!o.estoura);
        let sem = orcamento(&inv_sintetico(), &e, Some(40), &ParamsOrcamento { embedding_na_gpu: false, ..p.clone() });
        assert_eq!(sem.sobra_cache, o.sobra_cache + 200);
        let f16 = orcamento(&inv_sintetico(), &e, Some(40), &ParamsOrcamento { formato_kv: FormatoKv::F16, ..p.clone() });
        assert_eq!(f16.kv, 80);
        let pequeno = orcamento(&inv_sintetico(), &e, Some(40), &ParamsOrcamento { vram_total: 100, ..p });
        assert!(pequeno.estoura && pequeno.sobra_cache == 0);
    }

    #[test]
    fn contexto_maximo_respeita_o_cache_minimo() {
        let e = PlanoEstado { camadas: vec![EstadoCamada::Atencao { kv_heads: 1, dim_k: 2, dim_v: 2 }] };
        let p = ParamsOrcamento { vram_total: 10_000, contexto_tokens: 0, formato_kv: FormatoKv::F32, embedding_na_gpu: true, folga: 300, pouso: 50, tokens_por_passo: 1 };
        let base = 1005 + 110 + 200 + 40 + 300 + 50; // KV 0, GDN 0
        let c = contexto_maximo(&inv_sintetico(), &e, Some(40), &p, 5000).unwrap();
        assert_eq!(c, (10_000 - base - 5000) / 16);
        // no contexto máximo o cache mínimo ainda cabe; um token a mais, não
        let cabe = |ctx| orcamento(&inv_sintetico(), &e, Some(40), &ParamsOrcamento { contexto_tokens: ctx, ..p.clone() }).sobra_cache >= 5000;
        assert!(cabe(c) && !cabe(c + 1));
        assert_eq!(contexto_maximo(&inv_sintetico(), &e, Some(40), &p, 10_000), None);
    }

    #[test]
    fn workspace_cresce_com_o_passo() {
        let l = LargurasWorkspace::de_params(&params_groot()).unwrap();
        let (w1, w512) = (bytes_workspace(&l, 2048, 248_320, 1).unwrap(), bytes_workspace(&l, 2048, 248_320, 512).unwrap());
        assert!(w512 > w1);
        assert_eq!(w512 - w1, 511 * l.bytes_por_posicao(2048).unwrap());
    }

    fn granite_cfg(hidden: usize, layers: usize, heads: usize, kv: usize, inter: usize, vocab: usize, experts: usize) -> GraniteConfig {
        GraniteConfig { hidden, inter, layers, heads, kv_heads: kv, head_dim: hidden / heads, vocab, experts, k: 8, rope_theta: 1e4, eps: 1e-6, embedding_multiplier: 1.0, residual_multiplier: 1.0, attention_multiplier: 1.0, logits_scaling: 1.0 }
    }

    #[test]
    fn granite_toda_camada_e_atencao() {
        let c = granite_cfg(1536, 32, 24, 8, 512, 49155, 40);
        let e = PlanoEstado::de_granite(&c);
        assert_eq!((e.camadas.len(), e.n_atencao(), e.n_gdn(), e.bytes_gdn()), (32, 32, 0, Some(0)));
        assert_eq!(e.kv_bytes_por_token(FormatoKv::F16), Some(32 * 2 * 8 * 64 * 2));
    }

    // ---- overflow verificado (valem em release e em debug: nada aqui depende de overflow-checks) ----

    #[test]
    fn groot_com_contexto_2_elevado_a_52_estoura_sem_dar_a_volta() {
        let e = PlanoEstado::de_params(&params_groot()).unwrap();
        // 1024 * 2^52 * 4 = 2^64: cada camada de atenção transborda u64
        assert_eq!(e.camadas[3].bytes_kv(1 << 52, FormatoKv::F32), None);
        assert_eq!(e.bytes_kv(1 << 52, FormatoKv::F32), None);
        let p = ParamsOrcamento { vram_total: 12 * GIB, contexto_tokens: 1 << 52, formato_kv: FormatoKv::F32, embedding_na_gpu: true, folga: GIB, pouso: 256 * MIB, tokens_por_passo: 512 };
        let o = orcamento(&inv_sintetico(), &e, Some(100 * MIB), &p);
        assert!(o.invalido && o.estoura && o.sobra_cache == 0 && o.residente_total == u64::MAX && o.kv == u64::MAX);
        // F16 e contexto menor, mas ainda enorme: o produto cabe em u64 e o orçamento estoura de forma honesta
        let o = orcamento(&inv_sintetico(), &e, Some(0), &ParamsOrcamento { contexto_tokens: 1 << 40, ..p.clone() });
        assert!(!o.invalido && o.estoura && o.sobra_cache == 0);
    }

    #[test]
    fn somas_perto_de_u64_max_estouram() {
        let e = PlanoEstado { camadas: vec![] };
        let p = ParamsOrcamento { vram_total: u64::MAX, contexto_tokens: 0, formato_kv: FormatoKv::F32, embedding_na_gpu: true, folga: 10, pouso: 10, tokens_por_passo: 1 };
        let inv = InventarioBytes { denso: u64::MAX - 15, ..Default::default() };
        let o = orcamento(&inv, &e, Some(0), &p); // u64::MAX - 15 + 20 transborda
        assert!(o.invalido && o.estoura && o.sobra_cache == 0);
        let o = orcamento(&InventarioBytes::default(), &e, Some(0), &p);
        assert!(!o.invalido && !o.estoura && o.sobra_cache == u64::MAX - 20);
        let inv = InventarioBytes { denso: u64::MAX, outros: 1, ..Default::default() };
        assert!(orcamento(&inv, &e, Some(0), &p).invalido);
        let inv = InventarioBytes { output: u64::MAX, output_norm: 1, ..Default::default() };
        assert!(orcamento(&inv, &e, Some(0), &p).invalido);
        assert!(orcamento(&InventarioBytes::default(), &e, None, &p).invalido); // workspace não calculado
        // estado GDN que transborda
        let g = PlanoEstado { camadas: vec![EstadoCamada::Gdn { conv_elems: u64::MAX / 4, ssm_elems: 1 }] };
        assert_eq!(g.bytes_gdn(), None);
        let g2 = PlanoEstado { camadas: vec![EstadoCamada::Gdn { conv_elems: u64::MAX / 8, ssm_elems: 0 }; 3] };
        assert_eq!(g2.bytes_gdn(), None); // a soma entre camadas transborda
        assert!(orcamento(&InventarioBytes::default(), &g2, Some(0), &p).invalido);
    }

    #[test]
    fn workspace_e_inventario_e_granite_verificam_overflow() {
        let l = LargurasWorkspace { vetores_embd: 6, mixer: 1, ffn: 1 };
        assert_eq!(bytes_workspace(&l, 2048, 100, u64::MAX / 2), None); // tokens x bytes por posição
        assert_eq!(bytes_workspace(&l, u64::MAX / 4, 100, 1), None); // vetores x n_embd
        assert_eq!(bytes_workspace(&l, 2048, u64::MAX / 2, 1), None); // logits
        let l2 = LargurasWorkspace { vetores_embd: 1, mixer: u64::MAX / 4, ffn: u64::MAX / 4 };
        assert_eq!(l2.bytes_por_posicao(u64::MAX / 4), None); // soma antes do x4
        assert!(InventarioBytes::de_tensores(2, [("blk.0.attn_q.weight", u64::MAX), ("blk.1.attn_q.weight", 1)]).is_err());
        assert!(InventarioBytes::de_tensores(2, [("output.weight", u64::MAX), ("output.weight", 1)]).is_err());
        assert!(InventarioBytes::de_tensores(2, [("blk.5.x.weight", u64::MAX), ("blk.6.x.weight", 1)]).is_err());
        let mut p = params_groot();
        assert!(LargurasWorkspace::de_params(&p).is_some());
        p.expert_used_count = u32::MAX;
        p.expert_feed_forward_length = u32::MAX;
        assert!(LargurasWorkspace::de_params(&p).is_none()); // u32 x u32 x 3 passa de u64::MAX
        let c = granite_cfg(1536, 32, 24, 8, 512, 49155, 40);
        assert!(granite_bytes_pesos_bf16(&c).is_some());
        let mut g = c.clone();
        g.hidden = usize::MAX / 2;
        assert_eq!(granite_bytes_pesos_bf16(&g), None);
    }

    #[test]
    fn contexto_maximo_propaga_base_invalida() {
        let e = PlanoEstado { camadas: vec![EstadoCamada::Atencao { kv_heads: 1, dim_k: 2, dim_v: 2 }] };
        let p = ParamsOrcamento { vram_total: u64::MAX, contexto_tokens: 0, formato_kv: FormatoKv::F32, embedding_na_gpu: true, folga: 0, pouso: 0, tokens_por_passo: 1 };
        let inv = InventarioBytes { denso: u64::MAX, outros: 1, ..Default::default() };
        assert_eq!(contexto_maximo(&inv, &e, Some(0), &p, 0), None);
        assert_eq!(contexto_maximo(&InventarioBytes::default(), &e, None, &p, 0), None);
        // por token transborda
        let e2 = PlanoEstado { camadas: vec![EstadoCamada::Atencao { kv_heads: u64::MAX, dim_k: 1, dim_v: 0 }] };
        assert_eq!(contexto_maximo(&InventarioBytes::default(), &e2, Some(0), &p, 0), None);
    }

    #[test]
    fn de_params_recusa_estado_gdn_que_transborda() {
        let mut p = params_groot();
        p.block_count = 2;
        p.nextn_predict_layers = 1;
        p.recurrent_layers = Some(vec![true, false]);
        p.ssm_inner_size = 1;
        p.ssm_time_step_rank = 1;
        p.ssm_group_count = 1 << 30;
        p.ssm_state_size = 1 << 30;
        p.ssm_conv_kernel = 9;
        assert!(PlanoEstado::de_params(&p).is_err()); // (1 + 2^61) * 8 passa de 2^64
        p.ssm_group_count = u32::MAX;
        p.ssm_state_size = u32::MAX;
        p.ssm_conv_kernel = 4;
        assert!(PlanoEstado::de_params(&p).is_err()); // 2 * u32::MAX^2 + 1, vezes 3
        p.ssm_conv_kernel = 1;
        assert!(PlanoEstado::de_params(&p).is_err()); // o próprio conv_canais (2 * u32::MAX^2 + 1) já passa de u64::MAX
    }
}
