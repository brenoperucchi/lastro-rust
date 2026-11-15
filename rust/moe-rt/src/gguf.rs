//! Leitor GGUF v3 (little-endian): metadados, índice de tensores, arquivos em partes e leitura por `read_at`.
//!
//! Plano `docs/PLANO-fase-modelo-maior-que-a-placa-20261114.md`, entrega G0. Só biblioteca padrão, sem mmap (o mmap fica
//! para o G3b). Cada tensor é lido do disco quando pedido; o índice e os metadados pequenos ficam em memória.
//!
//! Formato: `"GGUF"`, versão u32 (só 3), `n_tensores` u64, `n_kv` u64, os pares chave/valor, a tabela de tensores
//! (`nome`, `n_dims` u32, `dims` u64 em ordem ggml, tipo u32, offset u64 relativo à região de dados) e a região de
//! dados, que começa no fim do cabeçalho alinhado a `general.alignment` (padrão 32).
//!
//! Ordem das dims: a do ggml, `ne[0]` é a dimensão que varia mais rápido. Em relação ao numpy/safetensors as dims vêm
//! invertidas (o GGUF `[1024, 49155]` é o `[49155, 1024]` do safetensors); os bytes em disco são os mesmos.
//!
//! Defesas: nenhum contador do arquivo vira capacidade de `Vec` sem ser conferido contra o tamanho do arquivo, strings
//! têm limite, arrays grandes (tokens, merges) não são materializados (só contagem e tipo do elemento).
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Maior string aceita (chave, nome de tensor ou valor). O `chat_template` real tem dezenas de KiB.
const MAX_STRING: u64 = 16 << 20;
/// Arrays com até este número de itens guardam os valores; os maiores guardam só a contagem e o tipo do elemento.
pub const ARRAY_PEQUENO_MAX: u64 = 64;
/// Profundidade máxima de arrays aninhados.
const MAX_PROFUNDIDADE: u32 = 4;
/// Tamanho do buffer de leitura sequencial do cabeçalho.
const BUF_CABECALHO: usize = 1 << 20;
const ALINHAMENTO_PADRAO: u64 = 32;
/// Bytes mínimos de uma entrada de KV (chave de 8 bytes de tamanho, tipo u32 e ao menos 1 byte de valor).
const KV_MIN_BYTES: u64 = 8 + 4 + 1;
/// Bytes mínimos de uma entrada da tabela de tensores (nome 8, n_dims 4, 1 dim 8, tipo 4, offset 8).
const TENSOR_MIN_BYTES: u64 = 8 + 4 + 8 + 4 + 8;

#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    Formato(String),
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "E/S: {e}"),
            GgufError::Formato(m) => write!(f, "gguf: {m}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        GgufError::Io(e)
    }
}

fn bad(m: impl Into<String>) -> GgufError {
    GgufError::Formato(m.into())
}

type Res<T> = Result<T, GgufError>;

// ---------------------------------------------------------------------------------------------------------------------
// Tabela de tipos

/// Uma linha da tabela de tipos: `bloco = Some((elementos por bloco, bytes por bloco))`, `None` se o tipo é conhecido mas
/// o tamanho não foi confirmado no fonte do ggml (pedir bytes dele dá erro claro).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InfoTipo {
    pub id: u32,
    pub nome: &'static str,
    pub bloco: Option<(u64, u64)>,
}

/// Tabela extensível: para suportar um tipo novo basta acrescentar uma linha. Tamanhos conferidos em
/// `ggml/src/ggml-common.h` (structs `block_*` e `static_assert`) e `ggml/include/ggml.h` (ids) do llama.cpp local.
/// `QK_K` = 256; `ggml_half` = 2 bytes.
pub const TABELA_TIPOS: &[InfoTipo] = &[
    InfoTipo { id: 0, nome: "F32", bloco: Some((1, 4)) },
    InfoTipo { id: 1, nome: "F16", bloco: Some((1, 2)) },
    InfoTipo { id: 2, nome: "Q4_0", bloco: Some((32, 18)) },
    InfoTipo { id: 3, nome: "Q4_1", bloco: Some((32, 20)) },
    InfoTipo { id: 6, nome: "Q5_0", bloco: Some((32, 22)) },
    InfoTipo { id: 7, nome: "Q5_1", bloco: Some((32, 24)) },
    InfoTipo { id: 8, nome: "Q8_0", bloco: Some((32, 34)) },
    InfoTipo { id: 10, nome: "Q2_K", bloco: Some((256, 84)) },
    InfoTipo { id: 11, nome: "Q3_K", bloco: Some((256, 110)) },
    InfoTipo { id: 12, nome: "Q4_K", bloco: Some((256, 144)) },
    InfoTipo { id: 13, nome: "Q5_K", bloco: Some((256, 176)) },
    InfoTipo { id: 14, nome: "Q6_K", bloco: Some((256, 210)) },
    InfoTipo { id: 16, nome: "IQ2_XXS", bloco: Some((256, 66)) },
    InfoTipo { id: 17, nome: "IQ2_XS", bloco: Some((256, 74)) },
    InfoTipo { id: 18, nome: "IQ3_XXS", bloco: Some((256, 98)) },
    InfoTipo { id: 19, nome: "IQ1_S", bloco: Some((256, 50)) },
    InfoTipo { id: 20, nome: "IQ4_NL", bloco: Some((32, 18)) },
    InfoTipo { id: 21, nome: "IQ3_S", bloco: Some((256, 110)) },
    InfoTipo { id: 22, nome: "IQ2_S", bloco: Some((256, 82)) },
    InfoTipo { id: 23, nome: "IQ4_XS", bloco: Some((256, 136)) },
    InfoTipo { id: 30, nome: "BF16", bloco: Some((1, 2)) },
    // QK2_0 = 64, block_q2_0 = half d + 64/4 bytes = 18 (ggml-common.h, ggml.c type_traits).
    InfoTipo { id: 42, nome: "Q2_0", bloco: Some((64, 18)) },
];

/// Tipo ggml de um tensor. Ids fora da tabela são aceitos no índice (inventário) e recusados na leitura.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tipo(pub u32);

impl Tipo {
    pub fn info(self) -> Option<&'static InfoTipo> {
        TABELA_TIPOS.iter().find(|i| i.id == self.0)
    }

    pub fn nome(self) -> String {
        self.info().map_or_else(|| format!("tipo{}", self.0), |i| i.nome.to_string())
    }

    /// Bytes de `elementos` elementos com `ne0` na primeira dimensão. Erro se o tipo não tem suporte, não tem tamanho
    /// confirmado ou `ne0` não é múltiplo do bloco.
    pub fn bytes(self, ne0: u64, elementos: u64) -> Res<u64> {
        let info = self.info().ok_or_else(|| bad(format!("tipo {} sem suporte", self.0)))?;
        let (elem, bytes) = info
            .bloco
            .ok_or_else(|| bad(format!("tipo {} ({}) conhecido, mas sem tamanho de bloco confirmado", self.0, info.nome)))?;
        if ne0 % elem != 0 {
            return Err(bad(format!("ne[0]={ne0} não é múltiplo do bloco de {elem} elementos de {}", info.nome)));
        }
        (elementos / elem).checked_mul(bytes).ok_or_else(|| bad("tamanho do tensor estoura u64"))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Valores de metadados

#[derive(Debug, Clone, PartialEq)]
pub enum Valor {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// `tipo_elem` é o id GGUF do tipo do elemento; `itens` só existe para arrays de até [`ARRAY_PEQUENO_MAX`].
    Array { tipo_elem: u32, n: u64, itens: Option<Vec<Valor>> },
}

impl Valor {
    /// Inteiro (qualquer largura, com ou sem sinal) como i128.
    pub fn como_int(&self) -> Option<i128> {
        Some(match *self {
            Valor::U8(v) => v as i128,
            Valor::I8(v) => v as i128,
            Valor::U16(v) => v as i128,
            Valor::I16(v) => v as i128,
            Valor::U32(v) => v as i128,
            Valor::I32(v) => v as i128,
            Valor::U64(v) => v as i128,
            Valor::I64(v) => v as i128,
            _ => return None,
        })
    }

    pub fn como_f64(&self) -> Option<f64> {
        match *self {
            Valor::F32(v) => Some(v as f64),
            Valor::F64(v) => Some(v),
            _ => self.como_int().map(|i| i as f64),
        }
    }

    pub fn como_str(&self) -> Option<&str> {
        match self {
            Valor::Str(s) => Some(s),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Leitura sequencial limitada do cabeçalho

struct Fonte<'a> {
    f: &'a File,
    tam: u64,
    pos: u64,
    buf: Vec<u8>,
    buf_ini: u64,
}

impl<'a> Fonte<'a> {
    fn new(f: &'a File, tam: u64) -> Self {
        Self { f, tam, pos: 0, buf: Vec::new(), buf_ini: 0 }
    }

    fn restante(&self) -> u64 {
        self.tam - self.pos
    }

    fn ler(&mut self, out: &mut [u8]) -> Res<()> {
        let n = out.len() as u64;
        if n > self.restante() {
            return Err(bad(format!("arquivo truncado: pediu {n} bytes na posição {} (tamanho {})", self.pos, self.tam)));
        }
        let fim_buf = self.buf_ini + self.buf.len() as u64;
        if self.pos >= self.buf_ini && self.pos + n <= fim_buf {
            let i = (self.pos - self.buf_ini) as usize;
            out.copy_from_slice(&self.buf[i..i + out.len()]);
        } else if out.len() >= BUF_CABECALHO {
            self.f.read_exact_at(out, self.pos)?;
        } else {
            let quanto = (BUF_CABECALHO as u64).min(self.restante()) as usize;
            self.buf.resize(quanto, 0);
            self.f.read_exact_at(&mut self.buf, self.pos)?;
            self.buf_ini = self.pos;
            out.copy_from_slice(&self.buf[..out.len()]);
        }
        self.pos += n;
        Ok(())
    }

    fn pular(&mut self, n: u64) -> Res<()> {
        if n > self.restante() {
            return Err(bad(format!("arquivo truncado: pulo de {n} bytes na posição {} (tamanho {})", self.pos, self.tam)));
        }
        self.pos += n;
        Ok(())
    }

    fn u8(&mut self) -> Res<u8> {
        let mut b = [0u8; 1];
        self.ler(&mut b)?;
        Ok(b[0])
    }
    fn u16(&mut self) -> Res<u16> {
        let mut b = [0u8; 2];
        self.ler(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    fn u32(&mut self) -> Res<u32> {
        let mut b = [0u8; 4];
        self.ler(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Res<u64> {
        let mut b = [0u8; 8];
        self.ler(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Tamanho de string conferido contra o limite e contra o que resta no arquivo, antes de qualquer alocação.
    fn tam_string(&mut self) -> Res<u64> {
        let n = self.u64()?;
        if n > self.restante() {
            return Err(bad(format!("string de {n} bytes passa do fim do arquivo (restam {})", self.restante())));
        }
        Ok(n)
    }

    fn string(&mut self) -> Res<String> {
        let n = self.tam_string()?;
        if n > MAX_STRING {
            return Err(bad(format!("string de {n} bytes acima do limite de {MAX_STRING}")));
        }
        let mut v = vec![0u8; n as usize];
        self.ler(&mut v)?;
        String::from_utf8(v).map_err(|_| bad("string não é UTF-8"))
    }

    fn pular_string(&mut self) -> Res<()> {
        let n = self.tam_string()?;
        self.pular(n)
    }
}

/// Bytes de um valor de tipo fixo, `None` para string e array.
fn tam_fixo(tipo: u32) -> Option<u64> {
    match tipo {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn valor(s: &mut Fonte, tipo: u32, prof: u32) -> Res<Valor> {
    Ok(match tipo {
        0 => Valor::U8(s.u8()?),
        1 => Valor::I8(s.u8()? as i8),
        2 => Valor::U16(s.u16()?),
        3 => Valor::I16(s.u16()? as i16),
        4 => Valor::U32(s.u32()?),
        5 => Valor::I32(s.u32()? as i32),
        6 => Valor::F32(f32::from_bits(s.u32()?)),
        7 => match s.u8()? {
            0 => Valor::Bool(false),
            1 => Valor::Bool(true),
            b => return Err(bad(format!("bool com byte {b}"))),
        },
        8 => Valor::Str(s.string()?),
        9 => {
            if prof >= MAX_PROFUNDIDADE {
                return Err(bad("arrays aninhados fundo demais"));
            }
            let tipo_elem = s.u32()?;
            let n = s.u64()?;
            let min = match tam_fixo(tipo_elem) {
                Some(t) => t,
                None if tipo_elem == 8 => 8,
                None if tipo_elem == 9 => 12,
                None => return Err(bad(format!("array com tipo de elemento {tipo_elem} inválido"))),
            };
            if n.checked_mul(min).is_none_or(|b| b > s.restante()) {
                return Err(bad(format!("array de {n} itens não cabe no que resta do arquivo ({})", s.restante())));
            }
            if n <= ARRAY_PEQUENO_MAX {
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(valor(s, tipo_elem, prof + 1)?);
                }
                Valor::Array { tipo_elem, n, itens: Some(v) }
            } else {
                for _ in 0..n {
                    pular_valor(s, tipo_elem, prof + 1)?;
                }
                Valor::Array { tipo_elem, n, itens: None }
            }
        }
        10 => Valor::U64(s.u64()?),
        11 => Valor::I64(s.u64()? as i64),
        12 => Valor::F64(f64::from_bits(s.u64()?)),
        _ => return Err(bad(format!("tipo de valor de metadado {tipo} inválido"))),
    })
}

/// Anda por cima de um valor sem materializá-lo.
fn pular_valor(s: &mut Fonte, tipo: u32, prof: u32) -> Res<()> {
    if let Some(t) = tam_fixo(tipo) {
        return s.pular(t);
    }
    match tipo {
        8 => s.pular_string(),
        9 => {
            if prof >= MAX_PROFUNDIDADE {
                return Err(bad("arrays aninhados fundo demais"));
            }
            let tipo_elem = s.u32()?;
            let n = s.u64()?;
            let min = match tam_fixo(tipo_elem) {
                Some(t) => t,
                None if tipo_elem == 8 => 8,
                None if tipo_elem == 9 => 12,
                None => return Err(bad(format!("array com tipo de elemento {tipo_elem} inválido"))),
            };
            if n.checked_mul(min).is_none_or(|b| b > s.restante()) {
                return Err(bad(format!("array de {n} itens não cabe no que resta do arquivo ({})", s.restante())));
            }
            for _ in 0..n {
                pular_valor(s, tipo_elem, prof + 1)?;
            }
            Ok(())
        }
        _ => Err(bad(format!("tipo de valor de metadado {tipo} inválido"))),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Índice

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub nome: String,
    /// Dims em ordem ggml (`ne[0]` varia mais rápido), de 1 a 4.
    pub dims: Vec<u64>,
    pub tipo: Tipo,
    /// Offset em bytes relativo ao início da região de dados da parte de origem.
    pub offset: u64,
    pub elementos: u64,
    /// Índice da parte (0 num arquivo único).
    pub parte: usize,
    bytes: Option<u64>,
}

impl TensorInfo {
    /// Bytes do tensor pela tabela de tipos. Erro explícito se o tipo não tem suporte.
    pub fn bytes(&self) -> Res<u64> {
        match self.bytes {
            Some(b) => Ok(b),
            None => self.tipo.bytes(self.dims[0], self.elementos),
        }
    }
}

/// Um arquivo GGUF aberto: metadados, índice e o descritor para leitura.
pub struct Gguf {
    pub caminho: PathBuf,
    file: File,
    pub tamanho: u64,
    pub versao: u32,
    kv: Vec<(String, Valor)>,
    kv_idx: HashMap<String, usize>,
    pub tensores: Vec<TensorInfo>,
    tensor_idx: HashMap<String, usize>,
    pub alinhamento: u64,
    /// Offset absoluto, no arquivo, do início da região de dados.
    pub inicio_dados: u64,
}

impl Gguf {
    pub fn abrir(caminho: &Path) -> Res<Self> {
        Self::abrir_parte(caminho, 0)
    }

    fn abrir_parte(caminho: &Path, parte: usize) -> Res<Self> {
        let file = File::open(caminho)?;
        let tamanho = file.metadata()?.len();
        let mut s = Fonte::new(&file, tamanho);
        let mut magic = [0u8; 4];
        s.ler(&mut magic).map_err(|_| bad("arquivo menor que o cabeçalho"))?;
        if &magic != b"GGUF" {
            return Err(bad("magic diferente de GGUF"));
        }
        let versao = s.u32()?;
        if versao != 3 {
            return Err(bad(format!("versão {versao} sem suporte (só a 3)")));
        }
        let n_tensores = s.u64()?;
        let n_kv = s.u64()?;
        if n_kv.checked_mul(KV_MIN_BYTES).is_none_or(|b| b > s.restante()) {
            return Err(bad(format!("n_kv={n_kv} não cabe no arquivo")));
        }
        let mut kv = Vec::with_capacity(n_kv.min(4096) as usize);
        let mut kv_idx = HashMap::new();
        for i in 0..n_kv {
            let chave = s.string()?;
            let tipo = s.u32()?;
            let v = valor(&mut s, tipo, 0).map_err(|e| match e {
                GgufError::Formato(m) => bad(format!("kv #{i} '{chave}': {m}")),
                o => o,
            })?;
            if kv_idx.insert(chave.clone(), kv.len()).is_some() {
                return Err(bad(format!("chave de metadado duplicada: {chave}")));
            }
            kv.push((chave, v));
        }
        let alinhamento = match kv_idx.get("general.alignment").map(|&i| &kv[i].1) {
            None => ALINHAMENTO_PADRAO,
            Some(Valor::U32(a)) => *a as u64,
            Some(o) => return Err(bad(format!("general.alignment com tipo inesperado: {o:?}"))),
        };
        if alinhamento == 0 || !alinhamento.is_power_of_two() {
            return Err(bad(format!("general.alignment={alinhamento} (precisa ser potência de 2 e não zero)")));
        }
        if n_tensores.checked_mul(TENSOR_MIN_BYTES).is_none_or(|b| b > s.restante()) {
            return Err(bad(format!("n_tensores={n_tensores} não cabe no arquivo")));
        }
        let mut brutos = Vec::with_capacity(n_tensores.min(65536) as usize);
        for _ in 0..n_tensores {
            let nome = s.string()?;
            let n_dims = s.u32()?;
            if n_dims == 0 || n_dims > 4 {
                return Err(bad(format!("tensor '{nome}': n_dims={n_dims} (aceito de 1 a 4)")));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(s.u64()?);
            }
            let tipo = Tipo(s.u32()?);
            let offset = s.u64()?;
            brutos.push((nome, dims, tipo, offset));
        }
        let fim_cab = s.pos;
        let inicio_dados = fim_cab
            .checked_add(alinhamento - 1)
            .map(|v| v & !(alinhamento - 1))
            .ok_or_else(|| bad("início dos dados estoura u64"))?;
        if inicio_dados > tamanho {
            return Err(bad(format!("região de dados começa em {inicio_dados}, depois do fim do arquivo ({tamanho})")));
        }
        let dados_tam = tamanho - inicio_dados;

        let mut tensores = Vec::with_capacity(brutos.len());
        let mut tensor_idx = HashMap::new();
        for (nome, dims, tipo, offset) in brutos {
            if dims.contains(&0) {
                return Err(bad(format!("tensor '{nome}': dimensão zero")));
            }
            let elementos = dims
                .iter()
                .try_fold(1u64, |a, &d| a.checked_mul(d))
                .ok_or_else(|| bad(format!("tensor '{nome}': número de elementos estoura u64")))?;
            if offset % alinhamento != 0 {
                return Err(bad(format!("tensor '{nome}': offset {offset} não é múltiplo do alinhamento {alinhamento}")));
            }
            let bytes = match tipo.info().and_then(|i| i.bloco) {
                Some(_) => Some(tipo.bytes(dims[0], elementos).map_err(|e| bad(format!("tensor '{nome}': {e}")))?),
                None => None,
            };
            let fim = offset.checked_add(bytes.unwrap_or(0)).ok_or_else(|| bad(format!("tensor '{nome}': offset+bytes estoura")))?;
            if fim > dados_tam {
                return Err(bad(format!(
                    "tensor '{nome}': offset {offset} + {} bytes passa do fim dos dados ({dados_tam})",
                    bytes.unwrap_or(0)
                )));
            }
            if tensor_idx.insert(nome.clone(), tensores.len()).is_some() {
                return Err(bad(format!("nome de tensor duplicado: {nome}")));
            }
            tensores.push(TensorInfo { nome, dims, tipo, offset, elementos, parte, bytes });
        }
        // Sem sobreposição (só entre tensores com tamanho conhecido) e soma coerente com a região de dados.
        let mut faixas: Vec<(u64, u64, &str)> =
            tensores.iter().filter_map(|t| t.bytes.map(|b| (t.offset, t.offset + b, t.nome.as_str()))).collect();
        faixas.sort();
        for w in faixas.windows(2) {
            if w[0].1 > w[1].0 {
                return Err(bad(format!("tensores '{}' e '{}' se sobrepõem", w[0].2, w[1].2)));
            }
        }
        let soma = faixas.iter().try_fold(0u64, |a, f| a.checked_add(f.1 - f.0));
        if soma.is_none_or(|s| s > dados_tam) {
            return Err(bad("soma dos bytes dos tensores maior que a região de dados"));
        }
        Ok(Self { caminho: caminho.to_path_buf(), file, tamanho, versao, kv, kv_idx, tensores, tensor_idx, alinhamento, inicio_dados })
    }

    /// O descritor com o qual o índice foi lido (para mapear o mesmo arquivo, sem reabrir por caminho).
    pub fn arquivo(&self) -> &File {
        &self.file
    }

    pub fn kv(&self, chave: &str) -> Option<&Valor> {
        self.kv_idx.get(chave).map(|&i| &self.kv[i].1)
    }

    /// Todos os pares, na ordem do arquivo.
    pub fn kvs(&self) -> &[(String, Valor)] {
        &self.kv
    }

    pub fn tensor(&self, nome: &str) -> Option<&TensorInfo> {
        self.tensor_idx.get(nome).map(|&i| &self.tensores[i])
    }

    /// Soma dos bytes de todos os tensores (erro se algum tem tipo sem suporte).
    pub fn soma_bytes(&self) -> Res<u64> {
        self.tensores.iter().try_fold(0u64, |a, t| Ok(a + t.bytes()?))
    }

    fn achar(&self, nome: &str) -> Res<&TensorInfo> {
        self.tensor(nome).ok_or_else(|| bad(format!("tensor ausente: {nome}")))
    }

    pub fn ler_tensor_em(&self, nome: &str, out: &mut [u8]) -> Res<()> {
        let t = self.achar(nome)?;
        let b = t.bytes()?;
        if out.len() as u64 != b {
            return Err(bad(format!("tensor '{nome}': buffer de {} bytes, o tensor tem {b}", out.len())));
        }
        self.file.read_exact_at(out, self.inicio_dados + t.offset)?;
        Ok(())
    }

    pub fn ler_tensor_bytes(&self, nome: &str) -> Res<Vec<u8>> {
        let b = self.achar(nome)?.bytes()?;
        // `b` já foi conferido contra o tamanho do arquivo na abertura.
        let mut v = vec![0u8; b as usize];
        self.ler_tensor_em(nome, &mut v)?;
        Ok(v)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Arquivos em partes

/// Um ou mais arquivos GGUF (`<base>-0000K-of-0000N.gguf`) com o índice unificado por nome.
pub struct ConjuntoGguf {
    pub partes: Vec<Gguf>,
    indice: HashMap<String, (usize, usize)>,
}

/// Se `nome` termina em `-0000K-of-0000N.gguf`, devolve (base, K, N).
fn nome_em_partes(nome: &str) -> Option<(&str, u32, u32)> {
    let stem = nome.strip_suffix(".gguf")?;
    let i = stem.rfind("-of-")?;
    let (resto, n) = (&stem[..i], &stem[i + 4..]);
    if n.len() != 5 || resto.len() < 6 {
        return None;
    }
    let (base, k) = resto.split_at(resto.len() - 6);
    let k = k.strip_prefix('-')?;
    if k.len() != 5 || !k.bytes().all(|c| c.is_ascii_digit()) || !n.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((base, k.parse().ok()?, n.parse().ok()?))
}

fn meta_uint(g: &Gguf, chave: &str) -> Res<Option<u64>> {
    match g.kv(chave) {
        None => Ok(None),
        Some(v) => match v.como_int() {
            Some(i) if i >= 0 => Ok(Some(i as u64)),
            _ => Err(bad(format!("{chave} com valor inválido em {}", g.caminho.display()))),
        },
    }
}

impl ConjuntoGguf {
    /// Abre um arquivo único ou, se o nome segue `-00001-of-0000N.gguf`, a primeira parte e todas as outras.
    pub fn abrir(primeira: &Path) -> Res<Self> {
        let nome = primeira.file_name().and_then(|n| n.to_str()).ok_or_else(|| bad("nome de arquivo inválido"))?;
        let em_partes = nome_em_partes(nome);
        let g0 = Gguf::abrir_parte(primeira, 0)?;
        let count = meta_uint(&g0, "split.count")?;
        let n = match (em_partes, count) {
            (None, None | Some(0 | 1)) => return Self::de_partes(vec![g0]),
            (None, Some(c)) => return Err(bad(format!("split.count={c}, mas o nome do arquivo não segue -0000K-of-0000N.gguf"))),
            (Some((_, _, n)), c) => {
                if let Some(c) = c {
                    if c != n as u64 {
                        return Err(bad(format!("split.count={c} diverge do nome do arquivo (N={n})")));
                    }
                }
                n
            }
        };
        let (base, k, _) = em_partes.ok_or_else(|| bad("nome sem partes"))?;
        if k != 1 {
            return Err(bad(format!("a primeira parte precisa ser a 00001, recebi a {k}")));
        }
        if n == 0 || n > 4096 {
            return Err(bad(format!("número de partes absurdo: {n}")));
        }
        let dir = primeira.parent().unwrap_or_else(|| Path::new("."));
        let mut partes = vec![g0];
        for i in 2..=n {
            let p = dir.join(format!("{base}-{i:05}-of-{n:05}.gguf"));
            if !p.exists() {
                return Err(bad(format!("parte faltando: {}", p.display())));
            }
            partes.push(Gguf::abrir_parte(&p, (i - 1) as usize)?);
        }
        Self::de_partes(partes)
    }

    fn de_partes(partes: Vec<Gguf>) -> Res<Self> {
        let n = partes.len() as u64;
        let mut indice = HashMap::new();
        let mut total = 0u64;
        for (pi, g) in partes.iter().enumerate() {
            if n > 1 || g.kv("split.count").is_some() {
                let c = meta_uint(g, "split.count")?.ok_or_else(|| bad(format!("{} sem split.count", g.caminho.display())))?;
                if c != n {
                    return Err(bad(format!("{} declara split.count={c}, o conjunto tem {n} partes", g.caminho.display())));
                }
                let no = meta_uint(g, "split.no")?.ok_or_else(|| bad(format!("{} sem split.no", g.caminho.display())))?;
                if no != pi as u64 {
                    return Err(bad(format!("{} declara split.no={no}, esperava {pi}", g.caminho.display())));
                }
            }
            for (ti, t) in g.tensores.iter().enumerate() {
                if let Some(&(op, _)) = indice.get(&t.nome) {
                    return Err(bad(format!("tensor '{}' duplicado entre as partes {op} e {pi}", t.nome)));
                }
                indice.insert(t.nome.clone(), (pi, ti));
                total += 1;
            }
        }
        // todas as partes que declaram o total têm de concordar com a soma real (e uma declaração de tipo inválido também é erro)
        for g in &partes {
            if let Some(esperado) = meta_uint(g, "split.tensors.count")? {
                if esperado != total {
                    return Err(bad(format!(
                        "{} declara split.tensors.count={esperado}, mas as partes somam {total} tensores",
                        g.caminho.display()
                    )));
                }
            }
        }
        Ok(Self { partes, indice })
    }

    pub fn n_tensores(&self) -> usize {
        self.indice.len()
    }

    /// Metadados vêm da primeira parte (as outras só repetem o mínimo).
    pub fn kv(&self, chave: &str) -> Option<&Valor> {
        self.partes[0].kv(chave)
    }

    pub fn tensor(&self, nome: &str) -> Option<&TensorInfo> {
        self.indice.get(nome).map(|&(p, t)| &self.partes[p].tensores[t])
    }

    /// Todos os tensores, parte por parte, na ordem do arquivo.
    pub fn tensores(&self) -> impl Iterator<Item = &TensorInfo> {
        self.partes.iter().flat_map(|g| g.tensores.iter())
    }

    pub fn soma_bytes(&self) -> Res<u64> {
        self.partes.iter().try_fold(0u64, |a, g| Ok(a + g.soma_bytes()?))
    }

    fn parte_de(&self, nome: &str) -> Res<&Gguf> {
        let &(p, _) = self.indice.get(nome).ok_or_else(|| bad(format!("tensor ausente: {nome}")))?;
        Ok(&self.partes[p])
    }

    pub fn ler_tensor_em(&self, nome: &str, out: &mut [u8]) -> Res<()> {
        self.parte_de(nome)?.ler_tensor_em(nome, out)
    }

    pub fn ler_tensor_bytes(&self, nome: &str) -> Res<Vec<u8>> {
        self.parte_de(nome)?.ler_tensor_bytes(nome)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Mapeamento semântico mínimo: qwen35moe (separado do leitor)

/// Parâmetros de `qwen35moe.*`, todos lidos do arquivo.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamsQwen35Moe {
    /// Inclui a camada MTP, se houver (`block_count - nextn_predict_layers` camadas entram na inferência sem MTP).
    pub block_count: u32,
    pub embedding_length: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub key_length: u32,
    pub value_length: Option<u32>,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_feed_forward_length: u32,
    pub expert_shared_feed_forward_length: u32,
    pub ssm_conv_kernel: u32,
    pub ssm_state_size: u32,
    pub ssm_group_count: u32,
    pub ssm_time_step_rank: u32,
    pub ssm_inner_size: u32,
    pub full_attention_interval: Option<u32>,
    pub rope_dimension_count: u32,
    pub rope_dimension_sections: Vec<u32>,
    pub rope_freq_base: f64,
    pub rms_eps: f64,
    pub nextn_predict_layers: u32,
    /// Um bool por camada (`true` = recorrente/Gated DeltaNet) quando o arquivo traz o array.
    pub recurrent_layers: Option<Vec<bool>>,
}

const ARQ: &str = "qwen35moe";

fn req<'a>(kv: &dyn Fn(&str) -> Option<&'a Valor>, chave: &str) -> Res<&'a Valor> {
    kv(chave).ok_or_else(|| bad(format!("chave obrigatória ausente: {chave}")))
}

fn req_u32<'a>(kv: &dyn Fn(&str) -> Option<&'a Valor>, chave: &str) -> Res<u32> {
    opt_u32(kv, chave)?.ok_or_else(|| bad(format!("chave obrigatória ausente: {chave}")))
}

fn opt_u32<'a>(kv: &dyn Fn(&str) -> Option<&'a Valor>, chave: &str) -> Res<Option<u32>> {
    match kv(chave) {
        None => Ok(None),
        Some(v) => match v.como_int() {
            Some(i) if (0..=u32::MAX as i128).contains(&i) => Ok(Some(i as u32)),
            _ => Err(bad(format!("{chave}: valor {v:?} não é inteiro u32"))),
        },
    }
}

fn req_f64<'a>(kv: &dyn Fn(&str) -> Option<&'a Valor>, chave: &str) -> Res<f64> {
    req(kv, chave)?.como_f64().ok_or_else(|| bad(format!("{chave}: não é número")))
}

impl ParamsQwen35Moe {
    pub fn de_gguf(g: &Gguf) -> Res<Self> {
        Self::de_kv(&|k| g.kv(k))
    }

    pub fn de_conjunto(c: &ConjuntoGguf) -> Res<Self> {
        Self::de_kv(&|k| c.kv(k))
    }

    fn de_kv<'a>(kv: &dyn Fn(&str) -> Option<&'a Valor>) -> Res<Self> {
        match kv("general.architecture").and_then(Valor::como_str) {
            Some(a) if a == ARQ => {}
            Some(a) => return Err(bad(format!("general.architecture={a}, esperava {ARQ}"))),
            None => return Err(bad("chave obrigatória ausente: general.architecture")),
        }
        let k = |s: &str| format!("{ARQ}.{s}");
        let u = |s: &str| req_u32(kv, &k(s));
        let block_count = u("block_count")?;
        let nextn = opt_u32(kv, &k("nextn_predict_layers"))?.unwrap_or(0);
        let chave_s = k("rope.dimension_sections");
        let rope_dimension_sections = match req(kv, &chave_s)? {
            Valor::Array { itens: Some(v), .. } => v
                .iter()
                .map(|x| x.como_int().and_then(|i| u32::try_from(i).ok()).ok_or_else(|| bad(format!("{chave_s}: item inválido"))))
                .collect::<Res<Vec<u32>>>()?,
            _ => return Err(bad(format!("{chave_s}: não é array pequeno de inteiros"))),
        };
        let chave_r = k("attention.recurrent_layers");
        let recurrent_layers = match kv(&chave_r) {
            None => None,
            Some(Valor::Array { itens: Some(v), .. }) => {
                let b = v
                    .iter()
                    .map(|x| match x {
                        Valor::Bool(b) => Ok(*b),
                        _ => Err(bad(format!("{chave_r}: item não é bool"))),
                    })
                    .collect::<Res<Vec<bool>>>()?;
                if b.len() != block_count as usize {
                    return Err(bad(format!("{chave_r} tem {} itens, block_count={block_count}", b.len())));
                }
                Some(b)
            }
            Some(_) => return Err(bad(format!("{chave_r}: não é array de bool até {ARRAY_PEQUENO_MAX} itens"))),
        };
        if nextn > block_count {
            return Err(bad(format!("nextn_predict_layers={nextn} maior que block_count={block_count}")));
        }
        Ok(Self {
            block_count,
            embedding_length: u("embedding_length")?,
            head_count: u("attention.head_count")?,
            head_count_kv: u("attention.head_count_kv")?,
            key_length: u("attention.key_length")?,
            value_length: opt_u32(kv, &k("attention.value_length"))?,
            expert_count: u("expert_count")?,
            expert_used_count: u("expert_used_count")?,
            expert_feed_forward_length: u("expert_feed_forward_length")?,
            expert_shared_feed_forward_length: u("expert_shared_feed_forward_length")?,
            ssm_conv_kernel: u("ssm.conv_kernel")?,
            ssm_state_size: u("ssm.state_size")?,
            ssm_group_count: u("ssm.group_count")?,
            ssm_time_step_rank: u("ssm.time_step_rank")?,
            ssm_inner_size: u("ssm.inner_size")?,
            full_attention_interval: opt_u32(kv, &k("full_attention_interval"))?,
            rope_dimension_count: u("rope.dimension_count")?,
            rope_dimension_sections,
            rope_freq_base: req_f64(kv, &k("rope.freq_base"))?,
            rms_eps: req_f64(kv, &k("attention.layer_norm_rms_epsilon"))?,
            nextn_predict_layers: nextn,
            recurrent_layers,
        })
    }

    /// Camadas da inferência sem MTP (as `blk.<n>` de `n >= isto` são da camada MTP).
    pub fn camadas_sem_mtp(&self) -> u32 {
        self.block_count - self.nextn_predict_layers
    }

    /// A camada `i` é recorrente (Gated DeltaNet)? Usa `recurrent_layers`; sem ele, `full_attention_interval`
    /// (atenção plena em `(i+1) % intervalo == 0`); sem nenhum dos dois, erro.
    pub fn camada_recorrente(&self, i: u32) -> Res<bool> {
        if i >= self.block_count {
            return Err(bad(format!("camada {i} fora de block_count={}", self.block_count)));
        }
        if let Some(r) = &self.recurrent_layers {
            return Ok(r[i as usize]);
        }
        // as camadas MTP (a partir de `camadas_sem_mtp`) são de atenção plena, como no llama.cpp (`i < n_layer` junto do intervalo)
        if i >= self.camadas_sem_mtp() {
            return Ok(false);
        }
        match self.full_attention_interval {
            Some(n) if n > 0 => Ok((i + 1) % n != 0),
            _ => Err(bad("sem attention.recurrent_layers nem full_attention_interval válido")),
        }
    }
}

/// Tensores de uma camada, por nome completo (`blk.<i>.…`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TensoresDaCamada {
    /// Usados no caminho de inferência com MTP desligado.
    pub usados: Vec<String>,
    /// Existem no arquivo, mas o caminho sem MTP não usa (a camada MTP; o llama.cpp ignora com aviso).
    pub nao_usados: Vec<String>,
}

/// Lista os tensores esperados da camada `i` (com sufixo `.weight` ou o nome exato do arquivo).
pub fn tensores_da_camada(p: &ParamsQwen35Moe, i: u32) -> Res<TensoresDaCamada> {
    let recorrente = p.camada_recorrente(i)?;
    let mut sufixos: Vec<&str> = vec![
        "attn_norm.weight",
        "post_attention_norm.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_inp_shexp.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    ];
    if recorrente {
        sufixos.extend([
            "attn_qkv.weight",
            "attn_gate.weight",
            "ssm_a",
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_conv1d.weight",
            "ssm_dt.bias",
            "ssm_norm.weight",
            "ssm_out.weight",
        ]);
    } else {
        sufixos.extend([
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
        ]);
    }
    let eh_mtp = i >= p.camadas_sem_mtp();
    if eh_mtp {
        sufixos.extend(["nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.shared_head_norm.weight"]);
    }
    let nomes: Vec<String> = sufixos.iter().map(|s| format!("blk.{i}.{s}")).collect();
    Ok(if eh_mtp { TensoresDaCamada { usados: vec![], nao_usados: nomes } } else { TensoresDaCamada { usados: nomes, nao_usados: vec![] } })
}

/// Todos os tensores esperados do modelo: os globais (`token_embd`, `output_norm`, `output`) entram como usados.
pub fn tensores_esperados(p: &ParamsQwen35Moe) -> Res<TensoresDaCamada> {
    let mut r = TensoresDaCamada {
        usados: vec!["token_embd.weight".into(), "output_norm.weight".into(), "output.weight".into()],
        nao_usados: vec![],
    };
    for i in 0..p.block_count {
        let c = tensores_da_camada(p, i)?;
        r.usados.extend(c.usados);
        r.nao_usados.extend(c.nao_usados);
    }
    Ok(r)
}

/// Nomes do índice que não estão em `esperados` (usados + não usados) e esperados que faltam no índice.
pub fn comparar_com_esperados<'a>(nomes: impl Iterator<Item = &'a str>, esperados: &TensoresDaCamada) -> (Vec<String>, Vec<String>) {
    let todos: HashSet<&str> = esperados.usados.iter().chain(&esperados.nao_usados).map(|s| s.as_str()).collect();
    let tem: HashSet<&str> = nomes.collect();
    let mut extras: Vec<String> = tem.iter().filter(|n| !todos.contains(*n)).map(|s| s.to_string()).collect();
    let mut faltam: Vec<String> = todos.iter().filter(|n| !tem.contains(*n)).map(|s| s.to_string()).collect();
    extras.sort();
    faltam.sort();
    (extras, faltam)
}

// ---------------------------------------------------------------------------------------------------------------------
// Testes de unidade com fixtures sintéticas

#[cfg(test)]
pub(crate) mod testes {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Pasta temporária própria (sob `TMPDIR`); remove só os arquivos que o teste criou e depois a pasta vazia.
    pub struct Tmp {
        dir: PathBuf,
        arquivos: std::cell::RefCell<Vec<PathBuf>>,
    }

    impl Tmp {
        pub fn novo() -> Self {
            static N: AtomicU32 = AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!("gguf-teste-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
            std::fs::create_dir_all(&dir).expect("criar pasta temporária");
            Self { dir, arquivos: Default::default() }
        }
        pub fn grava(&self, nome: &str, dados: &[u8]) -> PathBuf {
            let p = self.dir.join(nome);
            std::fs::write(&p, dados).expect("gravar fixture");
            self.arquivos.borrow_mut().push(p.clone());
            p
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            for f in self.arquivos.borrow().iter() {
                let _ = std::fs::remove_file(f);
            }
            let _ = std::fs::remove_dir(&self.dir);
        }
    }

    pub fn s(v: &mut Vec<u8>, t: &str) {
        v.extend((t.len() as u64).to_le_bytes());
        v.extend(t.as_bytes());
    }

    /// Construtor de GGUF sintético. `kv` guarda cada par já serializado (chave + tipo + valor).
    #[derive(Default, Clone)]
    pub struct B {
        pub kv: Vec<Vec<u8>>,
        pub tensores: Vec<(String, Vec<u64>, u32, u64)>,
        pub dados: Vec<u8>,
        /// Alinhamento usado para preencher (o de general.alignment, se declarado, ou 32).
        pub pad: u64,
        pub n_kv_decl: Option<u64>,
        pub n_t_decl: Option<u64>,
        pub versao: Option<u32>,
        pub magic: Option<[u8; 4]>,
    }

    impl B {
        pub fn novo() -> Self {
            Self { pad: 32, ..Default::default() }
        }
        pub fn kv_u32(mut self, k: &str, v: u32) -> Self {
            let mut b = vec![];
            s(&mut b, k);
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
            self.kv.push(b);
            self
        }
        pub fn kv_str(mut self, k: &str, v: &str) -> Self {
            let mut b = vec![];
            s(&mut b, k);
            b.extend(8u32.to_le_bytes());
            s(&mut b, v);
            self.kv.push(b);
            self
        }
        pub fn kv_raw(mut self, k: &str, tipo: u32, v: &[u8]) -> Self {
            let mut b = vec![];
            s(&mut b, k);
            b.extend(tipo.to_le_bytes());
            b.extend(v);
            self.kv.push(b);
            self
        }
        pub fn tensor(mut self, nome: &str, dims: &[u64], tipo: u32, offset: u64) -> Self {
            self.tensores.push((nome.into(), dims.to_vec(), tipo, offset));
            self
        }
        pub fn bytes(&self) -> Vec<u8> {
            let mut v = vec![];
            v.extend(self.magic.unwrap_or(*b"GGUF"));
            v.extend(self.versao.unwrap_or(3).to_le_bytes());
            v.extend(self.n_t_decl.unwrap_or(self.tensores.len() as u64).to_le_bytes());
            v.extend(self.n_kv_decl.unwrap_or(self.kv.len() as u64).to_le_bytes());
            for kv in &self.kv {
                v.extend(kv);
            }
            for (nome, dims, tipo, off) in &self.tensores {
                s(&mut v, nome);
                v.extend((dims.len() as u32).to_le_bytes());
                for d in dims {
                    v.extend(d.to_le_bytes());
                }
                v.extend(tipo.to_le_bytes());
                v.extend(off.to_le_bytes());
            }
            while v.len() as u64 % self.pad != 0 {
                v.push(0);
            }
            v.extend(&self.dados);
            v
        }
    }

    /// Dois tensores F32 de 8 e 4 elementos (32 e 16 bytes), com dados reconhecíveis.
    pub fn valido() -> B {
        let mut b = B::novo().kv_str("general.architecture", "teste").kv_u32("general.alignment", 32);
        b = b.tensor("a", &[8], 0, 0).tensor("b", &[2, 2], 0, 32);
        b.dados = (0..64u8).collect();
        b
    }

    fn abre(t: &Tmp, nome: &str, b: &[u8]) -> Res<Gguf> {
        Gguf::abrir(&t.grava(nome, b))
    }

    fn erro(r: Res<Gguf>) -> String {
        match r {
            Ok(_) => panic!("esperava erro"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn valido_minimo() {
        let t = Tmp::novo();
        let g = abre(&t, "v.gguf", &valido().bytes()).unwrap();
        assert_eq!(g.tensores.len(), 2);
        assert_eq!(g.alinhamento, 32);
        assert_eq!(g.kv("general.architecture").unwrap().como_str(), Some("teste"));
        assert_eq!(g.tensor("b").unwrap().dims, vec![2, 2]);
        assert_eq!(g.soma_bytes().unwrap(), 48);
        let a = g.ler_tensor_bytes("a").unwrap();
        assert_eq!(a, (0..32u8).collect::<Vec<_>>());
        let mut b = [0u8; 16];
        g.ler_tensor_em("b", &mut b).unwrap();
        assert_eq!(b.to_vec(), (32..48u8).collect::<Vec<_>>());
        assert!(g.ler_tensor_em("b", &mut [0u8; 15]).unwrap_err().to_string().contains("buffer"));
        assert!(g.ler_tensor_bytes("nao").unwrap_err().to_string().contains("ausente"));
    }

    #[test]
    fn magic_e_versao() {
        let t = Tmp::novo();
        let mut b = valido();
        b.magic = Some(*b"GGUX");
        assert!(erro(abre(&t, "m.gguf", &b.bytes())).contains("magic"));
        let mut b = valido();
        b.versao = Some(2);
        assert!(erro(abre(&t, "v2.gguf", &b.bytes())).contains("versão 2"));
        assert!(erro(abre(&t, "vazio.gguf", &[])).contains("menor que o cabeçalho"));
    }

    #[test]
    fn truncamentos() {
        let t = Tmp::novo();
        let b = valido();
        let todo = b.bytes();
        let ini_kv = 24;
        let fim_kv = ini_kv + b.kv.iter().map(|k| k.len()).sum::<usize>();
        // meio do cabeçalho fixo, meio de um KV, meio da tabela de tensores e meio dos dados
        for (i, corte) in [10usize, ini_kv + 5, ini_kv + b.kv[0].len() + 7, fim_kv + 10].into_iter().enumerate() {
            let e = erro(abre(&t, &format!("t{i}.gguf"), &todo[..corte]));
            assert!(e.contains("trunc") || e.contains("não cabe") || e.contains("passa do fim") || e.contains("menor"), "{corte}: {e}");
        }
        let e = erro(abre(&t, "td.gguf", &todo[..todo.len() - 30]));
        assert!(e.contains("passa do fim dos dados"), "{e}");
    }

    #[test]
    fn contadores_absurdos() {
        let t = Tmp::novo();
        let mut b = valido();
        b.n_kv_decl = Some(u64::MAX);
        assert!(erro(abre(&t, "k.gguf", &b.bytes())).contains("n_kv"));
        let mut b = valido();
        b.n_t_decl = Some(1 << 60);
        assert!(erro(abre(&t, "n.gguf", &b.bytes())).contains("n_tensores"));
        // string gigante (maior que o arquivo) e string acima do limite mas dentro do "arquivo" declarado
        let mut v = valido().bytes();
        v[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(erro(abre(&t, "s.gguf", &v)).contains("passa do fim"));
        // array com contagem absurda
        let mut arr = vec![];
        arr.extend(4u32.to_le_bytes());
        arr.extend(u64::MAX.to_le_bytes());
        let b = B::novo().kv_raw("x", 9, &arr);
        assert!(erro(abre(&t, "a.gguf", &b.bytes())).contains("array"));
    }

    #[test]
    fn string_acima_do_limite() {
        let t = Tmp::novo();
        let grande = vec![b'a'; (MAX_STRING + 1) as usize];
        let mut b = B::novo();
        let mut v = vec![];
        v.extend((grande.len() as u64).to_le_bytes());
        v.extend(&grande);
        b = b.kv_raw("x", 8, &v);
        assert!(erro(abre(&t, "g.gguf", &b.bytes())).contains("acima do limite"));
    }

    #[test]
    fn arrays_pequeno_grande_e_aninhado() {
        let t = Tmp::novo();
        let mut peq = vec![];
        peq.extend(7u32.to_le_bytes());
        peq.extend(3u64.to_le_bytes());
        peq.extend([1, 0, 1]);
        let mut grande = vec![];
        grande.extend(8u32.to_le_bytes());
        grande.extend(100u64.to_le_bytes());
        for i in 0..100 {
            s(&mut grande, &format!("tok{i}"));
        }
        // array de arrays: 2 internos de u8
        let mut aninhado = vec![];
        aninhado.extend(9u32.to_le_bytes());
        aninhado.extend(2u64.to_le_bytes());
        for _ in 0..2 {
            aninhado.extend(0u32.to_le_bytes());
            aninhado.extend(2u64.to_le_bytes());
            aninhado.extend([5, 6]);
        }
        let b = B::novo().kv_raw("p", 9, &peq).kv_raw("g", 9, &grande).kv_raw("n", 9, &aninhado).kv_u32("depois", 7);
        let g = abre(&t, "arr.gguf", &b.bytes()).unwrap();
        assert_eq!(
            g.kv("p"),
            Some(&Valor::Array { tipo_elem: 7, n: 3, itens: Some(vec![Valor::Bool(true), Valor::Bool(false), Valor::Bool(true)]) })
        );
        assert_eq!(g.kv("g"), Some(&Valor::Array { tipo_elem: 8, n: 100, itens: None }));
        match g.kv("n") {
            Some(Valor::Array { n: 2, itens: Some(v), .. }) => {
                assert_eq!(v[0], Valor::Array { tipo_elem: 0, n: 2, itens: Some(vec![Valor::U8(5), Valor::U8(6)]) })
            }
            o => panic!("{o:?}"),
        }
        assert_eq!(g.kv("depois"), Some(&Valor::U32(7)));
    }

    #[test]
    fn todos_os_tipos_de_valor() {
        let t = Tmp::novo();
        let b = B::novo()
            .kv_raw("u8", 0, &[200])
            .kv_raw("i8", 1, &[0xff])
            .kv_raw("u16", 2, &65535u16.to_le_bytes())
            .kv_raw("i16", 3, &(-2i16).to_le_bytes())
            .kv_raw("u32", 4, &7u32.to_le_bytes())
            .kv_raw("i32", 5, &(-7i32).to_le_bytes())
            .kv_raw("f32", 6, &1.5f32.to_le_bytes())
            .kv_raw("bool", 7, &[1])
            .kv_str("str", "oi")
            .kv_raw("u64", 10, &u64::MAX.to_le_bytes())
            .kv_raw("i64", 11, &(-9i64).to_le_bytes())
            .kv_raw("f64", 12, &2.5f64.to_le_bytes());
        let g = abre(&t, "tipos.gguf", &b.bytes()).unwrap();
        assert_eq!(g.kv("u8"), Some(&Valor::U8(200)));
        assert_eq!(g.kv("i8"), Some(&Valor::I8(-1)));
        assert_eq!(g.kv("u16"), Some(&Valor::U16(65535)));
        assert_eq!(g.kv("i16"), Some(&Valor::I16(-2)));
        assert_eq!(g.kv("i32"), Some(&Valor::I32(-7)));
        assert_eq!(g.kv("f32"), Some(&Valor::F32(1.5)));
        assert_eq!(g.kv("bool"), Some(&Valor::Bool(true)));
        assert_eq!(g.kv("u64"), Some(&Valor::U64(u64::MAX)));
        assert_eq!(g.kv("i64"), Some(&Valor::I64(-9)));
        assert_eq!(g.kv("f64"), Some(&Valor::F64(2.5)));
        let b = B::novo().kv_raw("b", 7, &[2]);
        assert!(erro(abre(&t, "bool.gguf", &b.bytes())).contains("bool"));
        let b = B::novo().kv_raw("b", 99, &[2]);
        assert!(erro(abre(&t, "tipo.gguf", &b.bytes())).contains("inválido"));
        let b = B::novo().kv_u32("a", 1).kv_u32("a", 2);
        assert!(erro(abre(&t, "dup.gguf", &b.bytes())).contains("duplicada"));
    }

    #[test]
    fn alinhamento() {
        let t = Tmp::novo();
        for (i, a) in [0u32, 3, 48].into_iter().enumerate() {
            let b = B::novo().kv_u32("general.alignment", a);
            assert!(erro(abre(&t, &format!("al{i}.gguf"), &b.bytes())).contains("alignment"), "{a}");
        }
        // alinhamento 64 válido: dados começam no múltiplo de 64
        let mut b = B::novo().kv_u32("general.alignment", 64).tensor("a", &[8], 0, 0);
        b.pad = 64;
        b.dados = vec![7; 32];
        let g = abre(&t, "al64.gguf", &b.bytes()).unwrap();
        assert_eq!(g.inicio_dados % 64, 0);
        assert_eq!(g.ler_tensor_bytes("a").unwrap(), vec![7; 32]);
    }

    #[test]
    fn tensores_invalidos() {
        let t = Tmp::novo();
        // offset desalinhado
        let mut b = valido();
        b.tensores[1].3 = 33;
        assert!(erro(abre(&t, "des.gguf", &b.bytes())).contains("múltiplo do alinhamento"));
        // passando do fim
        let mut b = valido();
        b.tensores[1].3 = 64;
        assert!(erro(abre(&t, "fim.gguf", &b.bytes())).contains("passa do fim"));
        // sobreposição
        let mut b = valido();
        b.tensores[1].3 = 0;
        assert!(erro(abre(&t, "sob.gguf", &b.bytes())).contains("sobrepõem"));
        // nome duplicado
        let mut b = valido();
        b.tensores[1].0 = "a".into();
        assert!(erro(abre(&t, "dupn.gguf", &b.bytes())).contains("duplicado"));
        // n_dims 0 e 5, dim zero
        let mut b = valido();
        b.tensores[0].1 = vec![];
        assert!(erro(abre(&t, "d0.gguf", &b.bytes())).contains("n_dims=0"));
        let mut b = valido();
        b.tensores[0].1 = vec![1, 1, 1, 1, 8];
        assert!(erro(abre(&t, "d5.gguf", &b.bytes())).contains("n_dims=5"));
        let mut b = valido();
        b.tensores[0].1 = vec![8, 0];
        assert!(erro(abre(&t, "dz.gguf", &b.bytes())).contains("zero"));
        // elementos estouram u64
        let mut b = valido();
        b.tensores[0].1 = vec![u64::MAX, 2];
        assert!(erro(abre(&t, "ov.gguf", &b.bytes())).contains("estoura"));
    }

    #[test]
    fn ne0_nao_multiplo_do_bloco() {
        let t = Tmp::novo();
        let mut b = B::novo().tensor("q", &[33, 2], 8, 0); // Q8_0 bloco 32
        b.dados = vec![0; 256];
        let e = erro(abre(&t, "ne0.gguf", &b.bytes()));
        assert!(e.contains("não é múltiplo do bloco"), "{e}");
        // Q8_0 válido: 64 elementos = 2 blocos = 68 bytes
        let mut b = B::novo().tensor("q", &[64], 8, 0);
        b.dados = vec![1; 68];
        let g = abre(&t, "q8.gguf", &b.bytes()).unwrap();
        assert_eq!(g.tensor("q").unwrap().bytes().unwrap(), 68);
    }

    #[test]
    fn tipo_desconhecido_carrega_no_indice_e_recusa_leitura() {
        let t = Tmp::novo();
        let mut b = B::novo().tensor("x", &[8], 999, 0).tensor("y", &[8], 0, 32);
        b.dados = vec![9; 64];
        let g = abre(&t, "desc.gguf", &b.bytes()).unwrap();
        assert_eq!(g.tensor("x").unwrap().tipo, Tipo(999));
        assert_eq!(g.tensor("x").unwrap().tipo.nome(), "tipo999");
        let e = g.ler_tensor_bytes("x").unwrap_err().to_string();
        assert!(e.contains("tipo 999 sem suporte"), "{e}");
        assert!(g.ler_tensor_em("x", &mut [0u8; 32]).is_err());
        assert!(g.soma_bytes().is_err());
        assert_eq!(g.ler_tensor_bytes("y").unwrap(), vec![9; 32]);
    }

    #[test]
    fn tabela_de_tipos() {
        assert_eq!(Tipo(8).bytes(64, 64).unwrap(), 68);
        assert_eq!(Tipo(30).bytes(10, 20).unwrap(), 40);
        assert_eq!(Tipo(12).bytes(256, 512).unwrap(), 288);
        assert_eq!(Tipo(42).bytes(64, 128).unwrap(), 36);
        let ids: HashSet<u32> = TABELA_TIPOS.iter().map(|i| i.id).collect();
        assert_eq!(ids.len(), TABELA_TIPOS.len(), "ids repetidos");
        assert!(Tipo(5).bytes(1, 1).unwrap_err().to_string().contains("sem suporte"));
        // tipo conhecido sem tamanho confirmado: erro claro
        let sem = InfoTipo { id: 7777, nome: "X", bloco: None };
        assert!(sem.bloco.is_none());
    }

    // --- partes ---------------------------------------------------------------------------------------------------

    fn parte(no: u32, count: u32, tensor: &str, extra_count_total: Option<u32>) -> Vec<u8> {
        let mut b = B::novo().kv_str("general.architecture", "teste").kv_raw("split.no", 2, &(no as u16).to_le_bytes());
        b = b.kv_raw("split.count", 2, &(count as u16).to_le_bytes());
        if let Some(n) = extra_count_total {
            b = b.kv_raw("split.tensors.count", 5, &(n as i32).to_le_bytes());
        }
        b = b.tensor(tensor, &[8], 0, 0);
        b.dados = vec![no as u8; 32];
        b.bytes()
    }

    #[test]
    fn partes_validas_e_defeitos() {
        let t = Tmp::novo();
        let p1 = t.grava("m-00001-of-00002.gguf", &parte(0, 2, "a", Some(2)));
        // parte 2 faltando
        let e = ConjuntoGguf::abrir(&p1).err().unwrap().to_string();
        assert!(e.contains("parte faltando"), "{e}");
        t.grava("m-00002-of-00002.gguf", &parte(1, 2, "b", None));
        let c = ConjuntoGguf::abrir(&p1).unwrap();
        assert_eq!(c.partes.len(), 2);
        assert_eq!(c.n_tensores(), 2);
        assert_eq!(c.tensor("b").unwrap().parte, 1);
        assert_eq!(c.ler_tensor_bytes("a").unwrap(), vec![0; 32]);
        assert_eq!(c.ler_tensor_bytes("b").unwrap(), vec![1; 32]);
        assert_eq!(c.soma_bytes().unwrap(), 64);
        // split.count divergente na parte 2
        t.grava("m-00002-of-00002.gguf", &parte(1, 3, "b", None));
        let e = ConjuntoGguf::abrir(&p1).err().unwrap().to_string();
        assert!(e.contains("split.count=3"), "{e}");
        // tensor duplicado entre partes
        t.grava("m-00002-of-00002.gguf", &parte(1, 2, "a", None));
        let e = ConjuntoGguf::abrir(&p1).err().unwrap().to_string();
        assert!(e.contains("duplicado entre as partes"), "{e}");
        // split.no errado
        t.grava("m-00002-of-00002.gguf", &parte(0, 2, "b", None));
        let e = ConjuntoGguf::abrir(&p1).err().unwrap().to_string();
        assert!(e.contains("split.no"), "{e}");
        // contagem total errada
        t.grava("m-00002-of-00002.gguf", &parte(1, 2, "b", None));
        let p1b = t.grava("m-00001-of-00002.gguf", &parte(0, 2, "a", Some(5)));
        assert!(ConjuntoGguf::abrir(&p1b).err().unwrap().to_string().contains("split.tensors.count"));
        // a segunda parte declara um total diferente do real (a primeira está certa)
        let p1ok = t.grava("m-00001-of-00002.gguf", &parte(0, 2, "a", Some(2)));
        t.grava("m-00002-of-00002.gguf", &parte(1, 2, "b", Some(3)));
        let e = ConjuntoGguf::abrir(&p1ok).err().unwrap().to_string();
        assert!(e.contains("m-00002-of-00002.gguf") && e.contains("split.tensors.count=3"), "{e}");
        // a segunda parte declara split.tensors.count com tipo inválido (string)
        let mut b = B::novo().kv_str("general.architecture", "teste").kv_raw("split.no", 2, &1u16.to_le_bytes());
        b = b.kv_raw("split.count", 2, &2u16.to_le_bytes()).kv_str("split.tensors.count", "dois").tensor("b", &[8], 0, 0);
        b.dados = vec![1u8; 32];
        t.grava("m-00002-of-00002.gguf", &b.bytes());
        assert!(ConjuntoGguf::abrir(&p1ok).is_err());
        t.grava("m-00002-of-00002.gguf", &parte(1, 2, "b", None));
        // nome diz 2 partes, arquivo declara 3
        let p1c = t.grava("m-00001-of-00002.gguf", &parte(0, 3, "a", None));
        assert!(ConjuntoGguf::abrir(&p1c).err().unwrap().to_string().contains("diverge do nome"));
        // abrir pela parte 2
        let p2 = t.grava("n-00002-of-00002.gguf", &parte(1, 2, "b", None));
        assert!(ConjuntoGguf::abrir(&p2).err().unwrap().to_string().contains("primeira parte"));
        // arquivo único comum
        let u = t.grava("unico.gguf", &valido().bytes());
        assert_eq!(ConjuntoGguf::abrir(&u).unwrap().n_tensores(), 2);
    }

    #[test]
    fn nome_das_partes() {
        assert_eq!(nome_em_partes("x-y-00001-of-00003.gguf"), Some(("x-y", 1, 3)));
        assert_eq!(nome_em_partes("x.gguf"), None);
        assert_eq!(nome_em_partes("x-1-of-3.gguf"), None);
    }

    // --- qwen35moe ------------------------------------------------------------------------------------------------

    fn arr_bool(v: &[bool]) -> Vec<u8> {
        let mut r = vec![];
        r.extend(7u32.to_le_bytes());
        r.extend((v.len() as u64).to_le_bytes());
        r.extend(v.iter().map(|b| *b as u8));
        r
    }

    fn qwen(camadas: u32, nextn: u32, sem: Option<&str>) -> B {
        let mut rec: Vec<bool> = (0..camadas).map(|i| i % 4 != 3).collect();
        if nextn > 0 {
            *rec.last_mut().unwrap() = false;
        }
        let mut sec = vec![];
        sec.extend(5u32.to_le_bytes());
        sec.extend(4u64.to_le_bytes());
        for x in [11i32, 11, 10, 0] {
            sec.extend(x.to_le_bytes());
        }
        let mut b = B::novo().kv_str("general.architecture", "qwen35moe");
        let u = [
            ("block_count", camadas),
            ("embedding_length", 64),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 16),
            ("attention.value_length", 16),
            ("expert_count", 8),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 32),
            ("expert_shared_feed_forward_length", 32),
            ("nextn_predict_layers", nextn),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 16),
            ("ssm.group_count", 2),
            ("ssm.time_step_rank", 4),
            ("ssm.inner_size", 32),
            ("full_attention_interval", 4),
            ("rope.dimension_count", 8),
        ];
        for (k, v) in u {
            if Some(k) != sem {
                b = b.kv_u32(&format!("qwen35moe.{k}"), v);
            }
        }
        b = b.kv_raw("qwen35moe.rope.dimension_sections", 9, &sec);
        b = b.kv_raw("qwen35moe.rope.freq_base", 6, &1.0e7f32.to_le_bytes());
        b = b.kv_raw("qwen35moe.attention.layer_norm_rms_epsilon", 6, &1.0e-6f32.to_le_bytes());
        b.kv_raw("qwen35moe.attention.recurrent_layers", 9, &arr_bool(&rec))
    }

    #[test]
    fn qwen35moe_parametros_e_camadas() {
        let t = Tmp::novo();
        // 7 camadas sem MTP + 1 MTP: nada de 40/128 fixos
        let g = abre(&t, "q.gguf", &qwen(8, 1, None).bytes()).unwrap();
        let p = ParamsQwen35Moe::de_gguf(&g).unwrap();
        assert_eq!((p.block_count, p.expert_count, p.expert_used_count, p.nextn_predict_layers), (8, 8, 2, 1));
        assert_eq!(p.rope_dimension_sections, vec![11, 11, 10, 0]);
        assert_eq!(p.full_attention_interval, Some(4));
        assert!((p.rope_freq_base - 1.0e7).abs() < 1.0);
        assert_eq!(p.camadas_sem_mtp(), 7);
        let rec = p.recurrent_layers.clone().unwrap();
        assert_eq!(rec, vec![true, true, true, false, true, true, true, false]);
        let c0 = tensores_da_camada(&p, 0).unwrap();
        assert!(c0.usados.contains(&"blk.0.ssm_a".to_string()) && !c0.usados.contains(&"blk.0.attn_q.weight".to_string()));
        let c3 = tensores_da_camada(&p, 3).unwrap();
        assert!(c3.usados.contains(&"blk.3.attn_q.weight".to_string()) && !c3.usados.contains(&"blk.3.ssm_a".to_string()));
        let mtp = tensores_da_camada(&p, 7).unwrap();
        assert!(mtp.usados.is_empty() && mtp.nao_usados.contains(&"blk.7.nextn.eh_proj.weight".to_string()));
        assert!(tensores_da_camada(&p, 8).is_err());
        // sem recurrent_layers, usa o intervalo
        let mut p2 = p.clone();
        p2.recurrent_layers = None;
        assert!(!p2.camada_recorrente(3).unwrap() && p2.camada_recorrente(4).unwrap());
        // a camada MTP (7) nunca é recorrente no fallback, e seus tensores são os da atenção plena
        assert!(!p2.camada_recorrente(7).unwrap() && p2.camada_recorrente(6).unwrap());
        let mtp2 = tensores_da_camada(&p2, 7).unwrap();
        assert!(mtp2.nao_usados.contains(&"blk.7.attn_q.weight".to_string()) && !mtp2.nao_usados.contains(&"blk.7.ssm_a".to_string()));
        // duas camadas MTP: as duas últimas não são recorrentes
        p2.nextn_predict_layers = 2;
        assert!(!p2.camada_recorrente(6).unwrap() && !p2.camada_recorrente(7).unwrap() && p2.camada_recorrente(5).unwrap());
        p2.full_attention_interval = None;
        assert!(p2.camada_recorrente(0).is_err());
    }

    #[test]
    fn qwen35moe_chave_ausente_e_arquitetura() {
        let t = Tmp::novo();
        let g = abre(&t, "q1.gguf", &qwen(8, 1, Some("ssm.inner_size")).bytes()).unwrap();
        let e = ParamsQwen35Moe::de_gguf(&g).unwrap_err().to_string();
        assert!(e.contains("qwen35moe.ssm.inner_size"), "{e}");
        let g = abre(&t, "q2.gguf", &valido().bytes()).unwrap();
        assert!(ParamsQwen35Moe::de_gguf(&g).unwrap_err().to_string().contains("esperava qwen35moe"));
    }

    // --- fuzz leve ------------------------------------------------------------------------------------------------

    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig { cases: 300, ..ProptestConfig::default() })]

        #[test]
        fn bytes_aleatorios_apos_o_magic_nao_dao_panico(cauda in proptest::collection::vec(any::<u8>(), 0..400)) {
            let t = Tmp::novo();
            let mut v = b"GGUF".to_vec();
            v.extend(3u32.to_le_bytes());
            v.extend(cauda);
            let _ = Gguf::abrir(&t.grava("f.gguf", &v));
        }

        #[test]
        fn truncamentos_e_mutacoes_nao_dao_panico(corte in 0usize..400, pos in 0usize..400, byte in any::<u8>()) {
            let t = Tmp::novo();
            let mut v = valido().bytes();
            let p = pos % v.len();
            v[p] = byte;
            v.truncate(corte.min(v.len()));
            if let Ok(g) = Gguf::abrir(&t.grava("f.gguf", &v)) {
                for ti in &g.tensores {
                    if ti.bytes().is_ok_and(|b| b < 1 << 20) {
                        let _ = g.ler_tensor_bytes(&ti.nome);
                    }
                }
            }
        }
    }
}
