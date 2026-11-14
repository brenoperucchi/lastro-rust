//! Tokenizador BPE lido do próprio GGUF (entrega G5), igual ao do llama.cpp para o pré-tokenizador `qwen35` (Groot 19B-A3B).
//!
//! O vocabulário, as fusões e os tipos de token vêm dos metadados `tokenizer.ggml.*` do arquivo, nunca de um `tokenizer.json`.
//! O código segue o `llama-vocab.cpp` e o `unicode.cpp` do llama.cpp (commit 0893ec98f5ea, o da referência G-1), não a biblioteca
//! `tokenizers` do Hugging Face. As duas coisas diferem em pontos conhecidos, listados abaixo.
//!
//! # O que está coberto
//!
//! - `tokenizer.ggml.model = gpt2` e `tokenizer.ggml.pre = qwen35`. Qualquer outro valor vira [`ErroTokenizador::Formato`]: sem
//!   isso a tokenização seria outra em silêncio.
//! - Partição de tokens especiais no texto cru (`tokenizer_st_partition`): para cada token `CONTROL`, `USER_DEFINED` ou `UNKNOWN`, do
//!   texto mais longo ao mais curto, o texto do token é procurado nos pedaços ainda crus e vira o id dele. Com `parse_especiais =
//!   false` os `CONTROL` e `UNKNOWN` são ignorados (como o `parse_special=false` do llama.cpp); os `USER_DEFINED` continuam sendo
//!   reconhecidos. O desempate entre textos do mesmo tamanho é pelo id (o `std::sort` do llama.cpp não é estável); só importaria
//!   para dois especiais de mesmo tamanho que se sobrepusessem no mesmo ponto, o que não acontece no Groot.
//! - A mesma correção de atributos que o llama.cpp faz depois de ler os tipos: os textos de fim de geração conhecidos
//!   (`<|im_end|>`, `<|endoftext|>`, ...) viram `CONTROL` mesmo quando o arquivo os marca como normais, e `<|channel|>`,
//!   `<|message|>`, `<|start|>`, `<|constrain|>` viram `USER_DEFINED`.
//! - Pré-tokenizador `qwen35`: porta, ponto a ponto, de `unicode_regex_split_custom_qwen35`, que implementa à mão a regex
//!   `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
//!   As classes `\p{L}`, `\p{M}`, `\p{N}` e `\s` vêm das tabelas do próprio llama.cpp (`tabelas_llamacpp.rs`, geradas por
//!   `qual-runs/G5-TOKENIZADOR-20261114/gera_tabelas_llamacpp.py`), que têm a versão de Unicode do llama.cpp. As do módulo pai
//!   (`tabelas.rs`) vêm do HF e NÃO servem aqui.
//! - BPE por rank de fusão com a fila de bigramas do llama.cpp (menor rank, depois menor posição à esquerda), sobre os bytes do
//!   pedaço mapeados para caracteres como no GPT-2; o que não está no vocabulário cai para um token por byte (se existir). O
//!   `ignore_merges` não vale para o `qwen35`.
//! - `add_bos_token` e `add_eos_token` do arquivo mandam em `add_especiais` (no Groot os dois são falsos: o BOS não é posto).
//! - Decodificação (`token_to_piece`): `CONTROL`/`UNKNOWN` só saem com `renderiza_especiais`, `USER_DEFINED` sempre como texto,
//!   normais pelo mapa inverso de bytes do GPT-2.
//!
//! # O que NÃO está coberto, ou difere do Hugging Face
//!
//! - Normalização NFC: o GGUF declara `tokenizer.ggml.normalizer.nfc = true`, mas neste llama.cpp só o tokenizador UGM aplica NFC; o
//!   caminho BPE não. Este código fica igual ao llama.cpp (sem NFC). O `tokenizer.json` do HF normaliza, então um texto com acento
//!   decomposto (e + U+0301) pode dar ids diferentes do HF e iguais aos do llama.cpp. O valor declarado fica em
//!   [`TokenizadorGguf::nfc_declarado`].
//! - `lstrip`/`rstrip` de tokens especiais: o llama.cpp só os liga para alguns modelos (phi-3, mask do BERT); não valem no Groot.
//! - Entrada com UTF-8 inválido: a API recebe `&str`. O llama.cpp lança exceção nesse caso; aqui o chamador não consegue passar.
//! - Chat template: [`TokenizadorGguf::chat_template`] guarda só o texto Jinja. Falta um interpretador de Jinja (ou uma
//!   renderização fixa como a do Granite) para aplicar o template às mensagens.
//! - Limpeza de espaços na decodificação (`clean_spaces`): é falsa para o `qwen35`, então não há nada a fazer.

use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use super::tabelas_llamacpp as tab;
use super::{bytes_para_chars, ErroTokenizador};
use crate::gguf::Gguf;

fn fmt_err<T>(m: impl Into<String>) -> Result<T, ErroTokenizador> {
    Err(ErroTokenizador::Formato(m.into()))
}

// ---------------------------------------------------------------------------------------------------------------------
// Pré-tokenizador qwen35

/// Classe do ponto de código nas tabelas do llama.cpp (bits `LETRA`, `MARCA`, `NUMERO`, `ESPACO`; 0 = outra coisa definida).
fn classe(c: char) -> u8 {
    let v = c as u32;
    let i = tab::CLASSES.partition_point(|&(ini, _)| ini <= v);
    if i == 0 {
        0
    } else {
        tab::CLASSES[i - 1].1
    }
}

/// `\p{L}` do llama.cpp (flags de `unicode_cpt_flags_from_cpt`).
pub fn eh_letra(c: char) -> bool {
    classe(c) & tab::LETRA != 0
}

/// `\p{M}` do llama.cpp.
pub fn eh_marca(c: char) -> bool {
    classe(c) & tab::MARCA != 0
}

/// `\p{N}` do llama.cpp.
pub fn eh_numero(c: char) -> bool {
    classe(c) & tab::NUMERO != 0
}

/// `\s` do llama.cpp (conjunto `unicode_set_whitespace`).
pub fn eh_espaco(c: char) -> bool {
    classe(c) & tab::ESPACO != 0
}

fn minuscula_ascii(c: u32) -> u32 {
    if (0x41..=0x5A).contains(&c) {
        c + 32
    } else if c < 128 {
        c
    } else {
        tab::MINUSCULA_PARA_ASCII.iter().find(|&&(a, _)| a == c).map_or(c, |&(_, b)| b)
    }
}

/// Divide `texto` nos pedaços do pré-tokenizador `qwen35` do llama.cpp (fatias contíguas que cobrem o texto inteiro).
pub fn pre_tokeniza_qwen35<'a>(texto: &'a str) -> Vec<&'a str> {
    let cs: Vec<(usize, char)> = texto.char_indices().collect();
    let n = cs.len();
    let byte_de = |i: usize| if i < n { cs[i].0 } else { texto.len() };
    // `None` = fora do intervalo (flags zero no llama.cpp); `Some(0)` = definido mas sem L/M/N/espaço (flags != 0).
    let fl = |p: usize| -> Option<u8> { cs.get(p).map(|&(_, c)| classe(c)) };
    let tem = |p: usize, bit: u8| fl(p).is_some_and(|c| c & bit != 0);
    let cp = |p: usize| -> Option<u32> { cs.get(p).map(|&(_, c)| c as u32) };

    let mut saida = Vec::new();
    let mut prev_fim = 0usize;
    let mut pos = 0usize;
    // Registra um pedaço que termina em `fim` (em pontos de código) e devolve o comprimento, como `_add_token`.
    let mut add = |fim: usize, saida: &mut Vec<&'a str>| -> usize {
        let len = fim.saturating_sub(prev_fim);
        if len > 0 {
            saida.push(&texto[byte_de(prev_fim)..byte_de(fim)]);
        }
        prev_fim = fim;
        len
    };
    while pos < n {
        let c = cs[pos].1 as u32;
        // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
        if c == '\'' as u32 && pos + 1 < n {
            let n1 = minuscula_ascii(cp(pos + 1).unwrap_or(0));
            if [b's', b't', b'm', b'd'].iter().any(|&b| n1 == b as u32) {
                pos += add(pos + 2, &mut saida);
                continue;
            }
            if pos + 2 < n {
                let n2 = minuscula_ascii(cp(pos + 2).unwrap_or(0));
                let par = |a: u8, b: u8| n1 == a as u32 && n2 == b as u32;
                if par(b'r', b'e') || par(b'v', b'e') || par(b'l', b'l') {
                    pos += add(pos + 3, &mut saida);
                    continue;
                }
            }
        }
        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        let eh_num = tem(pos, tab::NUMERO);
        if !(c == '\r' as u32 || c == '\n' as u32 || eh_num)
            && (tem(pos, tab::LETRA) || tem(pos, tab::MARCA) || tem(pos + 1, tab::MARCA) || tem(pos + 1, tab::LETRA))
        {
            pos += 1;
            while tem(pos, tab::LETRA) || tem(pos, tab::MARCA) {
                pos += 1;
            }
            add(pos, &mut saida);
            continue;
        }
        // \p{N}
        if eh_num {
            pos += 1;
            add(pos, &mut saida);
            continue;
        }
        // ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let outra = |f: Option<u8>| f.is_none_or(|k| k & (tab::ESPACO | tab::LETRA | tab::MARCA | tab::NUMERO) == 0);
        let mut f2 = if c == ' ' as u32 { fl(pos + 1) } else { fl(pos) };
        if outra(f2) {
            if c == ' ' as u32 {
                pos += 1;
            }
            while outra(f2) && f2.is_some() {
                pos += 1;
                f2 = fl(pos);
            }
            while matches!(cp(pos), Some(0x0D | 0x0A)) {
                pos += 1;
            }
            add(pos, &mut saida);
            continue;
        }
        let mut n_esp = 0usize;
        let mut ultimo_rn = 0usize;
        while tem(pos + n_esp, tab::ESPACO) {
            if matches!(cp(pos + n_esp), Some(0x0D | 0x0A)) {
                ultimo_rn = pos + n_esp + 1;
            }
            n_esp += 1;
        }
        // \s*[\r\n]+
        if ultimo_rn > 0 {
            pos = ultimo_rn;
            add(pos, &mut saida);
            continue;
        }
        // \s+(?!\S)
        if n_esp > 1 && pos + n_esp < n {
            pos += n_esp - 1;
            add(pos, &mut saida);
            continue;
        }
        // \s+
        if n_esp > 0 {
            pos += n_esp;
            add(pos, &mut saida);
            continue;
        }
        pos += 1;
        add(pos, &mut saida);
    }
    saida
}

// ---------------------------------------------------------------------------------------------------------------------
// Leitura dos arrays grandes do cabeçalho GGUF (o `Gguf` de G0 só guarda a contagem dos arrays acima de 64 itens)

#[derive(Default)]
struct ArraysBrutos {
    tokens: Option<Vec<Vec<u8>>>,
    tipos: Option<Vec<i32>>,
    fusoes: Option<Vec<Vec<u8>>>,
}

struct Cab<R: Read> {
    r: R,
    restante: u64,
}

impl<R: Read> Cab<R> {
    fn bytes(&mut self, n: u64) -> Result<Vec<u8>, ErroTokenizador> {
        if n > self.restante {
            return fmt_err(format!("GGUF: {n} bytes pedidos com {} restantes", self.restante));
        }
        let mut v = vec![0u8; n as usize];
        self.r.read_exact(&mut v).map_err(|e| ErroTokenizador::Io(e.to_string()))?;
        self.restante -= n;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, ErroTokenizador> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, ErroTokenizador> {
        let b = self.bytes(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn texto(&mut self) -> Result<Vec<u8>, ErroTokenizador> {
        let n = self.u64()?;
        self.bytes(n)
    }
    fn pula(&mut self, n: u64) -> Result<(), ErroTokenizador> {
        if n > self.restante {
            return fmt_err("GGUF: valor passa do fim do arquivo");
        }
        let mut resto = n;
        let mut buf = [0u8; 8192];
        while resto > 0 {
            let k = resto.min(buf.len() as u64) as usize;
            self.r.read_exact(&mut buf[..k]).map_err(|e| ErroTokenizador::Io(e.to_string()))?;
            resto -= k as u64;
        }
        self.restante -= n;
        Ok(())
    }
}

fn tam_escalar(tipo: u32) -> Option<u64> {
    match tipo {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn pula_valor<R: Read>(c: &mut Cab<R>, tipo: u32, prof: u32) -> Result<(), ErroTokenizador> {
    if let Some(t) = tam_escalar(tipo) {
        return c.pula(t);
    }
    match tipo {
        8 => {
            let n = c.u64()?;
            c.pula(n)
        }
        9 => {
            if prof >= 4 {
                return fmt_err("GGUF: arrays aninhados demais");
            }
            let te = c.u32()?;
            let n = c.u64()?;
            if let Some(t) = tam_escalar(te) {
                return c.pula(n.checked_mul(t).ok_or_else(|| ErroTokenizador::Formato("GGUF: array estoura".into()))?);
            }
            for _ in 0..n {
                pula_valor(c, te, prof + 1)?;
            }
            Ok(())
        }
        o => fmt_err(format!("GGUF: tipo de valor {o} desconhecido")),
    }
}

/// Lê do cabeçalho de `caminho` os três arrays do tokenizador (tokens, tipos, fusões). Só percorre os metadados.
fn le_arrays(caminho: &Path) -> Result<ArraysBrutos, ErroTokenizador> {
    let f = File::open(caminho).map_err(|e| ErroTokenizador::Io(format!("{}: {e}", caminho.display())))?;
    let tam = f.metadata().map_err(|e| ErroTokenizador::Io(e.to_string()))?.len();
    let mut c = Cab { r: BufReader::with_capacity(1 << 20, f), restante: tam };
    if c.bytes(4)? != b"GGUF" {
        return fmt_err("magic diferente de GGUF");
    }
    let versao = c.u32()?;
    if versao != 3 {
        return fmt_err(format!("GGUF versão {versao} sem suporte"));
    }
    let _n_tensores = c.u64()?;
    let n_kv = c.u64()?;
    let mut saida = ArraysBrutos::default();
    for _ in 0..n_kv {
        let chave = c.texto()?;
        let tipo = c.u32()?;
        let alvo = match chave.as_slice() {
            b"tokenizer.ggml.tokens" => 1,
            b"tokenizer.ggml.token_type" => 2,
            b"tokenizer.ggml.merges" => 3,
            _ => 0,
        };
        if alvo == 0 {
            pula_valor(&mut c, tipo, 0)?;
            continue;
        }
        if tipo != 9 {
            return fmt_err(format!("{} não é array", String::from_utf8_lossy(&chave)));
        }
        let te = c.u32()?;
        let n = c.u64()?;
        if n > c.restante {
            return fmt_err(format!("{}: {n} itens não cabem no arquivo", String::from_utf8_lossy(&chave)));
        }
        match (alvo, te) {
            (1 | 3, 8) => {
                let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
                for _ in 0..n {
                    v.push(c.texto()?);
                }
                if alvo == 1 {
                    saida.tokens = Some(v);
                } else {
                    saida.fusoes = Some(v);
                }
            }
            (2, 5) => {
                let b = c.bytes(n * 4)?;
                saida.tipos = Some(b.chunks_exact(4).map(|x| i32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect());
            }
            _ => return fmt_err(format!("{}: tipo de elemento {te} inesperado", String::from_utf8_lossy(&chave))),
        }
    }
    Ok(saida)
}

// ---------------------------------------------------------------------------------------------------------------------
// Tokenizador

const ATTR_NORMAL: u8 = 1;
const ATTR_UNKNOWN: u8 = 2;
const ATTR_CONTROL: u8 = 4;
const ATTR_USER: u8 = 8;
const ATTR_BYTE: u8 = 16;

/// Textos que o llama.cpp força para `CONTROL` (lista de fim de geração que vale para qualquer `pre`).
const TEXTOS_EOG: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];
const TEXTOS_USER: &[&str] = &["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// Tokenizador BPE do GGUF com pré-tokenizador `qwen35`.
pub struct TokenizadorGguf {
    tokens: Vec<Vec<u8>>,
    attr: Vec<u8>,
    id_de: HashMap<Vec<u8>, u32>,
    fusoes: HashMap<Vec<u8>, u32>,
    /// Ids dos tokens especiais, do texto mais longo ao mais curto (empate pelo id).
    especiais: Vec<u32>,
    byte_para_char: [char; 256],
    char_para_byte: HashMap<char, u8>,
    modelo: String,
    pre: String,
    bos: Option<u32>,
    eos: Option<u32>,
    pad: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    nfc: bool,
    chat_template: Option<String>,
}

fn chave_fusao(a: &[u8], b: &[u8], buf: &mut Vec<u8>) {
    buf.clear();
    buf.extend_from_slice(&(a.len() as u32).to_le_bytes());
    buf.extend_from_slice(a);
    buf.extend_from_slice(b);
}

enum Frag {
    Texto(usize, usize),
    Token(u32),
}

fn acha(palha: &[u8], agulha: &[u8]) -> Option<usize> {
    if agulha.is_empty() || agulha.len() > palha.len() {
        return None;
    }
    let primeiro = agulha[0];
    let ultimo = palha.len() - agulha.len();
    let mut i = 0;
    while i <= ultimo {
        if palha[i] == primeiro && &palha[i..i + agulha.len()] == agulha {
            return Some(i);
        }
        i += 1;
    }
    None
}

struct Simbolo {
    ini: usize,
    len: usize,
    prev: i64,
    prox: i64,
}

impl TokenizadorGguf {
    /// Carrega o tokenizador de um arquivo GGUF (o primeiro arquivo, se o modelo vier em partes).
    pub fn de_gguf(caminho: &Path) -> Result<Self, ErroTokenizador> {
        let g = Gguf::abrir(caminho).map_err(|e| ErroTokenizador::Formato(format!("{e}")))?;
        let arrays = le_arrays(caminho)?;
        let texto = |k: &str| g.kv(k).and_then(|v| v.como_str()).map(str::to_owned);
        let modelo = texto("tokenizer.ggml.model").unwrap_or_default();
        if modelo != "gpt2" {
            return fmt_err(format!("tokenizer.ggml.model = {modelo:?}; só 'gpt2' (BPE) é coberto"));
        }
        let pre = texto("tokenizer.ggml.pre").unwrap_or_default();
        if pre != "qwen35" {
            return fmt_err(format!("tokenizer.ggml.pre = {pre:?}; só 'qwen35' é coberto"));
        }
        let tokens = arrays.tokens.ok_or_else(|| ErroTokenizador::Formato("falta tokenizer.ggml.tokens".into()))?;
        let tipos = arrays.tipos.ok_or_else(|| ErroTokenizador::Formato("falta tokenizer.ggml.token_type".into()))?;
        let fusoes_txt = arrays.fusoes.ok_or_else(|| ErroTokenizador::Formato("falta tokenizer.ggml.merges".into()))?;
        if tipos.len() < tokens.len() {
            return fmt_err(format!("token_type tem {} itens, tokens {}", tipos.len(), tokens.len()));
        }
        if tokens.len() > u32::MAX as usize / 2 {
            return fmt_err("vocabulário grande demais");
        }
        let id_kv = |k: &str| -> Option<u32> { g.kv(k).and_then(|v| v.como_int()).and_then(|i| u32::try_from(i).ok()) };
        let n = tokens.len();
        let valido = |i: Option<u32>| i.filter(|&x| (x as usize) < n);
        let bool_kv = |k: &str| -> Option<bool> {
            match g.kv(k) {
                Some(crate::gguf::Valor::Bool(b)) => Some(*b),
                _ => None,
            }
        };
        // O texto vazio vira "[EMPTY_<i>]", como no llama.cpp.
        let mut tokens = tokens;
        for (i, t) in tokens.iter_mut().enumerate() {
            if t.is_empty() {
                *t = format!("[EMPTY_{i}]").into_bytes();
            }
        }
        let mut id_de = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            id_de.insert(t.clone(), i as u32); // o último vence, como `token_to_id[word] = i`
        }
        let mut attr: Vec<u8> = tipos[..n]
            .iter()
            .map(|&t| match t {
                1 => ATTR_NORMAL,
                2 => ATTR_UNKNOWN,
                3 => ATTR_CONTROL,
                4 => ATTR_USER,
                6 => ATTR_BYTE,
                _ => 0,
            })
            .collect();
        for t in TEXTOS_EOG {
            if let Some(&id) = id_de.get(t.as_bytes()) {
                attr[id as usize] |= ATTR_CONTROL;
            }
        }
        for t in TEXTOS_USER {
            if let Some(&id) = id_de.get(t.as_bytes()) {
                attr[id as usize] = ATTR_USER;
            }
        }
        let mut especiais: Vec<u32> = (0..n as u32).filter(|&i| attr[i as usize] & (ATTR_CONTROL | ATTR_USER | ATTR_UNKNOWN) != 0).collect();
        especiais.sort_by(|&a, &b| tokens[b as usize].len().cmp(&tokens[a as usize].len()).then(a.cmp(&b)));

        let mut fusoes = HashMap::with_capacity(fusoes_txt.len());
        let mut buf = Vec::new();
        for (i, m) in fusoes_txt.iter().enumerate() {
            // `strchr(word + 1, ' ')`: o separador é o primeiro espaço depois do primeiro byte; sem ele, o par é ("", "").
            let sep = if m.is_empty() { None } else { m[1..].iter().position(|&b| b == b' ').map(|p| p + 1) };
            match sep {
                Some(p) => chave_fusao(&m[..p], &m[p + 1..], &mut buf),
                None => chave_fusao(b"", b"", &mut buf),
            }
            fusoes.entry(buf.clone()).or_insert(i as u32);
        }

        let byte_para_char = bytes_para_chars();
        let char_para_byte = byte_para_char.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        Ok(Self {
            tokens,
            attr,
            id_de,
            fusoes,
            especiais,
            byte_para_char,
            char_para_byte,
            modelo,
            pre,
            bos: valido(id_kv("tokenizer.ggml.bos_token_id")),
            eos: valido(id_kv("tokenizer.ggml.eos_token_id")),
            pad: valido(id_kv("tokenizer.ggml.padding_token_id")),
            add_bos: bool_kv("tokenizer.ggml.add_bos_token").unwrap_or(false),
            add_eos: bool_kv("tokenizer.ggml.add_eos_token").unwrap_or(false),
            nfc: bool_kv("tokenizer.ggml.normalizer.nfc").unwrap_or(false),
            chat_template: texto("tokenizer.chat_template"),
        })
    }

    pub fn tamanho_vocabulario(&self) -> usize {
        self.tokens.len()
    }
    pub fn modelo(&self) -> &str {
        &self.modelo
    }
    pub fn pre(&self) -> &str {
        &self.pre
    }
    pub fn id_bos(&self) -> Option<u32> {
        self.bos
    }
    pub fn id_eos(&self) -> Option<u32> {
        self.eos
    }
    pub fn id_pad(&self) -> Option<u32> {
        self.pad
    }
    /// `add_bos_token` do arquivo (o que `llama-tokenize` usa para pôr o BOS sozinho).
    pub fn adiciona_bos(&self) -> bool {
        self.add_bos
    }
    pub fn adiciona_eos(&self) -> bool {
        self.add_eos
    }
    /// `tokenizer.ggml.normalizer.nfc` como declarado no arquivo; este código NÃO aplica NFC (ver a documentação do módulo).
    pub fn nfc_declarado(&self) -> bool {
        self.nfc
    }
    /// Texto Jinja de `tokenizer.chat_template`, sem interpretar.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }
    /// Texto de um token (bytes do GGUF, já no alfabeto de bytes do GPT-2 para os normais).
    pub fn texto_do_token(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize).map(Vec::as_slice)
    }
    /// Id de um token pelo texto exato.
    pub fn id_do_texto(&self, texto: &[u8]) -> Option<u32> {
        self.id_de.get(texto).copied()
    }
    /// Ids dos tokens especiais (`CONTROL`, `USER_DEFINED`, `UNKNOWN`), do texto mais longo ao mais curto.
    pub fn ids_especiais(&self) -> &[u32] {
        &self.especiais
    }
    /// O token é `CONTROL` ou `UNKNOWN` (ignorado na leitura de especiais com `parse_especiais = false`)?
    pub fn eh_controle(&self, id: u32) -> bool {
        self.attr.get(id as usize).is_some_and(|a| a & (ATTR_CONTROL | ATTR_UNKNOWN) != 0)
    }

    fn particiona(&self, texto: &str, parse_especiais: bool) -> Vec<Frag> {
        let bruto = texto.as_bytes();
        let mut frags = vec![Frag::Texto(0, bruto.len())];
        for &id in &self.especiais {
            let a = self.attr[id as usize];
            if !parse_especiais && a & (ATTR_CONTROL | ATTR_UNKNOWN) != 0 {
                continue;
            }
            let alvo = &self.tokens[id as usize];
            let mut novo = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                let (mut ini, fim) = match f {
                    Frag::Token(_) => {
                        novo.push(f);
                        continue;
                    }
                    Frag::Texto(i, j) => (i, j),
                };
                while let Some(p) = acha(&bruto[ini..fim], alvo) {
                    let p = ini + p;
                    if p > ini {
                        novo.push(Frag::Texto(ini, p));
                    }
                    novo.push(Frag::Token(id));
                    ini = p + alvo.len();
                }
                if ini < fim {
                    novo.push(Frag::Texto(ini, fim));
                }
            }
            frags = novo;
        }
        frags
    }

    fn rank(&self, a: &[u8], b: &[u8], buf: &mut Vec<u8>) -> Option<u32> {
        chave_fusao(a, b, buf);
        self.fusoes.get(buf.as_slice()).copied()
    }

    /// BPE de uma palavra já mapeada para o alfabeto de bytes (UTF-8), como `llm_tokenizer_bpe_session::tokenize`.
    fn bpe_palavra(&self, palavra: &[u8], saida: &mut Vec<u32>) {
        let mut sims: Vec<Simbolo> = Vec::new();
        let mut off = 0usize;
        while off < palavra.len() {
            let alto = palavra[off] >> 4;
            let l = match alto {
                0xC | 0xD => 2,
                0xE => 3,
                0xF => 4,
                _ => 1,
            }
            .min(palavra.len() - off);
            let i = sims.len() as i64;
            sims.push(Simbolo { ini: off, len: l, prev: i - 1, prox: if off + l == palavra.len() { -1 } else { i + 1 } });
            off += l;
        }
        let mut buf = Vec::new();
        let mut fila: BinaryHeap<std::cmp::Reverse<(u32, usize, usize, usize)>> = BinaryHeap::new();
        let empurra = |sims: &[Simbolo], fila: &mut BinaryHeap<std::cmp::Reverse<(u32, usize, usize, usize)>>, l: i64, r: i64, buf: &mut Vec<u8>| {
            if l < 0 || r < 0 {
                return;
            }
            let (sl, sr) = (&sims[l as usize], &sims[r as usize]);
            let a = &palavra[sl.ini..sl.ini + sl.len];
            let b = &palavra[sr.ini..sr.ini + sr.len];
            if let Some(rk) = self.rank(a, b, buf) {
                fila.push(std::cmp::Reverse((rk, l as usize, r as usize, a.len() + b.len())));
            }
        };
        for i in 1..sims.len() as i64 {
            empurra(&sims, &mut fila, i - 1, i, &mut buf);
        }
        while let Some(std::cmp::Reverse((_, l, r, tam))) = fila.pop() {
            if sims[l].len == 0 || sims[r].len == 0 || sims[l].len + sims[r].len != tam {
                continue; // bigrama desatualizado
            }
            let r_len = sims[r].len;
            let r_prox = sims[r].prox;
            sims[l].len += r_len;
            sims[r].len = 0;
            sims[l].prox = r_prox;
            if r_prox >= 0 {
                sims[r_prox as usize].prev = l as i64;
            }
            let (lp, lx) = (sims[l].prev, sims[l].prox);
            empurra(&sims, &mut fila, lp, l as i64, &mut buf);
            empurra(&sims, &mut fila, l as i64, lx, &mut buf);
        }
        for s in sims.iter().filter(|s| s.len > 0) {
            let txt = &palavra[s.ini..s.ini + s.len];
            if let Some(&id) = self.id_de.get(txt) {
                saida.push(id);
            } else {
                // um token por byte, só se o byte (um caractere ASCII) existir como token. O llama.cpp tenta cada byte como texto de
                // 1 byte sem filtro; o filtro `b < 128` só é equivalente porque o texto aqui está no alfabeto de bytes do BPE (UTF-8
                // de caracteres mapeados), em que um byte >= 128 sozinho não é um token válido. Conferido no vocabulário do Groot (nenhum
                // token de 1 byte acima de 0x7F); em outro GGUF isso precisa ser reconferido.
                for &b in txt {
                    if b < 128 {
                        if let Some(&id) = self.id_de.get(&[b][..]) {
                            saida.push(id);
                        }
                    }
                }
            }
        }
    }

    fn codifica_texto(&self, texto: &str, saida: &mut Vec<u32>) {
        let mut palavra = String::new();
        for p in pre_tokeniza_qwen35(texto) {
            palavra.clear();
            palavra.extend(p.bytes().map(|b| self.byte_para_char[b as usize]));
            self.bpe_palavra(palavra.as_bytes(), saida);
        }
    }

    /// Tokeniza `texto`.
    ///
    /// - `add_especiais`: põe BOS/EOS se o arquivo manda (`add_bos_token`/`add_eos_token`); no Groot os dois são falsos.
    /// - `parse_especiais`: reconhece no texto os tokens especiais escritos literalmente (`<|im_start|>`...). O `llama-tokenize`
    ///   liga isto por padrão; o `g1-dump` (e o `llama_tokenize` da biblioteca) usa falso.
    pub fn codifica(&self, texto: &str, add_especiais: bool, parse_especiais: bool) -> Vec<u32> {
        let mut saida = Vec::new();
        if add_especiais && self.add_bos {
            if let Some(b) = self.bos {
                saida.push(b);
            }
        }
        if !texto.is_empty() {
            for f in self.particiona(texto, parse_especiais) {
                match f {
                    Frag::Token(id) => saida.push(id),
                    Frag::Texto(i, j) => self.codifica_texto(&texto[i..j], &mut saida),
                }
            }
        }
        if add_especiais && self.add_eos {
            if let Some(e) = self.eos {
                saida.push(e);
            }
        }
        saida
    }

    /// Bytes que `ids` representam (`token_to_piece` do llama.cpp). Com `renderiza_especiais = false` os `CONTROL`/`UNKNOWN`
    /// não saem; os `USER_DEFINED` saem sempre.
    pub fn decodifica_bytes(&self, ids: &[u32], renderiza_especiais: bool) -> Result<Vec<u8>, ErroTokenizador> {
        let mut out = Vec::new();
        for &id in ids {
            let (Some(t), Some(&a)) = (self.tokens.get(id as usize), self.attr.get(id as usize)) else {
                return Err(ErroTokenizador::IdDesconhecido(id));
            };
            if a & (ATTR_CONTROL | ATTR_UNKNOWN) != 0 {
                if renderiza_especiais {
                    out.extend_from_slice(t);
                }
            } else if a & ATTR_USER != 0 {
                out.extend_from_slice(t);
            } else if a & ATTR_NORMAL != 0 {
                let s = String::from_utf8_lossy(t);
                for c in s.chars() {
                    match self.char_para_byte.get(&c) {
                        Some(&b) => out.push(b),
                        None => {
                            // mesmo texto de erro do `llama_decode_text`
                            out.extend_from_slice(b"[UNK_BYTE_0x");
                            let mut tmp = [0u8; 4];
                            for b in c.encode_utf8(&mut tmp).bytes() {
                                out.extend_from_slice(format!("{b:02x}").as_bytes());
                            }
                            out.extend_from_slice(s.as_bytes());
                            out.push(b']');
                        }
                    }
                }
            } else if a & ATTR_BYTE != 0 {
                let mut cs = String::from_utf8_lossy(t).chars().collect::<Vec<_>>().into_iter();
                match (cs.next().and_then(|c| self.char_para_byte.get(&c)), cs.next()) {
                    (Some(&b), None) => out.push(b),
                    _ => return fmt_err(format!("token de byte {id} sem byte correspondente")),
                }
            }
        }
        Ok(out)
    }

    /// Como [`Self::decodifica_bytes`], com `U+FFFD` no lugar de UTF-8 inválido (sequência cortada entre tokens).
    pub fn decodifica(&self, ids: &[u32], renderiza_especiais: bool) -> Result<String, ErroTokenizador> {
        Ok(String::from_utf8_lossy(&self.decodifica_bytes(ids, renderiza_especiais)?).into_owned())
    }
}

#[cfg(test)]
mod testes {
    use super::*;

    fn pt(t: &str) -> Vec<&str> {
        pre_tokeniza_qwen35(t)
    }

    #[test]
    fn pre_tokeniza_casos_basicos() {
        assert_eq!(pt(""), Vec::<&str>::new());
        assert_eq!(pt("Hello world"), vec!["Hello", " world"]);
        assert_eq!(pt("a 12"), vec!["a", " ", "1", "2"]);
        assert_eq!(pt("x\n\ny"), vec!["x", "\n\n", "y"]);
        assert_eq!(pt("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pt("don't"), vec!["don", "'t"]);
        assert_eq!(pt("DON'T"), vec!["DON", "'T"]);
        assert_eq!(pt("ação!"), vec!["ação", "!"]);
        assert_eq!(pt("ok "), vec!["ok", " "]);
        assert_eq!(pt("a ,\n"), vec!["a", " ,\n"]);
    }

    #[test]
    fn pre_tokeniza_cobre_o_texto_inteiro() {
        for t in ["", " ", "  ", "\r\n", "e\u{301}x", "😀 ok", "a\u{a0}\u{a0}b", "1234", "'", "''s", " \n \n"] {
            assert_eq!(pt(t).concat(), t, "cobertura de {t:?}");
        }
    }

    #[test]
    fn classes_de_unicode_do_llamacpp() {
        assert!(eh_letra('a') && eh_letra('ç') && eh_letra('日'));
        assert!(eh_marca('\u{301}') && !eh_letra('\u{301}'));
        assert!(eh_numero('7') && eh_numero('٣'));
        assert!(eh_espaco(' ') && eh_espaco('\u{85}') && eh_espaco('\u{a0}') && !eh_espaco('x'));
    }
}
