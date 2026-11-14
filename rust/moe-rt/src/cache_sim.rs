//! G3a: simulador (só CPU, sem alocar pesos) do cache de experts quantizados com tamanhos reais.
//!
//! O que entra: (1) um [`Inventario`] lido do manifesto de tensores do GGUF (nome, tipo, dims, offset, bytes), de onde saem o tamanho
//! da fatia contígua de cada expert por (camada, tensor) e o que é residente (denso, KV, estado GDN); (2) um [`Traco`] de roteamento
//! (os dumps `ffn_moe_topk-N` do llama.cpp), convertido em [`Lote`]s: no prefill, um lote por (chunk, camada) com a união dos experts
//! dos tokens do chunk; no decode, um lote por (token, camada) com os 8 experts.
//!
//! O que sai: [`Relatorio`] com acertos, faltas, bytes transferidos (RAM para GPU), despejos, pico de residência, bytes por classe de
//! tamanho, ondas de staging e eventos opcionais. Políticas: LRU, LFU, protegida por geração, segmentada e Belady (MIN, o limite
//! inferior de faltas).
//!
//! Regras do modelo (todas declaradas no relatório do G3a):
//! - A unidade de cache é o expert inteiro de uma camada (gate + up + down juntos, a soma das três fatias); a classe é o tamanho do item.
//! - O orçamento é em BYTES. [`Particao::Global`] usa um orçamento só; [`Particao::PorClasse`] divide o orçamento entre as classes em
//!   proporção ao total de bytes de experts de cada classe (com uma classe só, as duas coincidem).
//! - Os itens de um lote estão EM USO até o fim do lote: nenhuma política despeja um item do lote corrente. Uma falta que não cabe
//!   (tudo que poderia sair está em uso, ou o item é maior que o pool) é um BYPASS: o item passa pelo staging, é usado e não fica.
//! - Dentro de um lote os acertos são resolvidos primeiro, depois as faltas, na ordem do lote (mais tokens primeiro, empate pelo id);
//!   no MIN as faltas são admitidas na ordem do uso mais próximo (a escolha de quem entra primeiro faz parte do ótimo).
//! - LFU conta acessos em lotes e zera a contagem quando o item é admitido de novo.
//! - Belady admite com bypass (só admite se o item for usado antes do que a vítima), o que o torna um limite inferior válido para as
//!   outras políticas; é EXATO quando todos os itens têm o mesmo tamanho (o caso do Groot, uma classe só); com tamanhos mistos é
//!   uma heurística de referência (o problema geral é NP-difícil).
//! - O staging é só host (pinned); não consome VRAM. O simulador conta as ondas (`ceil(bytes de faltas do lote / staging)`).
//!
//! Sem unsafe, sem dependência nova.
use std::collections::BTreeMap;
use std::path::Path;

/// Fase de um lote: o passo 0 do traço é o prefill; os demais são decode token a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fase {
    Prefill = 0,
    Decode = 1,
}

/// Política de despejo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Politica {
    /// Despeja o menos recentemente usado.
    Lru,
    /// Despeja o menos frequente (contagem desde a admissão), empate pelo menos recente.
    Lfu,
    /// Protege os itens tocados nas últimas `geracoes + 1` gerações (chunk de prefill ou token de decode); entre os mais antigos
    /// despeja o menos frequente; se não sobrar nenhum, cai para LRU (a proteção de geração é mole, a de uso é dura).
    Protegida { geracoes: u64 },
    /// Segmentada: itens tocados uma só vez desde a admissão (probatórios) saem antes dos reutilizados; LRU dentro de cada grupo.
    Segmentada,
    /// Na fase Prefill só admite com espaço livre (senão bypass: não despeja nada, o que protege contra varredura cíclica); no decode, LRU.
    SemDespejoNoPrefill,
    /// MIN: despeja o item cujo próximo uso é o mais distante (com bypass).
    Belady,
}

impl Politica {
    pub fn nome(&self) -> String {
        match self {
            Politica::Lru => "LRU".into(),
            Politica::Lfu => "LFU".into(),
            Politica::Protegida { geracoes } => format!("PROT-G{geracoes}"),
            Politica::Segmentada => "SEG".into(),
            Politica::SemDespejoNoPrefill => "SEM-DESPEJO-PREFILL".into(),
            Politica::Belady => "MIN".into(),
        }
    }
}

/// Como o orçamento em bytes vira pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Particao {
    Global,
    PorClasse,
}

/// Tamanho e classe de cada item (item = expert de uma camada).
#[derive(Clone, Debug)]
pub struct Catalogo {
    tamanho: Vec<u64>,
    classe: Vec<usize>,
    n_classes: usize,
}

impl Catalogo {
    pub fn novo(tamanho: Vec<u64>, classe: Vec<usize>) -> Result<Catalogo, String> {
        if tamanho.len() != classe.len() {
            return Err("catálogo: tamanhos e classes com comprimentos diferentes".into());
        }
        if tamanho.contains(&0) {
            return Err("catálogo: item de tamanho zero".into());
        }
        let n_classes = classe.iter().copied().max().map_or(0, |m| m + 1);
        Ok(Catalogo { tamanho, classe, n_classes })
    }
    pub fn len(&self) -> usize {
        self.tamanho.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tamanho.is_empty()
    }
    pub fn tamanho(&self, i: usize) -> u64 {
        self.tamanho[i]
    }
    pub fn classe(&self, i: usize) -> usize {
        self.classe[i]
    }
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }
    /// Soma dos bytes de todos os itens de uma classe.
    pub fn bytes_da_classe(&self, c: usize) -> u64 {
        self.tamanho.iter().zip(&self.classe).filter(|(_, &k)| k == c).map(|(&t, _)| t).sum()
    }
    pub fn bytes_total(&self) -> u64 {
        self.tamanho.iter().sum()
    }
    /// Quantos itens tem a classe e o tamanho de um deles (o primeiro), para os diagnósticos de slots.
    pub fn itens_da_classe(&self, c: usize) -> (usize, u64) {
        let mut n = 0;
        let mut t = 0;
        for (i, &k) in self.classe.iter().enumerate() {
            if k == c {
                if n == 0 {
                    t = self.tamanho[i];
                }
                n += 1;
            }
        }
        (n, t)
    }
}

/// Um lote de acessos: os experts distintos pedidos por uma camada num passo do motor.
#[derive(Clone, Debug)]
pub struct Lote {
    pub fase: Fase,
    /// Passo do traço (0 = prefill).
    pub passo: usize,
    /// Geração: contador que sobe a cada chunk de prefill e a cada token de decode.
    pub geracao: u64,
    pub camada: usize,
    /// Ids de item distintos.
    pub itens: Vec<u32>,
    /// Tokens que este lote cobre.
    pub tokens: usize,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub orcamento_bytes: u64,
    pub politica: Politica,
    pub particao: Particao,
    /// Staging pinned de host, em bytes (precisa caber o maior item).
    pub staging_bytes: u64,
    pub registrar_eventos: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Metricas {
    pub acessos: u64,
    pub hits: u64,
    pub misses: u64,
    /// Faltas que não foram admitidas (passaram só pelo staging).
    pub bypass: u64,
    pub bytes_transferidos: u64,
    pub despejos: u64,
    pub ondas: u64,
}

impl Metricas {
    pub fn taxa_acerto(&self) -> f64 {
        if self.acessos == 0 {
            0.0
        } else {
            self.hits as f64 / self.acessos as f64
        }
    }
    fn soma(&mut self, o: &Metricas) {
        self.acessos += o.acessos;
        self.hits += o.hits;
        self.misses += o.misses;
        self.bypass += o.bypass;
        self.bytes_transferidos += o.bytes_transferidos;
        self.despejos += o.despejos;
        self.ondas += o.ondas;
    }
}

/// O que aconteceu com um acesso (só com `registrar_eventos`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evento {
    pub lote: usize,
    pub item: u32,
    pub hit: bool,
    pub admitido: bool,
    pub despejados: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Relatorio {
    pub total: Metricas,
    /// Índice 0 = prefill, 1 = decode.
    pub por_fase: [Metricas; 2],
    /// Por camada e fase.
    pub por_camada: Vec<[Metricas; 2]>,
    pub bytes_por_classe: Vec<u64>,
    pub misses_por_classe: Vec<u64>,
    pub acessos_por_classe: Vec<u64>,
    /// Maior soma de bytes residentes em qualquer instante (entre lotes).
    pub pico_residencia_bytes: u64,
    pub pico_residencia_itens: u64,
    pub pico_por_classe: Vec<u64>,
    pub residencia_final_por_classe: Vec<u64>,
    /// Maior quantidade de bytes de faltas numa onda de staging.
    pub pico_staging_bytes: u64,
    pub max_ondas_lote: u64,
    /// Bytes transferidos por passo do traço.
    pub bytes_por_passo: Vec<u64>,
    /// Acessos, acertos e faltas somados por passo do traço.
    pub por_passo: Vec<Metricas>,
    pub eventos: Vec<Evento>,
}

const INF: u64 = u64::MAX;

struct Motor<'a> {
    cat: &'a Catalogo,
    cfg: &'a Config,
    cap: Vec<u64>,
    usado: Vec<u64>,
    pool_de: Vec<usize>,
    res: Vec<bool>,
    pos: Vec<usize>,
    resid: Vec<Vec<u32>>,
    last: Vec<u64>,
    freq: Vec<u64>,
    ger: Vec<u64>,
    pin: Vec<usize>,
    marca: Vec<usize>,
    stamp_marca: usize,
    clock: u64,
    usos: Vec<Vec<u32>>,
    cur: Vec<usize>,
}

impl<'a> Motor<'a> {
    fn proximo_uso(&mut self, i: usize, lote: usize) -> u64 {
        if self.usos.is_empty() {
            return INF;
        }
        let v = &self.usos[i];
        let c = &mut self.cur[i];
        while *c < v.len() && v[*c] as usize <= lote {
            *c += 1;
        }
        if *c < v.len() {
            v[*c] as u64
        } else {
            INF
        }
    }

    /// Compara os usos futuros (lotes depois de `lote`) de dois itens, lexicograficamente, com "nunca mais" como infinito: Menor = usado
    /// antes. O desempate pelos usos seguintes importa porque dois itens podem ser pedidos no mesmo lote.
    fn cmp_futuro(&mut self, a: usize, b: usize, lote: usize) -> std::cmp::Ordering {
        self.proximo_uso(a, lote);
        self.proximo_uso(b, lote);
        let (x, y) = (&self.usos[a][self.cur[a]..], &self.usos[b][self.cur[b]..]);
        for k in 0..x.len().max(y.len()) {
            let (u, v) = (x.get(k).copied().unwrap_or(u32::MAX), y.get(k).copied().unwrap_or(u32::MAX));
            if u != v {
                return u.cmp(&v);
            }
        }
        std::cmp::Ordering::Equal
    }

    /// Chave de despejo (menor sai primeiro) de um item residente fora de uso.
    fn chave(&mut self, i: usize, ger_atual: u64) -> (u64, u64, u64) {
        match self.cfg.politica {
            Politica::Lru | Politica::SemDespejoNoPrefill => (self.last[i], 0, 0),
            Politica::Lfu => (self.freq[i], self.last[i], 0),
            Politica::Segmentada => ((self.freq[i] >= 2) as u64, self.last[i], 0),
            Politica::Protegida { geracoes } => {
                if self.ger[i].saturating_add(geracoes) < ger_atual {
                    (0, self.freq[i], self.last[i])
                } else {
                    (1, self.last[i], 0)
                }
            }
            Politica::Belady => (0, 0, 0),
        }
    }

    fn escolher(&mut self, pool: usize, lote: usize, ger_atual: u64) -> Option<u32> {
        if self.cfg.politica == Politica::Belady {
            let mut melhor: Option<u32> = None;
            for k in 0..self.resid[pool].len() {
                let it = self.resid[pool][k];
                let i = it as usize;
                if self.pin[i] == lote + 1 || self.marca[i] == self.stamp_marca {
                    continue;
                }
                melhor = match melhor {
                    None => Some(it),
                    Some(m) => {
                        if self.cmp_futuro(i, m as usize, lote).is_gt() {
                            Some(it)
                        } else {
                            Some(m)
                        }
                    }
                };
            }
            return melhor;
        }
        let mut melhor: Option<((u64, u64, u64), u32)> = None;
        for k in 0..self.resid[pool].len() {
            let it = self.resid[pool][k];
            let i = it as usize;
            if self.pin[i] == lote + 1 || self.marca[i] == self.stamp_marca {
                continue;
            }
            let ch = self.chave(i, ger_atual);
            if melhor.is_none_or(|(m, _)| ch < m) {
                melhor = Some((ch, it));
            }
        }
        melhor.map(|(_, it)| it)
    }

    fn remover(&mut self, it: u32) {
        let i = it as usize;
        let p = self.pool_de[i];
        let k = self.pos[i];
        let ultimo = self.resid[p].len() - 1;
        self.resid[p].swap(k, ultimo);
        let movido = self.resid[p][k] as usize;
        self.pos[movido] = k;
        self.resid[p].pop();
        self.res[i] = false;
        self.usado[p] -= self.cat.tamanho(i);
    }

    fn inserir(&mut self, it: u32) {
        let i = it as usize;
        let p = self.pool_de[i];
        self.pos[i] = self.resid[p].len();
        self.resid[p].push(it);
        self.res[i] = true;
        self.usado[p] += self.cat.tamanho(i);
    }
}

/// Simula `lotes` sobre o catálogo. `n_camadas` dimensiona `por_camada`.
pub fn simular(cat: &Catalogo, lotes: &[Lote], n_camadas: usize, cfg: &Config) -> Result<Relatorio, String> {
    let n = cat.len();
    let max_item = (0..n).map(|i| cat.tamanho(i)).max().unwrap_or(0);
    if cfg.staging_bytes == 0 || cfg.staging_bytes < max_item {
        return Err(format!("staging de {} bytes não comporta o maior item ({max_item} bytes)", cfg.staging_bytes));
    }
    let n_cls = cat.n_classes();
    let (cap, pool_de) = match cfg.particao {
        Particao::Global => (vec![cfg.orcamento_bytes], vec![0usize; n]),
        Particao::PorClasse => {
            let tot = cat.bytes_total().max(1) as u128;
            let cap: Vec<u64> = (0..n_cls).map(|c| (cfg.orcamento_bytes as u128 * cat.bytes_da_classe(c) as u128 / tot) as u64).collect();
            (cap, (0..n).map(|i| cat.classe(i)).collect())
        }
    };
    let n_pools = cap.len();
    // validação e, para o MIN, a lista de lotes em que cada item aparece
    let mut usos: Vec<Vec<u32>> = Vec::new();
    if cfg.politica == Politica::Belady {
        usos = vec![Vec::new(); n];
    }
    for (b, l) in lotes.iter().enumerate() {
        if l.camada >= n_camadas {
            return Err(format!("lote {b}: camada {} fora de 0..{n_camadas}", l.camada));
        }
        let mut vistos = std::collections::BTreeSet::new();
        for &it in &l.itens {
            if it as usize >= n {
                return Err(format!("lote {b}: item {it} fora do catálogo ({n})"));
            }
            if !vistos.insert(it) {
                return Err(format!("lote {b}: item {it} repetido"));
            }
            if cfg.politica == Politica::Belady {
                usos[it as usize].push(b as u32);
            }
        }
    }
    let mut m = Motor {
        cat,
        cfg,
        cap,
        usado: vec![0; n_pools],
        pool_de,
        res: vec![false; n],
        pos: vec![0; n],
        resid: vec![Vec::new(); n_pools],
        last: vec![0; n],
        freq: vec![0; n],
        ger: vec![0; n],
        pin: vec![0; n],
        marca: vec![0; n],
        stamp_marca: 0,
        clock: 0,
        usos,
        cur: vec![0; n],
    };
    let mut r = Relatorio {
        por_camada: vec![[Metricas::default(), Metricas::default()]; n_camadas],
        bytes_por_classe: vec![0; n_cls],
        misses_por_classe: vec![0; n_cls],
        acessos_por_classe: vec![0; n_cls],
        pico_por_classe: vec![0; n_cls],
        residencia_final_por_classe: vec![0; n_cls],
        ..Default::default()
    };
    let mut cls_bytes = vec![0u64; n_cls];
    let mut tot_bytes = 0u64;
    let mut tot_itens = 0u64;
    for (b, l) in lotes.iter().enumerate() {
        let fase = l.fase as usize;
        if r.bytes_por_passo.len() <= l.passo {
            r.bytes_por_passo.resize(l.passo + 1, 0);
            r.por_passo.resize(l.passo + 1, Metricas::default());
        }
        let hit0: Vec<bool> = l.itens.iter().map(|&it| m.res[it as usize]).collect();
        // acertos primeiro: ficam em uso
        for (k, &it) in l.itens.iter().enumerate() {
            if hit0[k] {
                let i = it as usize;
                m.clock += 1;
                m.freq[i] += 1;
                m.last[i] = m.clock;
                m.ger[i] = l.geracao;
                m.pin[i] = b + 1;
            }
        }
        let mut mt = Metricas::default();
        let mut bytes_faltas = 0u64;
        let mut eventos: Vec<Evento> = Vec::new();
        // ordem de processamento: acertos primeiro; entre as faltas, a ordem do lote, exceto no MIN, que admite primeiro o item de uso mais próximo
        let mut ordem: Vec<usize> = (0..l.itens.len()).collect();
        if cfg.politica == Politica::Belady {
            let itens = &l.itens;
            let hits = &hit0;
            // ordenação por comparação (precisa do estado mutável do motor): acertos primeiro, depois uso futuro mais próximo, depois o id
            ordem.sort_by(|&x, &y| match (hits[x], hits[y]) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (true, true) => x.cmp(&y),
                (false, false) => m.cmp_futuro(itens[x] as usize, itens[y] as usize, b).then(itens[x].cmp(&itens[y])),
            });
        }
        for k in ordem {
            let it = l.itens[k];
            let i = it as usize;
            let c = cat.classe(i);
            mt.acessos += 1;
            r.acessos_por_classe[c] += 1;
            if hit0[k] {
                mt.hits += 1;
                if cfg.registrar_eventos {
                    eventos.push(Evento { lote: b, item: it, hit: true, admitido: false, despejados: Vec::new() });
                }
                continue;
            }
            let sz = cat.tamanho(i);
            mt.misses += 1;
            mt.bytes_transferidos += sz;
            bytes_faltas += sz;
            r.misses_por_classe[c] += 1;
            r.bytes_por_classe[c] += sz;
            // tentativa de admissão
            let p = m.pool_de[i];
            let mut vitimas: Vec<u32> = Vec::new();
            let mut ok = sz <= m.cap[p];
            if ok && cfg.politica == Politica::SemDespejoNoPrefill && l.fase == Fase::Prefill && m.usado[p] + sz > m.cap[p] {
                ok = false;
            }
            if ok {
                m.stamp_marca += 1;
                let mut liberado = 0u64;
                while m.usado[p] - liberado + sz > m.cap[p] {
                    match m.escolher(p, b, l.geracao) {
                        Some(v) => {
                            m.marca[v as usize] = m.stamp_marca;
                            liberado += cat.tamanho(v as usize);
                            vitimas.push(v);
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && cfg.politica == Politica::Belady {
                    if let Some(&ultima) = vitimas.last() {
                        if !m.cmp_futuro(i, ultima as usize, b).is_lt() {
                            ok = false;
                        }
                    }
                }
            }
            if ok {
                for &v in &vitimas {
                    let cv = cat.classe(v as usize);
                    cls_bytes[cv] -= cat.tamanho(v as usize);
                    tot_bytes -= cat.tamanho(v as usize);
                    tot_itens -= 1;
                    m.remover(v);
                    mt.despejos += 1;
                }
                m.clock += 1;
                m.inserir(it);
                m.freq[i] = 1;
                m.last[i] = m.clock;
                m.ger[i] = l.geracao;
                m.pin[i] = b + 1;
                cls_bytes[c] += sz;
                tot_bytes += sz;
                tot_itens += 1;
                r.pico_por_classe[c] = r.pico_por_classe[c].max(cls_bytes[c]);
                r.pico_residencia_bytes = r.pico_residencia_bytes.max(tot_bytes);
                r.pico_residencia_itens = r.pico_residencia_itens.max(tot_itens);
            } else {
                mt.bypass += 1;
                vitimas.clear();
            }
            if cfg.registrar_eventos {
                eventos.push(Evento { lote: b, item: it, hit: false, admitido: ok, despejados: vitimas });
            }
        }
        if bytes_faltas > 0 {
            mt.ondas = bytes_faltas.div_ceil(cfg.staging_bytes);
            r.pico_staging_bytes = r.pico_staging_bytes.max(bytes_faltas.min(cfg.staging_bytes));
            r.max_ondas_lote = r.max_ondas_lote.max(mt.ondas);
        }
        r.bytes_por_passo[l.passo] += mt.bytes_transferidos;
        r.por_passo[l.passo].soma(&mt);
        r.por_fase[fase].soma(&mt);
        r.por_camada[l.camada][fase].soma(&mt);
        r.total.soma(&mt);
        r.eventos.extend(eventos);
    }
    r.residencia_final_por_classe = cls_bytes;
    Ok(r)
}

// ---------------------------------------------------------------------------------------------------------------------
// Inventário (manifesto de tensores do GGUF)
// ---------------------------------------------------------------------------------------------------------------------

/// Fatia contígua de UM expert num tensor `ffn_*_exps` de uma camada.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fatia {
    pub camada: usize,
    pub tensor: String,
    pub bytes_por_expert: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Inventario {
    pub n_camadas: usize,
    pub n_experts: usize,
    pub fatias: Vec<Fatia>,
    /// Tensores não-experts de cada camada (atenção, GDN, normas, roteador, shared expert).
    pub denso_por_camada: Vec<u64>,
    pub output_bytes: u64,
    pub output_norm_bytes: u64,
    pub embedding_bytes: u64,
    pub outros_bytes: u64,
    pub camadas_atencao: Vec<usize>,
    pub camadas_lineares: Vec<usize>,
    /// `k_out + v_out` (elementos de K e V por token e por camada de atenção).
    pub kv_elems_por_token_camada: u64,
    /// Bytes de blocos com índice >= `n_camadas` (a camada MTP), ignorados.
    pub mtp_bytes_ignorados: u64,
}

const EXPERTS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

impl Inventario {
    /// Lê o manifesto TSV (`nome tipo dims offset bytes`, com cabeçalho). Só os blocos `0..n_camadas` entram no modelo.
    pub fn de_tsv(texto: &str, n_camadas: usize) -> Result<Inventario, String> {
        let mut inv = Inventario { n_camadas, denso_por_camada: vec![0; n_camadas], ..Default::default() };
        let (mut k_out, mut v_out) = (None::<u64>, None::<u64>);
        let mut n_exp: Option<usize> = None;
        for (ln, linha) in texto.lines().enumerate() {
            if ln == 0 || linha.trim().is_empty() {
                continue;
            }
            let c: Vec<&str> = linha.split('\t').collect();
            if c.len() != 5 {
                return Err(format!("manifesto linha {}: esperava 5 colunas, achei {}", ln + 1, c.len()));
            }
            let dims: Vec<u64> = c[2].split('x').map(|d| d.parse::<u64>().map_err(|e| format!("linha {}: dims '{}': {e}", ln + 1, c[2]))).collect::<Result<_, _>>()?;
            let bytes: u64 = c[4].parse().map_err(|e| format!("linha {}: bytes '{}': {e}", ln + 1, c[4]))?;
            let nome = c[0];
            let Some(resto) = nome.strip_prefix("blk.") else {
                match nome {
                    "output.weight" => inv.output_bytes += bytes,
                    "output_norm.weight" => inv.output_norm_bytes += bytes,
                    "token_embd.weight" => inv.embedding_bytes += bytes,
                    _ => inv.outros_bytes += bytes,
                }
                continue;
            };
            let (idx, tensor) = resto.split_once('.').ok_or_else(|| format!("linha {}: nome '{nome}' sem tensor", ln + 1))?;
            let il: usize = idx.parse().map_err(|e| format!("linha {}: camada '{idx}': {e}", ln + 1))?;
            if il >= n_camadas {
                inv.mtp_bytes_ignorados += bytes;
                continue;
            }
            if EXPERTS.contains(&tensor) {
                let ne = *dims.last().ok_or("dims vazias")? as usize;
                if ne == 0 || bytes % ne as u64 != 0 {
                    return Err(format!("linha {}: {nome}: {bytes} bytes não divide em {ne} experts", ln + 1));
                }
                if *n_exp.get_or_insert(ne) != ne {
                    return Err(format!("linha {}: {nome}: {ne} experts, diferente de {:?}", ln + 1, n_exp));
                }
                inv.fatias.push(Fatia { camada: il, tensor: tensor.to_string(), bytes_por_expert: bytes / ne as u64 });
                continue;
            }
            inv.denso_por_camada[il] += bytes;
            let saida = |dims: &[u64]| dims.get(1).copied().ok_or_else(|| format!("linha {}: {nome}: dims sem saída", ln + 1));
            match tensor {
                "attn_k.weight" => {
                    let s = saida(&dims)?;
                    if *k_out.get_or_insert(s) != s {
                        return Err(format!("{nome}: K de saída {s} diferente de {k_out:?}"));
                    }
                    inv.camadas_atencao.push(il);
                }
                "attn_v.weight" => {
                    let s = saida(&dims)?;
                    if *v_out.get_or_insert(s) != s {
                        return Err(format!("{nome}: V de saída {s} diferente de {v_out:?}"));
                    }
                }
                "ssm_a" => inv.camadas_lineares.push(il),
                _ => {}
            }
        }
        inv.n_experts = n_exp.ok_or("manifesto sem tensores de experts")?;
        for il in 0..n_camadas {
            for t in EXPERTS {
                let q = inv.fatias.iter().filter(|f| f.camada == il && f.tensor == t).count();
                if q != 1 {
                    return Err(format!("camada {il}: tensor {t} aparece {q} vezes (esperava 1)"));
                }
            }
        }
        inv.kv_elems_por_token_camada = k_out.unwrap_or(0) + v_out.unwrap_or(0);
        Ok(inv)
    }

    pub fn ler_manifesto(caminho: &Path, n_camadas: usize) -> Result<Inventario, String> {
        let t = std::fs::read_to_string(caminho).map_err(|e| format!("{}: {e}", caminho.display()))?;
        Inventario::de_tsv(&t, n_camadas)
    }

    /// Bytes de um expert inteiro (gate + up + down) da camada.
    pub fn bytes_expert(&self, camada: usize) -> u64 {
        self.fatias.iter().filter(|f| f.camada == camada).map(|f| f.bytes_por_expert).sum()
    }

    /// Soma de todos os tensores de experts das camadas do modelo.
    pub fn bytes_experts_total(&self) -> u64 {
        self.fatias.iter().map(|f| f.bytes_por_expert * self.n_experts as u64).sum()
    }

    /// Itens (camada, expert): id = `camada * n_experts + expert`; classe = posição do tamanho entre os tamanhos distintos.
    pub fn catalogo(&self) -> Result<Catalogo, String> {
        let mut tamanhos: Vec<u64> = (0..self.n_camadas).map(|l| self.bytes_expert(l)).collect();
        let mut distintos = tamanhos.clone();
        distintos.sort_unstable();
        distintos.dedup();
        let mut tam = Vec::with_capacity(self.n_camadas * self.n_experts);
        let mut cls = Vec::with_capacity(self.n_camadas * self.n_experts);
        for t in tamanhos.drain(..) {
            let c = distintos.iter().position(|&d| d == t).ok_or("classe inexistente")?;
            for _ in 0..self.n_experts {
                tam.push(t);
                cls.push(c);
            }
        }
        Catalogo::novo(tam, cls)
    }
}

/// Parâmetros declarados (não medidos) do orçamento de VRAM.
#[derive(Clone, Debug)]
pub struct ParamsVram {
    pub vram_total: u64,
    /// Reserva para contexto CUDA, ativações e workspace do cuBLAS.
    pub reserva: u64,
    pub ctx_tokens: u64,
    pub bytes_por_elem_kv: u64,
    pub embedding_na_gpu: bool,
    /// Área de pouso na VRAM para o bypass/falta em voo: o item que não é admitido ainda precisa estar na GPU para o kernel usá-lo.
    /// Padrão conservador do G3a: igual ao staging (cobre uma onda de faltas); o termo fica na VRAM, não na CPU.
    pub area_pouso: u64,
    /// Estado GDN + conv por camada linear (F32).
    pub estado_gdn_por_camada: u64,
}

#[derive(Clone, Debug)]
pub struct PlanoVram {
    pub denso: u64,
    pub lm_head: u64,
    pub embedding: u64,
    pub kv: u64,
    pub estado_gdn: u64,
    pub reserva: u64,
    pub area_pouso: u64,
    pub residente_total: u64,
    /// O que sobra para o cache de experts (0 se nem o residente cabe).
    pub sobra_para_cache: u64,
}

pub fn plano_vram(inv: &Inventario, p: &ParamsVram) -> PlanoVram {
    let denso: u64 = inv.denso_por_camada.iter().sum::<u64>() + inv.outros_bytes;
    let lm_head = inv.output_bytes + inv.output_norm_bytes;
    let embedding = if p.embedding_na_gpu { inv.embedding_bytes } else { 0 };
    let kv = inv.camadas_atencao.len() as u64 * p.ctx_tokens * inv.kv_elems_por_token_camada * p.bytes_por_elem_kv;
    let estado_gdn = inv.camadas_lineares.len() as u64 * p.estado_gdn_por_camada;
    let residente_total = denso + lm_head + embedding + kv + estado_gdn + p.reserva + p.area_pouso;
    PlanoVram { denso, lm_head, embedding, kv, estado_gdn, reserva: p.reserva, area_pouso: p.area_pouso, residente_total, sobra_para_cache: p.vram_total.saturating_sub(residente_total) }
}

// ---------------------------------------------------------------------------------------------------------------------
// Traço de roteamento
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct CamadaTraco {
    pub k: usize,
    pub n_tokens: usize,
    /// `ids[t * k + j]`.
    pub ids: Vec<u16>,
}

#[derive(Clone, Debug)]
pub struct Traco {
    pub n_camadas: usize,
    pub n_experts: usize,
    /// `passos[p][camada]`; o passo 0 é o prefill.
    pub passos: Vec<Vec<CamadaTraco>>,
}

/// Como o prefill vira lotes: `None` = o prompt inteiro de uma vez (um lote por camada); `Some(n)` = chunks de n tokens (ubatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regime {
    pub prefill_chunk: Option<usize>,
}

fn le_topk(dir: &Path, nome: &str, n_experts: usize) -> Result<CamadaTraco, String> {
    let shape = std::fs::read_to_string(dir.join(format!("{nome}.shape"))).map_err(|e| format!("{nome}.shape: {e}"))?;
    let campo = |k: &str| -> Result<&str, String> { shape.split_whitespace().find_map(|t| t.strip_prefix(k)).ok_or_else(|| format!("{nome}: campo {k} ausente")) };
    let nums = |s: &str| -> Result<Vec<usize>, String> { s.split(',').map(|v| v.parse::<usize>().map_err(|e| format!("{nome}: {e}"))).collect() };
    let ne = nums(campo("ne=")?)?;
    let nb = nums(campo("nb=")?)?;
    if campo("type=")? != "i32" || ne.len() != 4 || nb.len() != 4 || ne[2] != 1 || ne[3] != 1 || ne[0] == 0 {
        return Err(format!("{nome}: descritor inesperado ({})", shape.trim()));
    }
    let raw = std::fs::read(dir.join(format!("{nome}.raw"))).map_err(|e| format!("{nome}.raw: {e}"))?;
    let mut ids = Vec::with_capacity(ne[0] * ne[1]);
    for t in 0..ne[1] {
        for j in 0..ne[0] {
            let o = j * nb[0] + t * nb[1];
            let b: [u8; 4] = raw.get(o..o + 4).and_then(|s| s.try_into().ok()).ok_or_else(|| format!("{nome}: leitura fora do arquivo"))?;
            let v = i32::from_le_bytes(b);
            if v < 0 || v as usize >= n_experts {
                return Err(format!("{nome}: expert {v} fora de 0..{n_experts}"));
            }
            ids.push(v as u16);
        }
    }
    Ok(CamadaTraco { k: ne[0], n_tokens: ne[1], ids })
}

impl Traco {
    /// Lê `s<passo>-ffn_moe_topk-<camada>` de um dump do G-1 (passos consecutivos a partir de 0, enquanto existirem).
    pub fn de_dump(dir: &Path, n_camadas: usize, n_experts: usize) -> Result<Traco, String> {
        let mut passos = Vec::new();
        let mut p = 0;
        while dir.join(format!("s{p}-ffn_moe_topk-0.shape")).exists() {
            let mut cs = Vec::with_capacity(n_camadas);
            for l in 0..n_camadas {
                cs.push(le_topk(dir, &format!("s{p}-ffn_moe_topk-{l}"), n_experts)?);
            }
            passos.push(cs);
            p += 1;
        }
        if passos.is_empty() {
            return Err(format!("{}: nenhum passo s0-ffn_moe_topk-0 encontrado", dir.display()));
        }
        Ok(Traco { n_camadas, n_experts, passos })
    }

    /// Tokens do prefill (o maior entre as camadas: a última camada do passo 0 só guarda o último token).
    pub fn tokens_prefill(&self) -> usize {
        self.passos.first().map_or(0, |cs| cs.iter().map(|c| c.n_tokens).max().unwrap_or(0))
    }

    /// Tokens de decode (um por passo depois do 0, por camada 0).
    pub fn tokens_decode(&self) -> usize {
        self.passos.iter().skip(1).map(|cs| cs.first().map_or(0, |c| c.n_tokens)).sum()
    }

    pub fn lotes(&self, regime: Regime) -> Result<Vec<Lote>, String> {
        let mut out = Vec::new();
        let mut geracao = 0u64;
        let n_pref = self.tokens_prefill();
        let chunk = regime.prefill_chunk.unwrap_or(n_pref.max(1));
        if chunk == 0 {
            return Err("chunk de prefill zero".into());
        }
        let ne = self.n_experts;
        let monta = |camada: usize, c: &CamadaTraco, t0: usize, t1: usize| -> Vec<u32> {
            let mut cont = vec![0u32; ne];
            for t in t0..t1 {
                for &e in &c.ids[t * c.k..(t + 1) * c.k] {
                    cont[e as usize] += 1;
                }
            }
            let mut v: Vec<(u32, usize)> = cont.iter().enumerate().filter(|(_, &q)| q > 0).map(|(e, &q)| (q, e)).collect();
            v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            v.into_iter().map(|(_, e)| (camada * ne + e) as u32).collect()
        };
        for (p, cs) in self.passos.iter().enumerate() {
            if p == 0 {
                let mut lo = 0;
                while lo < n_pref {
                    let hi = (lo + chunk).min(n_pref);
                    for (l, c) in cs.iter().enumerate() {
                        if c.n_tokens > n_pref {
                            return Err(format!("camada {l}: {} tokens, mais que o prefill ({n_pref})", c.n_tokens));
                        }
                        let off = n_pref - c.n_tokens;
                        let (a, b) = (lo.max(off), hi);
                        if b <= a {
                            continue;
                        }
                        let itens = monta(l, c, a - off, b - off);
                        out.push(Lote { fase: Fase::Prefill, passo: 0, geracao, camada: l, itens, tokens: b - a });
                    }
                    geracao += 1;
                    lo = hi;
                }
            } else {
                let nt = cs.first().map_or(0, |c| c.n_tokens);
                if cs.iter().any(|c| c.n_tokens != nt) {
                    return Err(format!("passo {p}: camadas com números de tokens diferentes"));
                }
                for t in 0..nt {
                    for (l, c) in cs.iter().enumerate() {
                        out.push(Lote { fase: Fase::Decode, passo: p, geracao, camada: l, itens: monta(l, c, t, t + 1), tokens: 1 });
                    }
                    geracao += 1;
                }
            }
        }
        Ok(out)
    }

    /// Fração média dos experts de um token de decode que já estavam no token anterior (mesma camada), por camada: o passo 1 compara
    /// com o último token do prefill. Devolve `None` por camada se não há passo de decode.
    pub fn sobreposicao_consecutiva(&self) -> Vec<Option<f64>> {
        (0..self.n_camadas)
            .map(|l| {
                let mut ant: Option<Vec<u16>> = self.passos.first().and_then(|cs| {
                    let c = &cs[l];
                    (c.n_tokens > 0).then(|| c.ids[(c.n_tokens - 1) * c.k..c.n_tokens * c.k].to_vec())
                });
                let (mut soma, mut n) = (0.0, 0usize);
                for cs in self.passos.iter().skip(1) {
                    let c = &cs[l];
                    for t in 0..c.n_tokens {
                        let atual = &c.ids[t * c.k..(t + 1) * c.k];
                        if let Some(a) = &ant {
                            soma += atual.iter().filter(|e| a.contains(e)).count() as f64 / c.k as f64;
                            n += 1;
                        }
                        ant = Some(atual.to_vec());
                    }
                }
                (n > 0).then(|| soma / n as f64)
            })
            .collect()
    }
}

/// Itens distintos acessados e o total de bytes deles: a quantidade de faltas compulsórias (cache infinito).
pub fn compulsorios(cat: &Catalogo, lotes: &[Lote]) -> (u64, u64) {
    let mut vistos: BTreeMap<u32, ()> = BTreeMap::new();
    for l in lotes {
        for &it in &l.itens {
            vistos.insert(it, ());
        }
    }
    (vistos.len() as u64, vistos.keys().map(|&i| cat.tamanho(i as usize)).sum())
}
