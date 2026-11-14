#!/usr/bin/env python3
"""Gera rust/moe-rt/src/tokenizador/tabelas_llamacpp.rs a partir de $LLAMA_SRC/src/unicode-data.cpp.

As classes \\p{L}, \\p{M}, \\p{N} e \\s do pre-tokenizador qwen35 do llama.cpp NAO vem do std do Rust nem da biblioteca `tokenizers`:
vem das tabelas do proprio llama.cpp (unicode_ranges_flags e unicode_set_whitespace), de versao de Unicode propria. Este script
copia essas tabelas, fundindo faixas vizinhas com a mesma classe. Uso: LLAMA_SRC=<arvore> python3 gera_tabelas_llamacpp.py <saida.rs>
"""
import hashlib, os, re, sys

fonte = os.path.join(os.environ["LLAMA_SRC"], "src", "unicode-data.cpp")
txt = open(fonte, encoding="utf-8").read()
sha = hashlib.sha256(open(fonte, "rb").read()).hexdigest()

def bloco(nome):
    m = re.search(nome + r".*?= \{(.*?)\n\};", txt, re.S)
    return m.group(1)

faixas = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", bloco("unicode_ranges_flags"))]
ws = {int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]+)", bloco("unicode_set_whitespace"))}
mapa_min = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", bloco("unicode_map_lowercase"))]
assert faixas[0][0] == 0 and faixas[-1] == (0x110000, 0)
assert all(f != 0 for _, f in faixas[:-1]), "flags zero fora do sentinela"

L, M, N, W = 1, 2, 4, 8
def classe(flags):
    c = 0
    if flags & 0x04: c |= L
    if flags & 0x10: c |= M
    if flags & 0x02: c |= N
    return c

# classe por ponto de codigo, em faixas [ini, fim)
base = []
for (ini, f), (fim, _) in zip(faixas, faixas[1:]):
    base.append((ini, fim, classe(f)))
pontos_ws = sorted(ws)
# aplica o bit de espaco em branco sobre as faixas
saida = []
def empurra(ini, fim, c):
    if ini >= fim: return
    if saida and saida[-1][2] == c and saida[-1][1] == ini:
        saida[-1] = (saida[-1][0], fim, c)
    else:
        saida.append((ini, fim, c))
for ini, fim, c in base:
    cur = ini
    for p in pontos_ws:
        if ini <= p < fim:
            empurra(cur, p, c)
            empurra(p, p + 1, c | W)
            cur = p + 1
    empurra(cur, fim, c)

# \p{L} e \p{M} e \p{N} nao se sobrepoem com \s; confere
assert all(not (c & W and c & (L | M | N)) for _, _, c in saida)
n_l = sum(f - i for i, f, c in saida if c & L); n_m = sum(f - i for i, f, c in saida if c & M)
n_n = sum(f - i for i, f, c in saida if c & N); n_w = sum(f - i for i, f, c in saida if c & W)

# tolower que cai em ASCII a-z (so isso importa para as contracoes 's 't 're 've 'm 'll 'd)
min_ascii = [(a, b) for a, b in mapa_min if b < 128 and a >= 128]

with open(sys.argv[1], "w") as o:
    o.write("// GERADO por qual-runs/G5-TOKENIZADOR-20261114/gera_tabelas_llamacpp.py; nao editar a mao.\n")
    o.write(f"// Fonte: src/unicode-data.cpp do llama.cpp (sha256 {sha}).\n")
    o.write(f"// pontos \\p{{L}}: {n_l}; \\p{{M}}: {n_m}; \\p{{N}}: {n_n}; \\s: {n_w}.\n")
    o.write("// Bits da classe: 1 = L, 2 = M, 4 = N, 8 = espaco em branco. Faixa [inicio, proximo inicio); classe 0 = qualquer outra coisa\n")
    o.write("// definida (pontuacao, simbolo, controle, indefinido), que o pre-tokenizador trata como `flags != 0`.\n\n")
    o.write("pub(super) const LETRA: u8 = 1;\npub(super) const MARCA: u8 = 2;\npub(super) const NUMERO: u8 = 4;\npub(super) const ESPACO: u8 = 8;\n\n")
    o.write("/// Pontos de codigo acima de U+10FFFF nao existem em `char`; a ultima faixa vai ate U+10FFFF.\n")
    o.write("pub(super) static CLASSES: &[(u32, u8)] = &[\n")
    linha = []
    for ini, fim, c in saida:
        linha.append(f"(0x{ini:X}, {c})")
        if len(linha) == 8:
            o.write("    " + ", ".join(linha) + ",\n"); linha = []
    if linha: o.write("    " + ", ".join(linha) + ",\n")
    o.write("];\n\n")
    o.write("/// Origem ASCII do `unicode_tolower` para cpts nao ASCII (ex.: U+212A KELVIN vira 'k').\n")
    o.write("pub(super) static MINUSCULA_PARA_ASCII: &[(u32, u32)] = &[" + ", ".join(f"(0x{a:X}, 0x{b:X})" for a, b in min_ascii) + "];\n")
print(len(saida), "faixas;", n_l, n_m, n_n, n_w, "min_ascii", min_ascii)
