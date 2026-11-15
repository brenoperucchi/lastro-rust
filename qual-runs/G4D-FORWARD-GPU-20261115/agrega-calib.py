#!/usr/bin/env python3
"""Agrega a calibracao bruta do G4d1 (calib-bruta/calib-p1.tsv e calib-p2.tsv, gerada em CPU por
`g4d1_gera_referencia_cpu`) no arquivo lido pelo teste da janela: maximo sobre p1 e p2, por (camada, op, referencia).
So p1 e p2 entram; qualquer outro caso (p3, p4) e recusado. As linhas `info` (contagem de tokens em que o CPU e o dump escolheram
conjuntos de experts diferentes) sao SOMADAS e so informam; nenhum limite as usa.
Cada camada tem exatamente 8 chaves: as 6 comuns (attn_residual f64 e dump, l_out f64 e dump, probs_abs f64, info) mais, nas camadas GDN
(30), conv e ssm contra f64 e, nas de atencao (3, 7, ..., 39), k_cache e v_cache contra f64.
Uso: agrega-calib.py <pasta-calib-bruta> <saida.tsv>"""
import csv, sys, os

COMUNS = {("attn_residual", "f64"), ("attn_residual", "dump"), ("l_out", "f64"), ("l_out", "dump"), ("probs_abs", "f64"),
          ("tokens_conjunto_diferente_do_dump", "info")}
GDN = {("conv", "f64"), ("ssm", "f64")}
ATN = {("k_cache", "f64"), ("v_cache", "f64")}

def esperado(il):
    return COMUNS | (ATN if (il + 1) % 4 == 0 else GDN)

def main(pasta, saida):
    m = {}
    arquivos = sorted(f for f in os.listdir(pasta) if f.startswith("calib-") and f.endswith(".tsv"))
    if arquivos != ["calib-p1.tsv", "calib-p2.tsv"]:
        sys.exit(f"esperado exatamente calib-p1.tsv e calib-p2.tsv, achei {arquivos}")
    for f in arquivos:
        with open(os.path.join(pasta, f)) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["caso"] not in ("p1", "p2"):
                    sys.exit(f"caso {r['caso']} nao pode entrar na calibracao")
                k = (int(r["camada"]), r["op"], r["referencia"])
                v = float(r["l2_rel_max"])
                if not (v == v and v != float("inf")):
                    sys.exit(f"valor nao finito em {f}: {k}")
                if k[1:] == ("tokens_conjunto_diferente_do_dump", "info"):
                    m[k] = m.get(k, 0.0) + v
                else:
                    m[k] = max(m.get(k, 0.0), v)
    camadas = sorted({k[0] for k in m})
    if camadas != list(range(40)):
        sys.exit(f"esperado 40 camadas, achei {len(camadas)}")
    for il in range(40):
        achado = {(k[1], k[2]) for k in m if k[0] == il}
        if achado != esperado(il):
            sys.exit(f"camada {il}: chaves {sorted(achado)} diferentes das esperadas {sorted(esperado(il))}")
    if len(m) != 40 * 8:
        sys.exit(f"esperado {40 * 8} chaves, achei {len(m)}")
    with open(saida, "w") as out:
        out.write("camada\top\treferencia\tl2_rel_max\n")
        for (il, op, ref), v in sorted(m.items()):
            out.write(f"{il}\t{op}\t{ref}\t{v:.10e}\n")

if __name__ == "__main__":
    if len(sys.argv) != 2 + 1:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
