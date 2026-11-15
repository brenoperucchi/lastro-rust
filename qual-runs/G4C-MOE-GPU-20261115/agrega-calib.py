#!/usr/bin/env python3
"""Agrega a calibracao bruta do G4c (calib-bruta/calib-p1.tsv e calib-p2.tsv, gerada em CPU por
`g4c_gera_referencia_cpu`) no arquivo lido pelo teste da janela: maximo sobre p1 e p2, por (camada, op, referencia).
So p1 e p2 entram; qualquer outro caso (p3, p4) e recusado. As linhas `info` (contagem de tokens em que o CPU e o dump escolheram
conjuntos de experts diferentes) sao SOMADAS e so informam; nenhum limite as usa.
Uso: agrega-calib.py <pasta-calib-bruta> <saida.tsv>"""
import csv, sys, os

OPS = {("probs", "f64"), ("probs_abs", "f64"), ("moe_out", "f64"), ("shexp_gated", "f64"), ("ffn_out", "f64"),
       ("shexp_gated", "dump"), ("ffn_out", "dump"), ("tokens_conjunto_diferente_do_dump", "info")}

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
    ops = {(k[1], k[2]) for k in m}
    if camadas != list(range(40)) or ops != OPS or len(m) != 40 * len(OPS):
        sys.exit(f"esperado 40 camadas x {len(OPS)} (op, referencia) = {40 * len(OPS)} chaves; achei {len(camadas)} camadas, {len(ops)} ops, {len(m)} chaves")
    with open(saida, "w") as out:
        out.write("camada\top\treferencia\tl2_rel_max\n")
        for (il, op, ref), v in sorted(m.items()):
            out.write(f"{il}\t{op}\t{ref}\t{v:.10e}\n")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
