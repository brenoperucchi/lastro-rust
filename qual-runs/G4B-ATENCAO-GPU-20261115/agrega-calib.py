#!/usr/bin/env python3
"""Agrega a calibracao bruta do G4b (calib-bruta/calib-p1.tsv e calib-p2.tsv, gerada em CPU por
`g4b_gera_referencia_cpu`) no arquivo lido pelo teste da janela: maximo sobre p1 e p2, por (camada, op, referencia).
So p1 e p2 entram; qualquer outro caso (p3, p4) e recusado. Uso: agrega-calib.py <pasta-calib-bruta> <saida.tsv>"""
import csv, sys, os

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
                m[k] = max(m.get(k, 0.0), v)
    camadas = sorted({k[0] for k in m})
    ops = sorted({(k[1], k[2]) for k in m})
    if camadas != [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] or len(ops) != 12 or len(m) != 120:
        sys.exit(f"esperado 10 camadas de atencao x 12 (op, referencia) = 120 chaves; achei {len(camadas)} camadas, {len(ops)} ops, {len(m)} chaves")
    with open(saida, "w") as out:
        out.write("camada\top\treferencia\tl2_rel_max\n")
        for (il, op, ref), v in sorted(m.items()):
            out.write(f"{il}\t{op}\t{ref}\t{v:.10e}\n")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
