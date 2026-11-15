#!/usr/bin/env python3
"""Agrega a calibracao bruta do G4d2 (calib-bruta/calib-p1.tsv e calib-p2.tsv, gerada em CPU por `g4d2_gera_referencia_cpu`) no arquivo lido pelo teste
da janela: maximo sobre p1 e p2, por (camada, op, referencia). So p1 e p2 entram; qualquer outro caso (p3, p4) e recusado. As chaves `info` (contagens
de ids de experts e de argmax em que o CPU e o dump divergem) e `dump_info` (afastamento por camada do CPU contra o dump) so INFORMAM; nenhum limite as usa.
As chaves `info` sao SOMADAS, as demais tomam o maximo. Camada -1 = operador global.
Chaves por camada (40 camadas x 4): l_out/f64, l_out/dump_info, probs_abs/f64, ids_cpu_dump_diferentes/info. Globais (8): embedding/dump,
result_norm/f64, result_norm/dump, logits/f64, logits/dump, logit_abs/f64, logit_abs/dump, argmax_cpu_dump_diferente/info. Total 168.
Uso: agrega-calib.py <pasta-calib-bruta> <saida.tsv>"""
import csv, sys, os

POR_CAMADA = {("l_out", "f64"), ("l_out", "dump_info"), ("probs_abs", "f64"), ("ids_cpu_dump_diferentes", "info")}
GLOBAIS = {("embedding", "dump"), ("result_norm", "f64"), ("result_norm", "dump"), ("logits", "f64"), ("logits", "dump"),
           ("logit_abs", "f64"), ("logit_abs", "dump"), ("argmax_cpu_dump_diferente", "info")}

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
                if k[2] == "info":
                    m[k] = m.get(k, 0.0) + v
                else:
                    m[k] = max(m.get(k, 0.0), v)
    camadas = sorted({k[0] for k in m})
    if camadas != [-1] + list(range(40)):
        sys.exit(f"esperado a camada -1 e as camadas 0 a 39, achei {camadas}")
    for il in camadas:
        achado = {(k[1], k[2]) for k in m if k[0] == il}
        esp = GLOBAIS if il == -1 else POR_CAMADA
        if achado != esp:
            sys.exit(f"camada {il}: chaves {sorted(achado)} diferentes das esperadas {sorted(esp)}")
    if len(m) != 40 * 4 + 8:
        sys.exit(f"esperado {40 * 4 + 8} chaves, achei {len(m)}")
    with open(saida, "w") as out:
        out.write("camada\top\treferencia\tl2_rel_max\n")
        for (il, op, ref), v in sorted(m.items()):
            out.write(f"{il}\t{op}\t{ref}\t{v:.10e}\n")

if __name__ == "__main__":
    if len(sys.argv) != 2 + 1:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
