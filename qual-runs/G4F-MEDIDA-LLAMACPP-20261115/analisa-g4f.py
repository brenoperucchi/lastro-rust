#!/usr/bin/env python3
"""G4f: apoio da medida do llama.cpp (criterio: CRITERIO.md ao lado). Roda com `python3 -I`.
  pedido  IDS_TXT SAIDA_JSON      escreve o corpo do POST /completion com os ids de `prompt_ids:` (n_predict 16, ignore_eos true)
  linha   --resp R --ids I --serie S --perfil P --seq N --descartado 0|1 --wall-ms M --http C --vram V [--n-prompt N]   imprime uma linha TSV
  resumo  TSV PERFIL S1=N,S3=N,S2=N   MEDIDO ou SEM PROVA por serie; estatistica so de serie completa
  autoteste                       testes sinteticos, sem GPU
"""
import json, statistics, sys

N_PREDICT = 16
COLS = ["serie", "perfil", "seq", "descartado", "estado", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
        "prefill_tok_s", "decode_tok_s", "ms_por_passo", "wall_ms", "http", "vram_mib", "ids5", "srv_predicted_per_second", "srv_predicted_per_token_ms"]


def le_ids(caminho):
    ids, argmax = None, []
    for l in open(caminho, encoding="utf-8").read().splitlines():
        p = l.split()
        if l.startswith("prompt_ids:"):
            ids = [int(x) for x in p[1:]]
        elif l.startswith("step ") and "argmax" in p:
            argmax.append(int(p[p.index("argmax") + 1]))
    if not ids or not all(isinstance(i, int) for i in ids):
        raise ValueError("sem prompt_ids")
    return ids, argmax


def corpo(ids):
    return {"prompt": ids, "n_predict": N_PREDICT, "temperature": 0, "top_k": 1, "seed": 0, "cache_prompt": False,
            "return_tokens": True, "ignore_eos": True, "stream": False}


def linha(resp, ids_txt, serie, perfil, seq, descartado, wall_ms, http, vram, n_prompt):
    estado, pn, pms, gn, gms, pf, dc, mpt, i5, sps, spt = "OK", "", "", "", "", "", "", "", "-", "", ""
    try:
        ids, argmax = le_ids(ids_txt)
        esperado = n_prompt if n_prompt else len(ids)
        if str(http) != "200":
            raise ValueError("http " + str(http))
        d = json.load(open(resp, encoding="utf-8"))
        t = d["timings"]
        pn, pms, gn, gms = int(t["prompt_n"]), float(t["prompt_ms"]), int(t["predicted_n"]), float(t["predicted_ms"])
        if pn != esperado:
            raise ValueError("prompt_n %d != %d" % (pn, esperado))
        if gn != N_PREDICT:
            raise ValueError("predicted_n %d != %d" % (gn, N_PREDICT))
        if not (pms > 0 and gms > 0):
            raise ValueError("tempo nao positivo")
        pf, dc, mpt = pn / (pms / 1000.0), (gn - 1) / (gms / 1000.0), gms / (gn - 1)  # 15 passos: o 1o token vem do prefill
        sps, spt = t.get("predicted_per_second", ""), t.get("predicted_per_token_ms", "")
        tok = d.get("tokens")
        i5 = "-" if not isinstance(tok, list) or len(argmax) < 5 else ("IGUAL" if tok[:5] == argmax[:5] else "DIVERGE")
    except Exception as e:  # qualquer falha do pedido vira SEM PROVA do pedido
        estado = "SEM_PROVA:" + str(e).replace("\t", " ").replace("\n", " ")[:80]
    f = lambda x, n: "" if x == "" else ("%.*f" % (n, x))
    return "\t".join(map(str, [serie, perfil, seq, descartado, estado, pn, f(pms, 2), gn, f(gms, 2), f(pf, 3), f(dc, 3), f(mpt, 3),
                               wall_ms, http, vram, i5, sps if sps == "" else "%.3f" % float(sps), spt if spt == "" else "%.3f" % float(spt)]))


ORDEM = ["S1", "S3", "S2"]


def resumo(tsv, perfil, ns):
    """ns = {serie: N de medidos}. Uma serie e MEDIDO so se tem os pedidos seq 0..N (0 = descartado), cada um uma vez e todos OK;
    senao SEM PROVA (sem linhas, interrompida ou com pedido invalido). Estatistica so de serie completa; parcial fica so no TSV bruto."""
    linhas = [l.split("\t") for l in open(tsv, encoding="utf-8").read().splitlines()[1:] if l.strip()]
    rows = [dict(zip(COLS, r)) for r in linhas]
    out = ["serie\tperfil\tveredito\tmedidos\tprefill_mediana\tprefill_min\tprefill_max\tdecode_mediana\tdecode_min\tdecode_max\tprimeira_medida_prefill\tids5\tmotivo"]
    for s in ORDEM:
        n = ns[s]
        g = [x for x in rows if x["serie"] == s and x["perfil"] == perfil]
        seqs = sorted(int(x["seq"]) for x in g)
        if not g:
            out.append("%s\t%s\tSEM PROVA\t0\t-\t-\t-\t-\t-\t-\t-\t-\tsem linhas" % (s, perfil)); continue
        ruins = [x for x in g if x["estado"] != "OK"]
        if seqs != list(range(0, n + 1)) or ruins:
            motivo = "pedido invalido" if ruins else "interrompida (%d de %d pedidos)" % (len(g), n + 1)
            out.append("%s\t%s\tSEM PROVA\t0\t-\t-\t-\t-\t-\t-\t-\t-\t%s" % (s, perfil, motivo)); continue
        ok = sorted((x for x in g if x["descartado"] == "0"), key=lambda x: int(x["seq"]))
        pf, dc = [float(x["prefill_tok_s"]) for x in ok], [float(x["decode_tok_s"]) for x in ok]
        out.append("%s\t%s\tMEDIDO\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%s\t-" % (
            s, perfil, len(ok), statistics.median(pf), min(pf), max(pf), statistics.median(dc), min(dc), max(dc), pf[0],
            ",".join(sorted(set(x["ids5"] for x in ok)))))
    return "\n".join(out)


def autoteste():
    import os, tempfile
    with tempfile.TemporaryDirectory() as t:
        ids = os.path.join(t, "ids.txt")
        open(ids, "w").write("prompt_ids: 1 2 3\nstep 0 argmax 7 top1 1 top2 0 margin 1\n" + "".join("step %d argmax %d top1 1 top2 0 margin 1\n" % (i, 7 + i) for i in range(1, 5)))
        assert le_ids(ids) == ([1, 2, 3], [7, 8, 9, 10, 11])
        c = corpo([1, 2, 3]); assert c["n_predict"] == 16 and c["ignore_eos"] is True and c["cache_prompt"] is False
        r = os.path.join(t, "r.json")
        json.dump({"timings": {"prompt_n": 3, "prompt_ms": 100.0, "predicted_n": 16, "predicted_ms": 750.0, "predicted_per_second": 20.0, "predicted_per_token_ms": 50.0}, "tokens": [7, 8, 9, 10, 11] + [0] * 11}, open(r, "w"))
        a = linha(r, ids, "S1", "base", 1, 0, 900, 200, 5000, 0).split("\t")
        assert a[4] == "OK" and a[9] == "30.000" and a[10] == "20.000" and a[11] == "50.000" and a[15] == "IGUAL" and a[16] == "20.000" and a[17] == "50.000", a
        ruim = os.path.join(t, "ruim.txt"); open(ruim, "w").write("sem ids\n")
        assert linha(r, ruim, "S1", "base", 1, 0, 1, 200, 1, 0).split("\t")[4].startswith("SEM_PROVA:"), "ids sem prompt_ids"
        json.dump({"timings": {"prompt_n": 4, "prompt_ms": 100.0, "predicted_n": 16, "predicted_ms": 800.0}}, open(r, "w"))
        assert linha(r, ids, "S1", "base", 2, 0, 1, 200, 1, 0).split("\t")[4].startswith("SEM_PROVA:prompt_n")
        assert linha(r, ids, "S1", "base", 2, 0, 1, 500, 1, 0).split("\t")[4].startswith("SEM_PROVA:http")
        json.dump({"timings": {"prompt_n": 3, "prompt_ms": 100.0, "predicted_n": 16, "predicted_ms": 800.0}, "tokens": [1] * 16}, open(r, "w"))
        assert linha(r, ids, "S3", "base", 3, 0, 1, 200, 1, 0).split("\t")[15] == "DIVERGE"
        tsv = os.path.join(t, "m.tsv")
        def tab(rows):
            open(tsv, "w").write("\t".join(COLS) + "\n" + "\n".join(rows) + ("\n" if rows else ""))
        bom = lambda s, i, p="p3": linha(r, ids, s, p, i, 1 if i == 0 else 0, 1, 200, 1, 0)
        ruim_l = lambda s, i, p="p3": linha(r, ids, s, p, i, 0, 1, 500, 1, 0)
        ns = {"S1": 3, "S3": 3, "S2": 2}
        completa = [bom("S1", i) for i in range(4)] + [bom("S3", i) for i in range(4)]
        V = lambda: {x.split("\t")[0]: x.split("\t") for x in resumo(tsv, "p3", ns).splitlines()[1:]}
        tab(completa + [bom("S2", i) for i in range(3)]); v = V()  # S2/p3: descarte + 2 validos
        assert v["S2"][2] == "MEDIDO" and v["S2"][3] == "2" and v["S2"][4] == "30.000" and v["S1"][2] == "MEDIDO", v
        tab(completa + [bom("S2", 0), bom("S2", 1), ruim_l("S2", 2)]); v = V()  # 1 valido + 1 invalido
        assert v["S2"][2] == "SEM PROVA" and v["S2"][12] == "pedido invalido" and v["S1"][2] == "MEDIDO" and v["S3"][2] == "MEDIDO", v
        tab(completa + [bom("S2", 0), bom("S2", 1)]); v = V()  # 1 valido + ausente
        assert v["S2"][2] == "SEM PROVA" and v["S2"][12].startswith("interrompida") and v["S1"][2] == "MEDIDO", v
        tab(completa); v = V()  # nenhuma linha da S2
        assert v["S2"][2] == "SEM PROVA" and v["S2"][12] == "sem linhas" and v["S3"][2] == "MEDIDO", v
        tab([bom("S1", 0), bom("S1", 1)]); assert V()["S1"][2] == "SEM PROVA"  # S1 parcial nao entra
    print("autoteste OK")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["autoteste"]:
        autoteste()
    elif a[:1] == ["pedido"] and len(a) == 3:
        json.dump(corpo(le_ids(a[1])[0]), open(a[2], "w"))
    elif a[:1] == ["resumo"] and len(a) == 4:  # resumo TSV PERFIL S1=5,S3=5,S2=5
        print(resumo(a[1], a[2], {k: int(v) for k, v in (p.split("=") for p in a[3].split(","))}))
    elif a[:1] == ["cabecalho"]:
        print("\t".join(COLS))
    elif a[:1] == ["linha"]:
        k = dict(zip(a[1::2], a[2::2]))
        print(linha(k["--resp"], k["--ids"], k["--serie"], k["--perfil"], k["--seq"], k["--descartado"], k["--wall-ms"], k["--http"],
                    k["--vram"], int(k.get("--n-prompt", 0))))
    else:
        sys.exit(__doc__)
