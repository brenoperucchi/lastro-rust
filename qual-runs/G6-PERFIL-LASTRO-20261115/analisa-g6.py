#!/usr/bin/env python3
"""Analisador das tabelas do G6 (so biblioteca padrao; rodar com `python3 -I`). Criterio: CRITERIO.md ao lado.
Uso: analisa-g6.py resumo <prefixo>   (le <prefixo>.fases.tsv, .lotes.tsv e .resumo.tsv; imprime tabelas por modo, por componente e o overhead)
     analisa-g6.py autoteste
Nao decide nada: so soma, mediana e razao. As conclusoes (e o que NAO se conclui) estao no CRITERIO.md e no relatorio."""
import sys, csv, statistics, io, collections

SUB_PEDIR = ("cache_memcpy", "cache_h2d", "cache_espera", "cache_sync")


def le(caminho):
    with open(caminho, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def mediana(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def por_pedido(resumo):
    """{pedido: {chave: valor}} + metadados {pedido: (modo, descartado)}."""
    d, meta = collections.defaultdict(dict), {}
    for r in resumo:
        p = int(r["pedido"])
        if p == 0:
            continue
        d[p][r["chave"]] = r["valor"]
        meta[p] = (r["modo"], r["descartado"] == "1")
    return d, meta


def tabela_pedidos(d, meta):
    out = ["pedido modo descartado prefill_tok_s decode_tok_s pedido_s hits misses bypass bytes_miss_GB faltas_maiores"]
    for p in sorted(d):
        k = d[p]
        out.append(" ".join(str(x) for x in (p, meta[p][0], int(meta[p][1]), k.get("prefill_tok_s"), k.get("decode_tok_s"), k.get("pedido_s"), k.get("cache_hits"), k.get("cache_misses"), k.get("cache_bypass"),
                                              "%.2f" % (float(k.get("cache_bytes_transferidos", 0)) / 1e9), k.get("faltas_maiores"))))
    return out


def overhead(d, meta):
    """Razao mediana(parede)/mediana(desligado) e mediana(eventos)/mediana(desligado) para os tempos de parede do pedido, so de pedidos NAO descartados."""
    out = []
    for chave in ("prefill_resto_s", "decode_s", "pedido_s"):
        por = collections.defaultdict(list)
        for p, k in d.items():
            if not meta[p][1]:
                por[meta[p][0]].append(num(k.get(chave)))
        base = mediana(por.get("desligado", []))
        for m in ("parede", "eventos"):
            x = mediana(por.get(m, []))
            out.append("%s %s: desligado=%s %s=%s razao=%s (n desligado=%d, n %s=%d)" % (
                chave, m, "n/d" if base is None else "%.3f" % base, m, "n/d" if x is None else "%.3f" % x,
                "n/d" if not base or x is None else "%.3f" % (x / base), len(por.get("desligado", [])), m, len(por.get(m, []))))
    return out


def componentes(fases, modo, fase, pedidos_validos):
    """Soma por (componente, operacao) sobre as camadas, mediana entre os pedidos escolhidos. Devolve (linhas, token_ms, excl_ms)."""
    por = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0]))  # pedido -> (comp,op) -> [soma_ms, n, ker_ms, lanc_ms, ker_n]
    for r in fases:
        p = int(r["pedido"])
        if p not in pedidos_validos or r["modo"] != modo or r["fase"] != fase:
            continue
        a = por[p][(r["componente"], r["operacao"])]
        a[0] += float(r["soma_ms"]); a[1] += float(r["n"])
        if r["ker_ms"] != "NA":
            a[2] += float(r["ker_ms"]); a[3] += float(r["lanc_ms"]); a[4] += float(r["ker_n"])
    chaves = sorted({k for p in por.values() for k in p})
    linhas, token, excl = [], [], []
    for p in por:
        t = por[p].get(("outro", "token"))
        token.append(t[0] if t else 0.0)
        pedir = por[p].get(("cache", "cache_pedir"), [0.0] * 5)[0]
        subs = sum(por[p].get(("cache", s), [0.0] * 5)[0] for s in SUB_PEDIR)
        excl.append(sum(v[0] for (c, o), v in por[p].items() if o not in ("token", "camada", "cache_pedir")) + max(pedir - subs, 0.0))
    tok = mediana(token) or 0.0
    for k in chaves:
        if k[1] in ("token", "camada"):
            continue
        s = mediana([por[p][k][0] if k in por[p] else 0.0 for p in por])
        n = mediana([por[p][k][1] if k in por[p] else 0.0 for p in por])
        ker = mediana([por[p][k][2] if k in por[p] else 0.0 for p in por])
        linhas.append((k[0], k[1], s, n, ker, (100.0 * s / tok) if tok else None))
    linhas.sort(key=lambda x: -(x[2] or 0))
    return linhas, tok, mediana(excl) or 0.0


def grupos(fases, d, meta, fase, bruto=False):
    """R3: G1 copia de experts (cache_pedir), G2 execucao de kernel (n de kernels do modo parede x (ker_ms - lanc_ms)/ker_n do modo eventos, com piso 0),
    G3 lancamento, espera e copias pequenas (operacoes esperadas de GPU - G2), G4 CPU marcada, G5 nao atribuido. Devolve None se faltar parede ou
    eventos, ou se algum pedido de eventos tiver falhas."""
    par = {p for p in d if meta[p] == ("parede", False)}
    eve = {p for p in d if meta[p] == ("eventos", False)}
    if not par or not eve or any(d[p].get("eventos_falhas", "0") != "0" for p in eve):
        return None
    def soma(peds, modo, ops, comps=None):
        por = collections.defaultdict(float)
        for r in fases:
            p = int(r["pedido"])
            if p in peds and r["modo"] == modo and r["fase"] == fase and r["operacao"] in ops and (comps is None or r["componente"] in comps):
                por[p] += float(r["soma_ms"])
        return mediana(list(por.values())) or 0.0
    token = soma(par, "parede", ("token",)); pedir = soma(par, "parede", ("cache_pedir",))
    gpu = soma(par, "parede", ("kernel", "aloca", "sobe", "baixa", "sync")); cpu = soma(par, "parede", ("cpu",))
    n_par = mediana([sum(float(r["n"]) for r in fases if int(r["pedido"]) == p and r["modo"] == "parede" and r["fase"] == fase and r["operacao"] == "kernel") for p in par]) or 0.0
    ker, est, kn = 0.0, 0.0, 0.0
    for r in fases:
        if int(r["pedido"]) in eve and r["fase"] == fase and r["operacao"] == "kernel" and r["ker_ms"] != "NA":
            ker += float(r["ker_ms"]); est += float(r["est_ms"]); kn += float(r["ker_n"])
    if kn <= 0:
        return None
    g2 = n_par * (ker if bruto else est) / kn  # est = soma por AMOSTRA de max(ker - lanc, 0) (acumulada no Rust)
    g1, g3, g4 = pedir, max(gpu - g2, 0.0), cpu
    g5 = max(token - g1 - gpu - g4, 0.0)
    # R2: o nao atribuido da fase em modo parede, pela MESMA definicao de exclusivo de `componentes`
    _, tok_c, excl_c = componentes(fases, "parede", fase, par)
    frac = ((tok_c - excl_c) / tok_c) if tok_c else None
    return {"r2_frac": frac, "G1_copia_de_experts": g1, "G2_execucao_de_kernel": g2, "G3_lancamento_espera_copias_pequenas": g3, "G4_cpu_marcada": g4, "G5_nao_atribuido": g5, "token_ms": token}


def dominante(g):
    """R3: 40% do token e 1,5x o segundo; senao 'distribuido'."""
    if not g or not g["token_ms"]:
        return "n/d"
    if g["r2_frac"] is None or g["r2_frac"] > 0.15 + 1e-12:
        return "decomposicao incompleta; dominancia nao determinada"
    v = sorted(((x, k) for k, x in g.items() if k not in ("token_ms", "r2_frac")), reverse=True)
    if v[0][0] >= 0.4 * g["token_ms"] and v[0][0] >= 1.5 * v[1][0]:
        return v[0][1]
    return "distribuido"


def resumo(prefixo):
    r = le(prefixo + ".resumo.tsv"); fases = le(prefixo + ".fases.tsv")
    d, meta = por_pedido(r)
    print("== pedidos"); print("\n".join(tabela_pedidos(d, meta)))
    print("== overhead da sonda (so pedidos nao descartados; a razao inclui a deriva do cache entre pedidos, ver CRITERIO)"); print("\n".join(overhead(d, meta)))
    for fase in ("prefill_resto", "decode"):
        for rot, br in (("G2 estimado (ker-lanc)", False), ("G2 bruto (ker, limite superior)", True)):
            g = grupos(fases, d, meta, fase, br)
            print("== R3 (%s, %s): %s" % (fase, rot, "n/d (falta parede ou eventos, ou eventos invalidos)" if g is None else " ".join("%s=%s" % (k, "n/d" if v is None else ("%.3f" % v if k == "r2_frac" else "%.1f" % v)) for k, v in g.items())))
            print("   dominante: %s" % dominante(g))
    for modo in ("parede", "eventos"):
        ped = {p for p in d if meta[p] == (modo, False)}
        if not ped:
            continue
        for fase in ("prefill_resto", "decode"):
            linhas, tok, excl = componentes(fases, modo, fase, ped)
            print("== %s / %s: token_total=%.1f ms (mediana de %d pedido(s)); soma das parcelas exclusivas=%.1f ms; nao atribuido=%s" % (
                modo, fase, tok, len(ped), excl, "n/d" if not tok else "%.1f%%" % (100.0 * (tok - excl) / tok)))
            print("componente operacao soma_ms n ker_ms(b-a, inclui host) %token")
            for c, o, s, n, ker, pc in linhas[:20]:
                print("%s %s %.1f %d %s %s" % (c, o, s, n, ("%.1f" % ker) if modo == "eventos" and o == "kernel" else "NA", "n/d" if pc is None else "%.1f" % pc))


def autoteste():
    cab = "perfil\tpedido\tmodo\tdescartado\tfase\tcamada\tcomponente\toperacao\tinclusivo\tn\tsoma_ms\tmax_ms\tprimeiro_ms\tlentas\tker_ms\tlanc_ms\test_ms\tker_n\n"
    def f(p, m, comp, op, ms, n=1, ker="NA", fase="decode", desc=0, lanc="NA", kn="NA", est="NA"):
        return "p2\t%d\t%s\t%d\t%s\t0\t%s\t%s\t0\t%d\t%.3f\t%.3f\t0\t0\t%s\t%s\t%s\t%s\n" % (p, m, desc, fase, comp, op, n, ms, ms, ker, lanc, est, kn)
    linhas = cab + f(2, "parede", "outro", "token", 100.0) + f(2, "parede", "experts", "kernel", 40.0, 8) + f(2, "parede", "cache", "cache_pedir", 30.0) + f(2, "parede", "cache", "cache_memcpy", 10.0) + f(2, "parede", "cache", "cache_sync", 5.0)
    linhas += f(2, "parede", "outro", "cpu", 5.0) + f(3, "parede", "outro", "token", 120.0) + f(3, "parede", "experts", "kernel", 50.0, 8) + f(1, "desligado", "outro", "token", 999.0, desc=1)
    p = io.StringIO(linhas); fases = list(csv.DictReader(p, delimiter="\t"))
    lin, tok, excl = componentes(fases, "parede", "decode", {2, 3})
    assert tok == 110.0, tok  # mediana de 100 e 120
    # pedido 2: excl = 40 + 10 + 5 + 5 + (30 - 15) = 75 ; pedido 3: excl = 50 ; mediana 62.5
    assert abs(excl - 62.5) < 1e-9, excl
    assert lin[0][0] == "experts" and lin[0][1] == "kernel", lin
    assert num("NA") is None and num("1.5") == 1.5
    assert mediana([1.0, 3.0, None]) == 2.0 and mediana([]) is None
    d = {1: {"pedido_s": "10.0"}, 2: {"pedido_s": "10.5"}, 3: {"pedido_s": "12"}, 4: {"pedido_s": "10"}}
    meta = {1: ("desligado", True), 2: ("parede", False), 3: ("eventos", False), 4: ("desligado", False)}
    o = overhead(d, meta)
    assert any("pedido_s parede" in x and "razao=1.050" in x for x in o), o
    assert any("pedido_s eventos" in x and "razao=1.200" in x for x in o), o
    # R3: parede (pedido 2): token 100, pedir 30, kernel wall 40 (n=8), cpu 5 -> G5 = 100-30-40-5 = 25; eventos (pedido 3): b-a 1.0, lanc 0.4 por kernel -> g2 = 8*0.6 = 4.8
    t = cab + f(2, "parede", "outro", "token", 100.0) + f(2, "parede", "cache", "cache_pedir", 30.0) + f(2, "parede", "experts", "kernel", 40.0, 8) + f(2, "parede", "outro", "cpu", 5.0)
    t += f(3, "eventos", "experts", "kernel", 60.0, 8, ker="8.000", lanc="3.200", est="4.800", kn="8")
    fs = list(csv.DictReader(io.StringIO(t), delimiter="\t"))
    dd = {2: {}, 3: {"eventos_falhas": "0"}}; mm = {2: ("parede", False), 3: ("eventos", False)}
    g = grupos(fs, dd, mm, "decode")
    assert abs(g["G2_execucao_de_kernel"] - 4.8) < 1e-9 and abs(g["G3_lancamento_espera_copias_pequenas"] - 35.2) < 1e-9 and abs(g["G5_nao_atribuido"] - 25.0) < 1e-9, g
    assert dominante(g).startswith("decomposicao incompleta"), dominante(g)  # aqui o nao atribuido e 25%: R2 falha
    # piso por AMOSTRA: (ker, lanc) = (1, 2) e (3, 1) na mesma celula: est = 0 + 2 = 2 (nao max(4 - 3, 0) = 1); com n_par = 2 kernels, G2 = 2 * 2 / 2 = 2
    t2 = cab + f(2, "parede", "outro", "token", 100.0) + f(2, "parede", "experts", "kernel", 40.0, 2) + f(3, "eventos", "experts", "kernel", 9.0, 2, ker="4.000", lanc="3.000", est="2.000", kn="2")
    g2 = grupos(list(csv.DictReader(io.StringIO(t2), delimiter="\t")), dd, mm, "decode")
    assert abs(g2["G2_execucao_de_kernel"] - 2.0) < 1e-9, g2
    # R2: nao atribuido exatamente 15% pode classificar; acima de 15% nao classifica em nenhum extremo
    def cenario(tok, kern):
        tt = cab + f(2, "parede", "outro", "token", tok) + f(2, "parede", "experts", "kernel", kern, 8) + f(3, "eventos", "experts", "kernel", 60.0, 8, ker="8.000", lanc="3.200", est="4.800", kn="8")
        fs2 = list(csv.DictReader(io.StringIO(tt), delimiter="\t"))
        return [dominante(grupos(fs2, dd, mm, "decode", br)) for br in (False, True)]
    assert all(x == "G3_lancamento_espera_copias_pequenas" for x in cenario(100.0, 85.0)), cenario(100.0, 85.0)   # 15% nao atribuido
    assert all(x.startswith("decomposicao incompleta") for x in cenario(100.0, 84.0)), cenario(100.0, 84.0)      # 16%
    dd[3]["eventos_falhas"] = "2"
    assert grupos(fs, dd, mm, "decode") is None  # evento com falha invalida o G2: nunca vira zero
    print("autoteste ok")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        autoteste()
    elif len(sys.argv) == 3 and sys.argv[1] == "resumo":
        resumo(sys.argv[2])
    else:
        print(__doc__); sys.exit(2)
