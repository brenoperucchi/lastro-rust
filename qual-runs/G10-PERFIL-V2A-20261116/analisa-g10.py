#!/usr/bin/env python3
"""Analisador das tabelas do G10 (so biblioteca padrao; rodar com `python3 -I`). Criterio: CRITERIO.md ao lado.
Uso: analisa-g10.py resumo <prefixo>   (le <prefixo>.fases.tsv, .lotes.tsv e .resumo.tsv; imprime tabelas por modo, por componente e o overhead; herdado da G6)
     analisa-g10.py compara <pasta-g6> <pasta-g10> <BASE-G6.sha256>   (G10: valida a evidencia, compara por fase v1(G6) com v2a(G10), R1 a R3, novo dominante e RECOMENDACAO)
     analisa-g10.py autoteste
Nao decide nada: so soma, mediana e razao. As conclusoes (e o que NAO se conclui) estao no CRITERIO.md e no relatorio."""
import sys, csv, statistics, io, collections, hashlib, os

# Cortes da RECOMENDACAO (CRITERIO.md secao 5): escolhidos pelo autor, declarados contestaveis; so decidem uma recomendacao, nunca um fato medido.
CORTE_COPIA = 0.30   # G1 (copia de experts, inclusive esperas do cache) >= 30% do passo => B
CORTE_LANC = 0.30    # G3 (lancamento, espera e copias pequenas) >= 30% do passo => A
CORTE_KER = 0.40     # G2 (execucao de kernel, estimada) >= 40% do passo => C
R1_MAX = 1.05
CASOS = (('base', 'prefill_resto'), ('base', 'decode'), ('p3', 'prefill_resto'), ('p3', 'decode'))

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


def le_chave_valor(caminho):
    """validade-g10.txt: primeira linha 'G10-VALIDADE v1', ultima 'FIM-VALIDADE', chave=valor no meio. None se ausente ou malformado."""
    try:
        linhas = open(caminho).read().splitlines()
    except OSError:
        return None
    if not linhas or linhas[0] != "G10-VALIDADE v1" or linhas[-1] != "FIM-VALIDADE":
        return None
    kv = {}
    for l in linhas[1:-1]:
        if "=" not in l:
            return None
        k, v = l.split("=", 1)
        kv[k] = v
    return kv


def sha_arquivo(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def perfil_valido(pasta, perfil):
    """(ok, motivo): a evidencia de validade da MESMA execucao diz VALIDO para o perfil, a chave e v2a e os hashes batem com as tabelas lidas."""
    kv = le_chave_valor(os.path.join(pasta, "validade-g10.txt"))
    if kv is None:
        return False, "validade-g10.txt ausente ou malformada"
    if kv.get("chave") != "v2a":
        return False, "chave registrada na validade nao e v2a"
    if kv.get("veredito_" + perfil) != "VALIDO":
        return False, "veredito do perfil %s e '%s', nao VALIDO" % (perfil, kv.get("veredito_" + perfil, "ausente"))
    for t in ("fases", "lotes", "resumo"):
        cam = os.path.join(pasta, "perfil-%s.%s.tsv" % (perfil, t))
        if not os.path.isfile(cam):
            return False, "tabela %s ausente" % t
        if kv.get("%s_%s_sha256" % (perfil, t)) != sha_arquivo(cam):
            return False, "hash da tabela %s nao confere com a validade" % t
    return True, "ok"


def referencia_g6_ok(pasta, arquivo_sha):
    """As seis tabelas da G6 lidas tem de ser as congeladas em BASE-G6.sha256 (formato sha256sum, nomes relativos a pasta). (ok, motivo)."""
    try:
        linhas = [l for l in open(arquivo_sha).read().splitlines() if l.strip()]
    except OSError:
        return False, "BASE-G6.sha256 ausente"
    nomes = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in linhas if "  " in l}
    esperados = {"perfil-%s.%s.tsv" % (p, t) for p in ("base", "p3") for t in ("fases", "lotes", "resumo")}
    if set(nomes) != esperados:
        return False, "BASE-G6.sha256 nao lista exatamente as seis tabelas"
    for n, h in nomes.items():
        cam = os.path.join(pasta, n)
        if not os.path.isfile(cam) or sha_arquivo(cam) != h:
            return False, "tabela da G6 %s ausente ou diferente da congelada" % n
    return True, "ok"


def ntokens(fases, peds, fase):
    """Mediana, entre os pedidos, do numero de chamadas do modelo na fase (linha ('outro','token'), campo n)."""
    v = []
    for p in peds:
        v.append(sum(float(r["n"]) for r in fases if int(r["pedido"]) == p and r["fase"] == fase and r["componente"] == "outro" and r["operacao"] == "token" and r["modo"] == "parede"))
    return mediana(v) or 0.0


def caso(prefixo, fase):
    """Numeros do caso (perfil, fase) em ms POR TOKEN (parede, pedidos nao descartados, mediana). None se faltar parede ou eventos validos."""
    r = le(prefixo + ".resumo.tsv"); fases = le(prefixo + ".fases.tsv")
    d, meta = por_pedido(r)
    par = {p for p in d if meta[p] == ("parede", False)}
    nt = ntokens(fases, par, fase)
    ge, gb = grupos(fases, d, meta, fase, False), grupos(fases, d, meta, fase, True)
    if not par or nt <= 0 or ge is None or gb is None:
        return None
    lin, tok, excl = componentes(fases, "parede", fase, par)
    return {"n_tok": nt, "tok_ms": ge["token_ms"] / nt, "comp": {(c, o): s / nt for c, o, s, n, ker, pc in lin}, "ge": ge, "gb": gb, "d": d, "meta": meta}


def leitura(ge, gb):
    """Dominante pela regra da G6 com os dois extremos de G2: G2 so com a estimativa, G3 so com o G2 bruto, os demais se os dois extremos concordam."""
    de, db = dominante(ge), dominante(gb)
    if de.startswith("G2"):
        return de
    if db.startswith("G3"):
        return db
    if de == db and de.startswith("G"):
        return de
    if de.startswith("decomposicao") or db.startswith("decomposicao"):
        return "decomposicao incompleta; dominancia nao determinada"
    if de == "distribuido" and db == "distribuido":
        return "distribuido"
    return "nao separado entre os extremos de G2"


def rotulo_dominante(x):
    return "novo dominante = " + x if x.startswith("G") else "sem dominante (%s)" % x


def recomenda(g):
    """RECOMENDACAO (nao e fato medido) por um extremo de G2: entre os grupos que passam o corte (G1 30% => B, G3 30% => A, G2 40% => C) escolhe o de maior parcela.
    R2 falhou (nao atribuido > 15%) => nenhuma recomendacao."""
    if not g or not g["token_ms"]:
        return "n/d"
    if g["r2_frac"] is None or g["r2_frac"] > 0.15 + 1e-12:
        return "sem recomendacao (decomposicao incompleta)"
    t = g["token_ms"]
    cand = [(g["G1_copia_de_experts"] / t, "B", CORTE_COPIA), (g["G3_lancamento_espera_copias_pequenas"] / t, "A", CORTE_LANC), (g["G2_execucao_de_kernel"] / t, "C", CORTE_KER)]
    ok = [(p, l) for p, l, c in cand if p >= c - 1e-12]
    if not ok:
        return "sem recomendacao (distribuido: nenhum corte atingido)"
    return max(ok)[1]


def recomendacao(ge, gb):
    a, b = recomenda(ge), recomenda(gb)
    return a if a == b else "sem recomendacao (os dois extremos de G2 discordam: %s contra %s)" % (a, b)


def r1_linhas(d, meta):
    """R1 na G10: parede/desligado de decode_s e prefill_resto_s <= 1,05. Devolve (todas_ok, linhas)."""
    ok, out = True, []
    for chave in ("decode_s", "prefill_resto_s"):
        por = collections.defaultdict(list)
        for p, k in d.items():
            if not meta[p][1]:
                por[meta[p][0]].append(num(k.get(chave)))
        b, x = mediana(por.get("desligado", [])), mediana(por.get("parede", []))
        if not b or x is None:
            ok = False; out.append("R1 %s: n/d" % chave); continue
        raz = x / b
        passa = raz <= R1_MAX + 1e-12
        ok = ok and passa
        out.append("R1 %s: parede/desligado = %.3f (%s)" % (chave, raz, "ok" if passa else "FALHOU: os tempos absolutos por componente valem so como proporcoes"))
    return ok, out


def compara(pasta_g6, pasta_g10, base_sha):
    okb, mb = referencia_g6_ok(pasta_g6, base_sha)
    print("== referencia G6 (tabelas congeladas): %s" % ("ok" if okb else "SEM PROVA: " + mb))
    resultados = {}
    for perfil in ("base", "p3"):
        ok, motivo = perfil_valido(pasta_g10, perfil)
        print("== validade G10 %s: %s" % (perfil, "VALIDO (veredito e hashes conferem)" if ok else "SEM PROVA: " + motivo))
        if not (ok and okb):
            for fase in ("prefill_resto", "decode"):
                print("CASO %s/%s: SEM PROVA (sem comparacao, sem dominante, sem recomendacao)" % (perfil, fase))
            continue
        pg6, pg10 = os.path.join(pasta_g6, "perfil-" + perfil), os.path.join(pasta_g10, "perfil-" + perfil)
        for fase in ("prefill_resto", "decode"):
            a, b = caso(pg6, fase), caso(pg10, fase)
            if a is None or b is None:
                print("CASO %s/%s: SEM PROVA (falta parede ou eventos validos em um dos lados)" % (perfil, fase)); continue
            r1ok, r1 = r1_linhas(b["d"], b["meta"])
            print("== CASO %s/%s: ms por token (mediana dos pedidos de parede nao descartados)" % (perfil, fase))
            print("passo total: v1(G6) %.2f ms  v2a(G10) %.2f ms  razao G6/G10 = %.3f" % (a["tok_ms"], b["tok_ms"], a["tok_ms"] / b["tok_ms"] if b["tok_ms"] else float("nan")))
            for l in r1:
                print(l)
            print("grupo (G2 estimado) | G6 ms | G6 %% | G10 ms | G10 %% | delta ms")
            for k in ("G1_copia_de_experts", "G2_execucao_de_kernel", "G3_lancamento_espera_copias_pequenas", "G4_cpu_marcada", "G5_nao_atribuido"):
                x, y = a["ge"][k] / a["n_tok"], b["ge"][k] / b["n_tok"]
                print("%s | %.2f | %.1f | %.2f | %.1f | %+.2f" % (k, x, 100 * x / a["tok_ms"], y, 100 * y / b["tok_ms"], y - x))
            print("R2 (nao atribuido, parede): G6 %.1f%%  G10 %.1f%%" % (100 * a["ge"]["r2_frac"], 100 * b["ge"]["r2_frac"]))
            ordem6 = {k: i + 1 for i, k in enumerate(sorted(a["comp"], key=lambda k: -a["comp"][k]))}
            print("nova ordem (G10) | componente.operacao | G6 ms | G10 ms | delta ms | G10 %% do passo | posicao G6")
            for i, k in enumerate(sorted(b["comp"], key=lambda k: -b["comp"][k])[:15]):
                x, y = a["comp"].get(k, 0.0), b["comp"][k]
                print("%d | %s.%s%s | %.2f | %.2f | %+.2f | %.1f | %s" % (i + 1, k[0], k[1], "*" if k[1] == "cache_pedir" else "", x, y, y - x, 100 * y / b["tok_ms"], ordem6.get(k, "-")))
            print("(* cache_pedir e inclusivo: ja contem cache_memcpy, cache_h2d, espera e cache_sync; nao somar)")
            l6, l10 = leitura(a["ge"], a["gb"]), leitura(b["ge"], b["gb"])
            print("referencia G6: %s" % (("dominante = " + l6) if l6.startswith("G") else "sem dominante (%s)" % l6))
            print("CASO %s/%s: %s" % (perfil, fase, rotulo_dominante(l10)))
            rec = recomendacao(b["ge"], b["gb"])
            print("RECOMENDACAO %s/%s: %s" % (perfil, fase, rec))
            resultados[(perfil, fase)] = rec
    g = resultados.get(("base", "decode"))
    print("RECOMENDACAO GERAL (caso base/decode, o passo de 39 ms da G9): %s" % (g if g else "SEM PROVA"))
    print("A = menos lancamentos e esperas por token (prefill em lote; fusao e menos sync no decode); B = copia de experts e politica de cache; C = kernels (inclui gemv de experts). So recomendacao; cortes contestaveis.")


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
    autoteste_g10()
    print("autoteste ok")


def autoteste_g10():
    import tempfile, contextlib
    # --- recomendacao: cortes exatos, maior parcela, R2, extremos discordantes ---
    def gg(g1, g2, g3, g4=0.0, r2=0.0, tok=100.0):
        return {"r2_frac": r2, "G1_copia_de_experts": g1, "G2_execucao_de_kernel": g2, "G3_lancamento_espera_copias_pequenas": g3, "G4_cpu_marcada": g4, "G5_nao_atribuido": 0.0, "token_ms": tok}
    assert recomenda(gg(30.0, 10.0, 10.0)) == "B"
    assert recomenda(gg(29.9, 39.9, 29.9)).startswith("sem recomendacao (distribuido")
    assert recomenda(gg(10.0, 10.0, 30.0)) == "A"
    assert recomenda(gg(10.0, 40.0, 10.0)) == "C"
    assert recomenda(gg(35.0, 45.0, 5.0)) == "C" and recomenda(gg(32.0, 41.0, 31.0)) == "C" and recomenda(gg(36.0, 40.0, 10.0)) == "C"
    assert recomenda(gg(40.0, 41.0, 5.0)) == "C" and recomenda(gg(50.0, 40.0, 5.0)) == "B"   # empate de cortes: maior parcela
    assert recomenda(gg(50.0, 10.0, 10.0, r2=0.1501)).startswith("sem recomendacao (decomposicao incompleta")
    assert recomenda(gg(50.0, 10.0, 10.0, r2=0.15)) == "B"
    assert recomenda(None) == "n/d"
    assert recomendacao(gg(10.0, 50.0, 10.0), gg(10.0, 10.0, 50.0)).startswith("sem recomendacao (os dois extremos")
    assert recomendacao(gg(10.0, 50.0, 10.0), gg(10.0, 60.0, 10.0)) == "C"
    # --- leitura dos dois extremos de G2 ---
    assert leitura(gg(5.0, 60.0, 20.0), gg(5.0, 70.0, 10.0)) == "G2_execucao_de_kernel"
    assert leitura(gg(5.0, 10.0, 70.0), gg(5.0, 20.0, 60.0)) == "G3_lancamento_espera_copias_pequenas"
    assert leitura(gg(5.0, 10.0, 45.0), gg(5.0, 30.0, 25.0)).startswith("nao separado")   # G3 so domina com a estimativa
    assert leitura(gg(60.0, 10.0, 10.0), gg(60.0, 12.0, 8.0)) == "G1_copia_de_experts"
    assert leitura(gg(30.0, 30.0, 30.0), gg(30.0, 30.0, 30.0)) == "distribuido"
    assert leitura(gg(60.0, 10.0, 10.0, r2=0.2), gg(60.0, 12.0, 8.0, r2=0.2)).startswith("decomposicao incompleta")
    assert rotulo_dominante("G2_execucao_de_kernel") == "novo dominante = G2_execucao_de_kernel" and rotulo_dominante("distribuido") == "sem dominante (distribuido)"
    # --- evidencia: validade, hashes e referencia da G6 em disco ---
    cab = "perfil\tpedido\tmodo\tdescartado\tfase\tcamada\tcomponente\toperacao\tinclusivo\tn\tsoma_ms\tmax_ms\tprimeiro_ms\tlentas\tker_ms\tlanc_ms\test_ms\tker_n\n"
    def fx(pasta, perfil, tok, ker, pedir, est_ms, cpu=10.0):
        """Fixture com 10 tokens por fase: parede (pedido 2), eventos (3), desligado (1 descartado, 4); 100 lancamentos de kernel por fase."""
        os.makedirs(pasta, exist_ok=True)
        pref = os.path.join(pasta, "perfil-" + perfil)
        def row(p, m, fase, comp, op, ms, n, desc=0, ker_ms="NA", lanc="NA", est="NA", kn="NA"):
            return "%s\t%d\t%s\t%d\t%s\t0\t%s\t%s\t0\t%d\t%.3f\t%.3f\t0\t0\t%s\t%s\t%s\t%s\n" % (perfil, p, m, desc, fase, comp, op, n, ms, ms, ker_ms, lanc, est, kn)
        t = cab
        for fase in ("prefill_resto", "decode"):
            t += row(2, "parede", fase, "outro", "token", tok, 10) + row(2, "parede", fase, "experts", "kernel", ker, 100) + row(2, "parede", fase, "cache", "cache_pedir", pedir, 10) + row(2, "parede", fase, "outro", "cpu", cpu, 10)
            t += row(3, "eventos", fase, "experts", "kernel", ker, 100, ker_ms="%.3f" % (est_ms + 20.0), lanc="20.000", est="%.3f" % est_ms, kn="100")
        open(pref + ".fases.tsv", "w").write(t)
        open(pref + ".lotes.tsv", "w").write("perfil\tpedido\n%s\t2\n" % perfil)
        r = "perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n"
        for p, m, desc in ((1, "desligado", 1), (2, "parede", 0), (3, "eventos", 0), (4, "desligado", 0)):
            for k, v in (("decode_s", "1.0"), ("prefill_resto_s", "2.0")):
                r += "%s\t%d\t%s\t%d\t%s\t%s\n" % (perfil, p, m, desc, k, v)
        r += "%s\t3\teventos\t0\teventos_falhas\t0\n" % perfil
        open(pref + ".resumo.tsv", "w").write(r)
    def valida(pasta, veredito_base="VALIDO", veredito_p3="VALIDO", chave="v2a", ruim=None):
        linhas = ["G10-VALIDADE v1", "estado=VALIDA", "rc=0", "chave=" + chave, "veredito_base=" + veredito_base, "veredito_p3=" + veredito_p3]
        for pf in ("base", "p3"):
            for tb in ("fases", "lotes", "resumo"):
                h = sha_arquivo(os.path.join(pasta, "perfil-%s.%s.tsv" % (pf, tb)))
                linhas.append("%s_%s_sha256=%s" % (pf, tb, ("0" * 64) if ruim == (pf, tb) else h))
        open(os.path.join(pasta, "validade-g10.txt"), "w").write("\n".join(linhas + ["FIM-VALIDADE"]) + "\n")
    def saida(*a):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compara(*a)
        return buf.getvalue()
    with tempfile.TemporaryDirectory() as tmp:
        g6, g10 = os.path.join(tmp, "g6"), os.path.join(tmp, "g10")
        for pf in ("base", "p3"):
            fx(g6, pf, 1600.0, 900.0, 300.0, 300.0)       # G6: 160 ms/token, copia 30 ms/token (G1 18,75%), kernel estimado 300 ms em 100 lancamentos
            fx(g10, pf, 900.0, 800.0, 20.0, 750.0)        # G10: 90 ms/token, kernel 750 de 900 (83%): C
        valida(g10)
        base_sha = os.path.join(tmp, "BASE-G6.sha256")
        open(base_sha, "w").write("".join("%s  perfil-%s.%s.tsv\n" % (sha_arquivo(os.path.join(g6, "perfil-%s.%s.tsv" % (pf, tb))), pf, tb) for pf in ("base", "p3") for tb in ("fases", "lotes", "resumo")))
        assert perfil_valido(g10, "base")[0] and perfil_valido(g10, "p3")[0] and referencia_g6_ok(g6, base_sha)[0]
        out = saida(g6, g10, base_sha)
        assert "CASO base/decode: novo dominante = G2_execucao_de_kernel" in out, out
        assert "RECOMENDACAO base/decode: C" in out and "RECOMENDACAO GERAL (caso base/decode, o passo de 39 ms da G9): C" in out, out
        assert "passo total: v1(G6) 160.00 ms  v2a(G10) 90.00 ms  razao G6/G10 = 1.778" in out, out
        assert "1 | experts.kernel | 90.00 | 80.00 | -10.00 | 88.9 | 1" in out, out      # ms por token e posicao na G6
        assert "R1 decode_s: parede/desligado = 1.000 (ok)" in out and "SEM PROVA" not in out, out
        # perfil com veredito diferente de VALIDO, chave v1, hash errado, validade ausente: SEM PROVA sem dominante nem recomendacao
        for rot, vd in (("veredito", dict(veredito_p3="SEM PROVA")), ("chave", dict(chave="v1")), ("hash", dict(ruim=("p3", "fases")))):
            valida(g10, **vd)
            o = saida(g6, g10, base_sha)
            if rot == "chave":
                assert "RECOMENDACAO base/decode: C" not in o and o.count("SEM PROVA (sem comparacao") == 4 and "RECOMENDACAO GERAL (caso base/decode, o passo de 39 ms da G9): SEM PROVA" in o, (rot, o)
            else:
                assert "RECOMENDACAO base/decode: C" in o and "CASO p3/decode: SEM PROVA" in o and "RECOMENDACAO p3/decode" not in o, (rot, o)
        os.remove(os.path.join(g10, "validade-g10.txt"))
        assert not perfil_valido(g10, "base")[0] and "validade-g10.txt ausente" in perfil_valido(g10, "base")[1]
        valida(g10)
        # tabela da G6 adulterada: a referencia deixa de valer e nada e comparado
        with open(os.path.join(g6, "perfil-base.resumo.tsv"), "a") as f:
            f.write("x\n")
        assert not referencia_g6_ok(g6, base_sha)[0] and "RECOMENDACAO base/decode: C" not in saida(g6, g10, base_sha)
        # R1 fora de 1,05 e anunciado; R2 falhando tira a recomendacao
        r = open(os.path.join(g10, "perfil-base.resumo.tsv")).read().replace("parede\t0\tdecode_s\t1.0", "parede\t0\tdecode_s\t1.06")
        d, meta = por_pedido(list(csv.DictReader(io.StringIO(r), delimiter="\t")))
        ok1, l1 = r1_linhas(d, meta)
        assert (not ok1) and any("decode_s: parede/desligado = 1.060 (FALHOU" in x for x in l1), l1
        d2 = {2: {"decode_s": "1.05", "prefill_resto_s": "2.0"}, 4: {"decode_s": "1.0", "prefill_resto_s": "2.0"}}; m2 = {2: ("parede", False), 4: ("desligado", False)}
        assert r1_linhas(d2, m2)[0]
    with tempfile.TemporaryDirectory() as tmp2:
        g6b, g10b = os.path.join(tmp2, "g6"), os.path.join(tmp2, "g10")
        for pf in ("base", "p3"):
            fx(g6b, pf, 1600.0, 900.0, 300.0, 300.0)
            fx(g10b, pf, 1000.0, 800.0, 20.0, 750.0)      # nao atribuido 15,5% (token 1000, excl 830 = 17%): R2 falha
        valida(g10b)
        bs = os.path.join(tmp2, "BASE-G6.sha256")
        open(bs, "w").write("".join("%s  perfil-%s.%s.tsv\n" % (sha_arquivo(os.path.join(g6b, "perfil-%s.%s.tsv" % (pf, tb))), pf, tb) for pf in ("base", "p3") for tb in ("fases", "lotes", "resumo")))
        o = saida(g6b, g10b, bs)
        assert "CASO base/decode: sem dominante (decomposicao incompleta" in o and "RECOMENDACAO base/decode: sem recomendacao (decomposicao incompleta)" in o, o



if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        autoteste()
    elif len(sys.argv) == 3 and sys.argv[1] == "resumo":
        resumo(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "compara":
        compara(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__); sys.exit(2)
