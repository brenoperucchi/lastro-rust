#!/usr/bin/env python3
"""Analisador das tabelas do G14 (so biblioteca padrao; rodar com `python3 -I`). Criterio: CRITERIO.md ao lado.
Uso: analisa-g14.py resumo <prefixo>          (le <prefixo>.fases.tsv, .lotes.tsv e .resumo.tsv; imprime tabelas por modo, por componente, grupos e contagem de lancamentos)
     analisa-g14.py decide <pasta-do-resultado> (valida a evidencia de cada perfil, aplica R1, R2, dispersao e a REGRA DE DECISAO A ou B do CRITERIO.md, secao 4)
     analisa-g14.py autoteste
Constantes e regra: as do CRITERIO.md (congeladas antes dos dados). So soma, mediana, razao e a regra escrita; nenhuma conclusao fora dela."""
import sys, math, csv, statistics, io, collections, hashlib, os

# --- constantes do CRITERIO.md (contestaveis ANTES da janela; depois, nao se mudam) ---
TETO_MIN = 1.15                      # um grupo so merece uma unidade de engenharia se tirar a parcela inteira der pelo menos 1,15x
F_MIN = 1.0 - 1.0 / TETO_MIN         # a mesma condicao como fracao do passo (0,1304...)
MARGEM = 1.5                         # uma letra precede a outra se a fracao dela e pelo menos 1,5x a da outra
R1_MAX = 1.05                        # parede/desligado
R2_MAX = 0.15                        # nao atribuido, no modo parede
DISP = 0.10                          # dispersao maxima entre as duas medidas do mesmo modo (p2 e p4)
REALIZAVEL = 0.5                     # so RELATO: teto pratico = fracao realizavel da parcela
REF_G13_MS = 18.74                   # so RELATO: decode medio da G13 (grade)
DESVIO_REF = 0.15                    # so RELATO: aviso se o passo sem sonda fugir da referencia da G13 em mais de 15%
CAMADAS = 40
DECODE_PASSOS = 16
PERFIS = ("p2", "p4", "p3")
PEDIDOS = {"p2": 7, "p4": 7, "p3": 4}
TOKENS_PROMPT = {"p2": 53, "p4": 37, "p3": 2217}      # tokens do prompt de cada perfil (roteiro; prefill_tokens do resumo tem de ser este)
MEDIDAS = {"p2": 2, "p4": 2, "p3": 1}                 # medidas nao descartadas por modo (parede, eventos, desligado)
FASES_OBRIG = ("prefill_resto", "decode")
CHAVES = ("v2a", "v2a", "grade")     # denso, experts, agrupamento (efetivas, nunca fixadas pelo teste)
SUB_PEDIR = ("cache_memcpy", "cache_h2d", "cache_espera", "cache_sync")
OPS_GPU = ("kernel", "aloca", "sobe", "baixa", "sync")
EPS = 1e-12


def le(caminho):
    """Le um TSV recusando (ValueError) linha com coluna ausente ou excedente: nunca vira None em silencio."""
    with open(caminho, newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f, delimiter="\t"))
    for r in linhas:
        if None in r or any(v is None for v in r.values()):
            raise ValueError("linha mal formada em %s" % os.path.basename(caminho))
    return linhas


def mediana(v):
    v = [x for x in v if x is not None]
    return statistics.median(v) if v else None


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def por_pedido(resumo):
    """{pedido: {chave: valor}} + metadados {pedido: (modo, descartado)} + as linhas gerais {chave: [valores]} (pedido 0)."""
    d, meta, geral = collections.defaultdict(dict), {}, collections.defaultdict(list)
    for r in resumo:
        p = int(r["pedido"])
        if p == 0:
            geral[r["chave"]].append(r["valor"])
            continue
        d[p][r["chave"]] = r["valor"]
        meta[p] = (r["modo"], r["descartado"] == "1")
    return d, meta, geral


def componentes(fases, modo, fase, pedidos_validos):
    """Soma por (componente, operacao) sobre as camadas, mediana entre os pedidos escolhidos. Devolve (linhas, token_ms, excl_ms)."""
    por = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0]))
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
    """G1 copia de experts (`cache_pedir`, inclusivo), G2 execucao de kernel (n de kernels do modo parede x (ker_ms - lanc_ms)/ker_n do modo eventos, piso 0 por amostra; `bruto` usa
    ker_ms: limite superior), G3 lancamento, espera e copias/alocacoes pequenas (kernel+aloca+sobe+baixa+sync menos G2), G4 CPU marcada, G5 nao atribuido. G3 e dividido em G3k (a parte
    de lancar e esperar dos kernels) e G3o (aloca, sobe, baixa, sync). Devolve None se faltar parede ou eventos, ou se algum pedido de eventos tiver falhas."""
    par = {p for p in d if meta[p] == ("parede", False)}
    eve = {p for p in d if meta[p] == ("eventos", False)}
    if not par or not eve or any(d[p].get("eventos_falhas", "0") != "0" for p in eve):
        return None

    def soma(peds, modo, ops):
        por = collections.defaultdict(float)
        for r in fases:
            p = int(r["pedido"])
            if p in peds and r["modo"] == modo and r["fase"] == fase and r["operacao"] in ops:
                por[p] += float(r["soma_ms"])
        return mediana(list(por.values())) or 0.0

    token = soma(par, "parede", ("token",)); pedir = soma(par, "parede", ("cache_pedir",))
    ker_par = soma(par, "parede", ("kernel",)); outras = soma(par, "parede", ("aloca", "sobe", "baixa", "sync")); cpu = soma(par, "parede", ("cpu",))
    n_par = mediana([sum(float(r["n"]) for r in fases if int(r["pedido"]) == p and r["modo"] == "parede" and r["fase"] == fase and r["operacao"] == "kernel") for p in par]) or 0.0
    ker, est, kn = 0.0, 0.0, 0.0
    for r in fases:
        if int(r["pedido"]) in eve and r["fase"] == fase and r["operacao"] == "kernel" and r["ker_ms"] != "NA":
            ker += float(r["ker_ms"]); est += float(r["est_ms"]); kn += float(r["ker_n"])
    if kn <= 0:
        return None
    g2 = n_par * (ker if bruto else est) / kn
    gpu = ker_par + outras
    g1, g3, g4 = pedir, max(gpu - g2, 0.0), cpu
    g5 = max(token - g1 - gpu - g4, 0.0)
    _, tok_c, excl_c = componentes(fases, "parede", fase, par)
    frac = ((tok_c - excl_c) / tok_c) if tok_c else None
    return {"r2_frac": frac, "G1_copia_de_experts": g1, "G2_execucao_de_kernel": g2, "G3_lancamento_espera_copias_pequenas": g3, "G4_cpu_marcada": g4, "G5_nao_atribuido": g5,
            "G3k_lancar_e_esperar_kernels": max(ker_par - g2, 0.0), "G3o_aloca_sobe_baixa_sync": outras, "token_ms": token}


def lancamentos(fases, par, fase):
    """Mediana, entre os pedidos de parede, do numero de operacoes por tipo na fase (soma sobre camadas e componentes) e as chamadas do modelo (tokens)."""
    por = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in fases:
        p = int(r["pedido"])
        if p in par and r["modo"] == "parede" and r["fase"] == fase:
            por[p][r["operacao"]] += float(r["n"])
    nt = mediana([por[p].get("token", 0.0) for p in par]) or 0.0
    ops = {o: (mediana([por[p].get(o, 0.0) for p in par]) or 0.0) for o in OPS_GPU + ("cpu", "cache_pedir")}
    return nt, ops


def fases_r1(fase):
    return "decode_s" if fase == "decode" else "prefill_resto_s"


def razao(d, meta, chave, modo):
    """mediana(modo)/mediana(desligado) de `chave` nos pedidos nao descartados; None se faltar."""
    por = collections.defaultdict(list)
    for p, k in d.items():
        if not meta[p][1]:
            por[meta[p][0]].append(num(k.get(chave)))
    b, x = mediana(por.get("desligado", [])), mediana(por.get(modo, []))
    return (x / b) if b and x is not None else None


def dispersao(d, meta, chave, modo):
    """|a-b|/media das duas medidas (nao descartadas) do modo; None se nao ha exatamente duas (o p3 tem uma: sem dispersao)."""
    v = [num(k.get(chave)) for p, k in sorted(d.items()) if not meta[p][1] and meta[p][0] == modo]
    if len(v) != 2 or any(x is None for x in v) or (v[0] + v[1]) <= 0:
        return None
    return abs(v[0] - v[1]) / ((v[0] + v[1]) / 2.0)


def passo_desligado_ms(d, meta, fase):
    """Passo SEM sonda em ms por token: mediana de decode_s / decode_passos (ou prefill_resto_s / (prefill_tokens - 1)) dos pedidos desligados nao descartados."""
    v = []
    for p, k in d.items():
        if meta[p] == ("desligado", False):
            s = num(k.get(fases_r1(fase)))
            n = num(k.get("decode_passos")) if fase == "decode" else (num(k.get("prefill_tokens")) or 0) - 1
            if s is not None and n:
                v.append(1000.0 * s / n)
    return mediana(v)


def caso(pref, fase):
    """Numeros do caso (perfil, fase). Devolve dict ou None se faltar parede ou eventos validos."""
    r = le(pref + ".resumo.tsv"); fases = le(pref + ".fases.tsv")
    d, meta, geral = por_pedido(r)
    par = {p for p in d if meta[p] == ("parede", False)}
    nt, ops = lancamentos(fases, par, fase)
    ge, gb = grupos(fases, d, meta, fase, False), grupos(fases, d, meta, fase, True)
    if not par or nt <= 0 or ge is None or gb is None:
        return None
    lin, tok, excl = componentes(fases, "parede", fase, par)
    chave = fases_r1(fase)
    return {"n_tok": nt, "ops": ops, "tok_ms": ge["token_ms"] / nt, "ge": ge, "gb": gb, "comp": {(c, o): (s / nt, n / nt) for c, o, s, n, ker, pc in lin},
            "r1": razao(d, meta, chave, "parede"), "disp_parede": dispersao(d, meta, chave, "parede"), "disp_desl": dispersao(d, meta, chave, "desligado"),
            "desl_ms": passo_desligado_ms(d, meta, fase)}


def frac(c):
    """Fracoes do passo de parede: (fA_lo, fA_hi, fB, fG2_est, fG2_bruto). A: G3 (lo = com G2 bruto, hi = com G2 estimado); B: G1."""
    t = c["ge"]["token_ms"]
    return (c["gb"]["G3_lancamento_espera_copias_pequenas"] / t, c["ge"]["G3_lancamento_espera_copias_pequenas"] / t, c["ge"]["G1_copia_de_experts"] / t,
            c["ge"]["G2_execucao_de_kernel"] / t, c["gb"]["G2_execucao_de_kernel"] / t)


def ordem(fa_lo, fa_hi, fb):
    """Regra de ordem entre A e B (CRITERIO.md secao 4). Devolve (classe, motivo), classe em A, B, NENHUM, SEM ORDEM.
    Piso: fracao >= F_MIN (teto de ganho >= TETO_MIN). A passa o piso 'a seco' (com G2 bruto, o extremo conservador), 'so com G2 estimado' ou nao passa. Se so uma letra passa, e ela; se as
    duas passam, uma precede a outra com MARGEM (A pelo extremo conservador de A, B contra o extremo alto de A); senao SEM ORDEM."""
    sa = "passa" if fa_lo >= F_MIN - EPS else ("so-estimado" if fa_hi >= F_MIN - EPS else "abaixo")
    pb = fb >= F_MIN - EPS
    if sa == "abaixo" and not pb:
        return "NENHUM", "A e B abaixo do piso de %.2fx" % TETO_MIN
    if sa == "passa" and not pb:
        return "A", "B abaixo do piso"
    if sa == "abaixo" and pb:
        return "B", "A abaixo do piso"
    if not pb:
        return "SEM ORDEM", "A so passa o piso com G2 estimado e B esta abaixo dele"
    if sa == "passa" and fa_lo >= MARGEM * fb - EPS:
        return "A", "A >= %.1fx B" % MARGEM
    if fb >= MARGEM * fa_hi - EPS:
        return "B", "B >= %.1fx A" % MARGEM
    return "SEM ORDEM", "A e B dentro de %.1fx um do outro" % MARGEM


def teto(f):
    return 1.0 / (1.0 - f) if f < 1.0 else float("inf")


def veredito_caso(c):
    """(classe, motivo) do caso: NAO DECIDE se R1, R2 ou a dispersao falham; senao `ordem`."""
    if c is None:
        return "NAO DECIDE", "falta parede ou eventos validos"
    if c["r1"] is None or c["r1"] > R1_MAX + EPS:
        return "NAO DECIDE", "R1 falhou (parede/desligado %s)" % ("n/d" if c["r1"] is None else "%.3f" % c["r1"])
    for k in ("ge", "gb"):
        if c[k]["r2_frac"] is None or c[k]["r2_frac"] > R2_MAX + EPS:
            return "NAO DECIDE", "R2 falhou (nao atribuido %s)" % ("n/d" if c[k]["r2_frac"] is None else "%.1f%%" % (100 * c[k]["r2_frac"]))
    for k, rot in (("disp_parede", "parede"), ("disp_desl", "desligado")):
        if c[k] is not None and c[k] > DISP + EPS:
            return "NAO DECIDE", "dispersao entre as duas medidas de %s %.1f%% > %.0f%%" % (rot, 100 * c[k], 100 * DISP)
    lo, hi, fb, _, _ = frac(c)
    return ordem(lo, hi, fb)


def relata_caso(perfil, fase, c, v):
    """Imprime o caso e devolve (classe, motivo)."""
    print("== CASO %s/%s: ms por token (mediana dos pedidos de parede nao descartados), %d chamada(s) do modelo" % (perfil, fase, c["n_tok"]))
    t = c["tok_ms"]
    desl = c["desl_ms"]
    print("passo de parede %.2f ms/token; sem sonda %s ms/token; R1 parede/desligado = %s" % (t, "n/d" if desl is None else "%.2f" % desl, "n/d" if c["r1"] is None else "%.3f" % c["r1"]))
    if fase == "decode" and desl is not None:
        dev = abs(desl - REF_G13_MS) / REF_G13_MS
        print("relato: referencia da G13 (decode medio, sem sonda) %.2f ms; este passo difere %.1f%%%s" % (REF_G13_MS, 100 * dev, "  ATENCAO: fora de %.0f%%" % (100 * DESVIO_REF) if dev > DESVIO_REF else ""))
    print("grupo | ms/token (G2 estimado) | % do passo | ms/token (G2 bruto) | % do passo")
    for k in ("G1_copia_de_experts", "G2_execucao_de_kernel", "G3_lancamento_espera_copias_pequenas", "G3k_lancar_e_esperar_kernels", "G3o_aloca_sobe_baixa_sync", "G4_cpu_marcada", "G5_nao_atribuido"):
        x, y = c["ge"][k] / c["n_tok"], c["gb"][k] / c["n_tok"]
        print("%s | %.2f | %.1f | %.2f | %.1f" % (k, x, 100 * x / t, y, 100 * y / t))
    print("R2 (nao atribuido, parede): %.1f%%; dispersao parede %s, desligado %s" % (100 * c["ge"]["r2_frac"], "n/d" if c["disp_parede"] is None else "%.1f%%" % (100 * c["disp_parede"]), "n/d" if c["disp_desl"] is None else "%.1f%%" % (100 * c["disp_desl"])))
    o = c["ops"]; nt = c["n_tok"]
    gpu = sum(o[x] for x in OPS_GPU)
    print("LANCAMENTOS POR TOKEN (parede): kernels %.1f, aloca %.1f, sobe %.1f, baixa %.1f, sync %.1f; operacoes de GPU %.1f; cache_pedir %.1f; trechos de CPU marcados %.1f" % (
        o["kernel"] / nt, o["aloca"] / nt, o["sobe"] / nt, o["baixa"] / nt, o["sync"] / nt, gpu / nt, o["cache_pedir"] / nt, o["cpu"] / nt))
    fk_est = 1.0 - c["ge"]["G2_execucao_de_kernel"] / c["ge"]["token_ms"]; fk_bru = 1.0 - c["gb"]["G2_execucao_de_kernel"] / c["ge"]["token_ms"]
    print("FORA DO KERNEL: %.1f%% do passo com G2 estimado (%.1f%% com G2 bruto, limite inferior): %.2f ms de %.2f ms por token" % (100 * fk_est, 100 * fk_bru, fk_est * t, t))
    print("maiores componentes.operacao (ms/token | operacoes/token | % do passo)")
    for k in sorted(c["comp"], key=lambda k: -c["comp"][k][0])[:12]:
        ms, n = c["comp"][k]
        print("  %s.%s%s | %.2f | %.1f | %.1f" % (k[0], k[1], "*" if k[1] == "cache_pedir" else "", ms, n, 100 * ms / t))
    print("(* cache_pedir e inclusivo: ja contem cache_memcpy, cache_h2d, espera e cache_sync; nao somar)")
    lo, hi, fb, g2e, g2b = frac(c)
    print("TETO A (G3 inteira a zero): %.3fx a %.3fx (fracao %.1f%% a %.1f%%); TETO B (G1 inteira a zero): %.3fx (fracao %.1f%%); kernels (G2) %.1f%% a %.1f%% do passo, o que sobra para C" % (
        teto(lo), teto(hi), 100 * lo, 100 * hi, teto(fb), 100 * fb, 100 * g2e, 100 * g2b))
    print("teto pratico (%.0f%% da parcela, so relato): A %.3fx a %.3fx; B %.3fx" % (100 * REALIZAVEL, teto(REALIZAVEL * lo), teto(REALIZAVEL * hi), teto(REALIZAVEL * fb)))
    print("CASO %s/%s: %s (%s)" % (perfil, fase, v[0], v[1]))
    return v


def resumo(prefixo):
    r = le(prefixo + ".resumo.tsv"); fases = le(prefixo + ".fases.tsv")
    d, meta, geral = por_pedido(r)
    print("== pedidos")
    print("pedido modo descartado prefill_tok_s decode_tok_s decode_mediana_ms experts_ref experts_grade hits misses bypass")
    for p in sorted(d):
        k = d[p]
        print(" ".join(str(x) for x in (p, meta[p][0], int(meta[p][1]), k.get("prefill_tok_s"), k.get("decode_tok_s"), k.get("decode_mediana_ms"), k.get("experts_chamadas_ref"), k.get("experts_chamadas_grade"), k.get("cache_hits"), k.get("cache_misses"), k.get("cache_bypass"))))
    for chave in ("prefill_resto_s", "decode_s"):
        for m in ("parede", "eventos"):
            x = razao(d, meta, chave, m)
            print("%s %s/desligado = %s" % (chave, m, "n/d" if x is None else "%.3f" % x))
    for fase in ("prefill_resto", "decode"):
        for rot, br in (("G2 estimado", False), ("G2 bruto", True)):
            g = grupos(fases, d, meta, fase, br)
            print("== grupos (%s, %s): %s" % (fase, rot, "n/d (falta parede ou eventos, ou eventos invalidos)" if g is None else " ".join("%s=%s" % (k, "n/d" if v is None else ("%.3f" % v if k == "r2_frac" else "%.1f" % v)) for k, v in g.items())))
    for modo in ("parede", "eventos"):
        ped = {p for p in d if meta[p] == (modo, False)}
        if not ped:
            continue
        for fase in ("prefill_resto", "decode"):
            linhas, tok, excl = componentes(fases, modo, fase, ped)
            print("== %s / %s: token_total=%.1f ms (mediana de %d pedido(s)); soma das parcelas exclusivas=%.1f ms; nao atribuido=%s" % (modo, fase, tok, len(ped), excl, "n/d" if not tok else "%.1f%%" % (100.0 * (tok - excl) / tok)))
            print("componente operacao soma_ms n ker_ms(b-a, inclui host) %token")
            for c, o, s, n, ker, pc in linhas[:20]:
                print("%s %s %.1f %d %s %s" % (c, o, s, n, ("%.1f" % ker) if modo == "eventos" and o == "kernel" else "NA", "n/d" if pc is None else "%.1f" % pc))


# --- evidencia ---
def le_chave_valor(caminho):
    """validade-g14.txt: primeira linha 'G14-VALIDADE v1', ultima 'FIM-VALIDADE', chave=valor no meio. None se ausente ou malformado."""
    try:
        linhas = open(caminho, encoding="utf-8").read().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if not linhas or linhas[0] != "G14-VALIDADE v1" or linhas[-1] != "FIM-VALIDADE":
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


def chaves_da_tabela(pref):
    """(chaves efetivas registradas em UMA linha cada pelo teste, explicita): (denso, experts, agrupamento) ou None se ausente, duplicada ou malformada."""
    try:
        d, meta, geral = por_pedido(le(pref + ".resumo.tsv"))
    except (OSError, ValueError, UnicodeDecodeError, csv.Error):
        return None
    out = []
    for k in ("gemv_chave", "gemv_expert_chave", "experts_grade_chave", "experts_grade_explicita"):
        if len(geral.get(k, [])) != 1:
            return None
        out.append(geral[k][0])
    return tuple(out)


def contadores_ok(pref, perfil=None):
    """Cada pedido: decode_passos = DECODE_PASSOS e prefill_tokens = o do perfil (se dado); experts() so pelo agrupamento, (tokens do prompt + passos de decode) x 40 chamadas, e nenhuma pelo ref. (ok, motivo)."""
    d, meta, geral = por_pedido(le(pref + ".resumo.tsv"))
    if not d:
        return False, "resumo sem pedidos"
    for p, k in sorted(d.items()):
        n, dec, cr, cg = num(k.get("prefill_tokens")), num(k.get("decode_passos")), num(k.get("experts_chamadas_ref")), num(k.get("experts_chamadas_grade"))
        if None in (n, dec, cr, cg):
            return False, "pedido %d sem contador ou sem tokens" % p
        if dec != DECODE_PASSOS or (perfil is not None and n != TOKENS_PROMPT[perfil]):
            return False, "pedido %d: decode_passos=%s prefill_tokens=%s, esperado %d e %s" % (p, k.get("decode_passos"), k.get("prefill_tokens"), DECODE_PASSOS, TOKENS_PROMPT.get(perfil, "?"))
        if cr != 0 or cg != (n + dec) * CAMADAS:
            return False, "pedido %d: ref=%d grade=%d, esperado ref=0 grade=%d" % (p, cr, cg, (n + dec) * CAMADAS)
    return True, "ok"


def positivo(x):
    return x is not None and math.isfinite(x) and x > 0


def cobertura_ok(pref, perfil):
    """Cobertura obrigatoria (ausencia ou valor invalido = SEM PROVA; nunca zero nem omissao numa mediana so): por modo, exatamente MEDIDAS[perfil] pedidos nao descartados
    (parede, eventos, desligado); decode_s e prefill_resto_s finitos e positivos em parede e desligado; parede com token e kernel, e eventos com kernel medido (ker_ms), em
    prefill_resto e decode; todo numero usado das fases finito; e, por fase, as celulas de kernel (camada, componente) que entram no cruzamento G2 entre parede e eventos: sem celula
    duplicada, as mesmas celulas e o mesmo `n` em toda medida de parede e de eventos, `ker_n` = `n` em eventos (amostragem completa), e a linha `token` unica com `n` = tokens do
    prompt - 1 (prefill_resto) ou `decode_passos` (decode) do resumo do pedido. (ok, motivo)"""
    d, meta, geral = por_pedido(le(pref + ".resumo.tsv")); fases = le(pref + ".fases.tsv")
    vivos = collections.defaultdict(list)
    for p in sorted(d):
        if not meta[p][1]:
            vivos[meta[p][0]].append(p)
    for modo in ("parede", "eventos", "desligado"):
        if len(vivos[modo]) != MEDIDAS[perfil]:
            return False, "%d medida(s) de %s nao descartada(s), o roteiro exige %d" % (len(vivos[modo]), modo, MEDIDAS[perfil])
    for modo in ("parede", "desligado"):
        for p in vivos[modo]:
            for ch in ("decode_s", "prefill_resto_s"):
                if not positivo(num(d[p].get(ch))):
                    return False, "pedido %d (%s): %s ausente, nao finito ou nao positivo ('%s')" % (p, modo, ch, d[p].get(ch, "ausente"))
    for r in fases:
        p = int(r["pedido"])
        for c in ("soma_ms", "n") + (("ker_ms", "lanc_ms", "est_ms", "ker_n") if r["ker_ms"] != "NA" else ()):
            x = num(r[c])
            if x is None or not math.isfinite(x):
                return False, "pedido %d: %s nao finito ou ausente em %s/%s" % (p, c, r["fase"], r["operacao"])
    return celulas_ok(d, fases, vivos)


def celulas_ok(d, fases, vivos):
    """Cobertura DENTRO de cada pedido, antes de qualquer mediana (rev-1 P2 da rodada 269). Invariantes confirmados nas tabelas reais da G10 (perfil_g10.rs gera as mesmas linhas por
    `tsv_fases`: uma linha por celula (fase, camada, componente, operacao) com n > 0): o conjunto de celulas de kernel por fase e o `n` de cada uma sao os MESMOS em todo pedido de
    parede e de eventos (281 celulas em cada fase do p2/p4/p3 da G10, `n` identico, `ker_n` = `n` em eventos sem falhas); a linha `token` e unica (camada -1, componente outro) com
    `n` = chamadas do modelo da fase. Variam entre pedidos os tempos e as celulas de cache/CPU/sobe, que nao entram na conferencia. (ok, motivo)"""
    medidos = {p: m for m in ("parede", "eventos") for p in vivos[m]}
    chaves_dup = collections.Counter()
    ker = collections.defaultdict(dict)          # (pedido, fase) -> {(camada, componente): (n, ker_n)}
    tok = collections.defaultdict(list)          # (pedido, fase) -> [n]
    for r in fases:
        p = int(r["pedido"])
        if p not in medidos or r["fase"] not in FASES_OBRIG or r["modo"] != medidos[p]:
            continue
        chaves_dup[(p, r["fase"], r["camada"], r["componente"], r["operacao"])] += 1
        n = num(r["n"])
        if r["operacao"] == "kernel":
            ker[(p, r["fase"])][(r["camada"], r["componente"])] = (n, num(r["ker_n"]) if r["ker_ms"] != "NA" else None)
        elif r["operacao"] == "token":
            tok[(p, r["fase"])].append(n)
    for k, c in chaves_dup.items():
        if c > 1:
            return False, "pedido %d (%s): celula duplicada %s/camada %s/%s/%s" % (k[0], medidos[k[0]], k[1], k[2], k[3], k[4])
    for p in sorted(medidos):
        for fase in FASES_OBRIG:
            esperado = num(d[p].get("decode_passos")) if fase == "decode" else (num(d[p].get("prefill_tokens")) or 0) - 1
            ns = tok[(p, fase)]
            if len(ns) != 1 or esperado is None or ns[0] != esperado:
                return False, "pedido %d (%s): chamadas de token em %s = %s, o resumo pede %s" % (p, medidos[p], fase, ns, esperado)
    for fase in FASES_OBRIG:
        ref_p = min(vivos["parede"])
        ref = {c: v[0] for c, v in ker[(ref_p, fase)].items()}
        if not ref:
            return False, "pedido %d (parede): sem kernel em %s" % (ref_p, fase)
        for p in sorted(medidos):
            cel = {c: v[0] for c, v in ker[(p, fase)].items()}
            if cel != ref:
                falta, sobra = sorted(set(ref) - set(cel)), sorted(set(cel) - set(ref))
                dif = sorted(c for c in set(ref) & set(cel) if ref[c] != cel[c])
                return False, "pedido %d (%s): celulas de kernel de %s diferem do pedido %d de parede (ausentes %s, extras %s, contagem diferente %s)" % (p, medidos[p], fase, ref_p, falta[:3], sobra[:3], dif[:3])
            if medidos[p] == "eventos":
                for c, (n, kn) in ker[(p, fase)].items():
                    if kn is None or kn != n:
                        return False, "pedido %d (eventos): amostragem incompleta em %s camada %s/%s (ker_n=%s, n=%s)" % (p, fase, c[0], c[1], kn, n)
    return True, "ok"


def perfil_valido(pasta, perfil):
    """(ok, motivo): a validade da MESMA execucao diz VALIDO para o perfil, as chaves efetivas sao v2a/v2a/grade (na validade e na tabela), os hashes batem, o numero de pedidos e o do
    roteiro e os contadores de caminho conferem."""
    kv = le_chave_valor(os.path.join(pasta, "validade-g14.txt"))
    if kv is None:
        return False, "validade-g14.txt ausente ou malformada"
    if kv.get("chaves_efetivas") != "/".join(CHAVES):
        return False, "chaves efetivas registradas na validade ('%s') diferem de %s" % (kv.get("chaves_efetivas", "ausente"), "/".join(CHAVES))
    if kv.get("veredito_" + perfil) != "VALIDO":
        return False, "veredito do perfil %s e '%s', nao VALIDO" % (perfil, kv.get("veredito_" + perfil, "ausente"))
    for t in ("fases", "lotes", "resumo"):
        cam = os.path.join(pasta, "perfil-%s.%s.tsv" % (perfil, t))
        if not os.path.isfile(cam):
            return False, "tabela %s ausente" % t
        if kv.get("%s_%s_sha256" % (perfil, t)) != sha_arquivo(cam):
            return False, "hash da tabela %s nao confere com a validade" % t
    pref = os.path.join(pasta, "perfil-" + perfil)
    try:
        for t in ("fases", "resumo"):
            le("%s.%s.tsv" % (pref, t))
    except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
        return False, "tabela ilegivel: %s" % e
    ch = chaves_da_tabela(pref)
    if ch is None:
        return False, "tabela sem as chaves efetivas (uma linha de cada)"
    if ch != CHAVES + ("false",):
        return False, "chaves efetivas na tabela %s, esperado %s e agrupamento nao explicito" % ("/".join(ch), "/".join(CHAVES))
    try:
        d, meta, geral = por_pedido(le(pref + ".resumo.tsv"))
        ok, m = contadores_ok(pref, perfil)
        cok, cm = cobertura_ok(pref, perfil) if ok else (True, "ok")
    except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
        return False, "tabela ilegivel: %s" % e
    if len(d) != PEDIDOS[perfil]:
        return False, "%d pedidos no resumo, o roteiro tem %d" % (len(d), PEDIDOS[perfil])
    if not ok:
        return False, "caminho nao mostrou efeito: " + m
    if not cok:
        return False, "cobertura incompleta: " + cm
    return True, "ok"


def combina(v2, v4):
    """Decisao de decode: so p2 e p4 juntos. Mesma classe nos dois = essa classe; NAO DECIDE em qualquer um ou classes diferentes = NAO DECIDE."""
    if v2[0] == "NAO DECIDE" or v4[0] == "NAO DECIDE":
        return "NAO DECIDE", "p2: %s (%s); p4: %s (%s)" % (v2[0], v2[1], v4[0], v4[1])
    if v2[0] != v4[0]:
        return "NAO DECIDE", "p2 e p4 discordam: %s contra %s" % (v2[0], v4[0])
    return v2[0], "p2: %s; p4: %s" % (v2[1], v4[1])


def decide(pasta):
    resultados = {}
    for perfil in PERFIS:
        try:
            ok, motivo = perfil_valido(pasta, perfil)
        except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
            ok, motivo = False, "tabela ilegivel: %s" % e
        print("== validade %s: %s" % (perfil, "VALIDO (veredito, chaves, hashes e contadores conferem)" if ok else "SEM PROVA: " + motivo))
        for fase in ("prefill_resto", "decode"):
            if not ok:
                print("CASO %s/%s: SEM PROVA" % (perfil, fase))
                resultados[(perfil, fase)] = ("SEM PROVA", motivo)
                continue
            try:
                c = caso(os.path.join(pasta, "perfil-" + perfil), fase)
            except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
                print("CASO %s/%s: SEM PROVA (tabela ilegivel: %s)" % (perfil, fase, e))
                resultados[(perfil, fase)] = ("SEM PROVA", "tabela ilegivel")
                continue
            v = veredito_caso(c)
            if c is None:
                print("CASO %s/%s: %s (%s)" % (perfil, fase, v[0], v[1]))
                resultados[(perfil, fase)] = v
            else:
                resultados[(perfil, fase)] = relata_caso(perfil, fase, c, v)
    d2, d4 = resultados[("p2", "decode")], resultados[("p4", "decode")]
    if d2[0] == "SEM PROVA" or d4[0] == "SEM PROVA":
        dec = ("SEM PROVA", "p2: %s; p4: %s" % (d2[0], d4[0]))
    else:
        dec = combina(d2, d4)
    print("DECISAO (decode, p2 e p4 juntos): %s (%s)" % dec)
    pre = ", ".join("%s=%s" % (p, resultados[(p, "prefill_resto")][0]) for p in PERFIS)
    print("ORDEM NO PREFILL (so relato, nao decide): %s" % pre)
    print("ORDEM NO DECODE DO p3 (so relato, nao decide): %s" % resultados[("p3", "decode")][0])
    if dec[0] in ("A", "B") and any(resultados[(p, "prefill_resto")][0] in ("A", "B") and resultados[(p, "prefill_resto")][0] != dec[0] for p in PERFIS):
        print("ATENCAO: o prefill aponta a outra letra em pelo menos um prompt; a decisao e a do decode (CRITERIO.md secao 4), o relatorio discute")
    print("A = lancamentos, esperas e copias pequenas fora dos kernels (G3); B = copia de experts e cache (G1). So decisao de ordem pela regra congelada; tetos sao limites teoricos (parcela inteira a zero).")
    return dec


def main(argv):
    if len(argv) == 2 and argv[1] == "autoteste":
        autoteste()
    elif len(argv) == 3 and argv[1] == "resumo":
        try:
            resumo(argv[2])
        except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
            print("resumo: tabela ilegivel:", e); return 1
    elif len(argv) == 3 and argv[1] == "decide":
        try:
            decide(argv[2])
        except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
            print("DECISAO (decode, p2 e p4 juntos): SEM PROVA (tabela ilegivel: %s)" % e); return 1
    else:
        print(__doc__); return 2
    return 0


# --- autoteste ---
CAB = "perfil\tpedido\tmodo\tdescartado\tfase\tcamada\tcomponente\toperacao\tinclusivo\tn\tsoma_ms\tmax_ms\tprimeiro_ms\tlentas\tker_ms\tlanc_ms\test_ms\tker_n\n"


def _row(perfil, p, m, fase, comp, op, ms, n, desc=0, ker_ms="NA", lanc="NA", est="NA", kn="NA", cam=0):
    return "%s\t%d\t%s\t%d\t%s\t%d\t%s\t%s\t0\t%d\t%.3f\t%.3f\t0\t0\t%s\t%s\t%s\t%s\n" % (perfil, p, m, desc, fase, cam, comp, op, n, ms, ms, ker_ms, lanc, est, kn)


def fixture(pasta, perfil, T=1000.0, K=600.0, est=500.0, lanc=100.0, sobe=50.0, P=100.0, cpu=50.0, nt=10, nk=400, r1=1.0, disp=0.0, ref=0, grade=None,
            chaves=("v2a", "v2a", "grade", "false"), veredito="VALIDO", escreve_validade=True, tokens_prompt=None, decode=DECODE_PASSOS, n_pedidos=None):
    """Tabelas sinteticas de um perfil (pedidos como o roteiro). Por fase, o passo de parede tem T ms em `nt` chamadas, `nk` kernels de K ms de parede, sobe `sobe`, cache_pedir `P`, cpu `cpu`;
    eventos: est e lanc em ms (G2 bruto = est + lanc). `r1` e a razao parede/desligado de decode_s e prefill_resto_s; `disp` desloca a segunda medida de parede."""
    os.makedirs(pasta, exist_ok=True)
    tokens_prompt = TOKENS_PROMPT[perfil] if tokens_prompt is None else tokens_prompt
    pref = os.path.join(pasta, "perfil-" + perfil)
    plano = {"p2": [("desligado", 1), ("parede", 0), ("eventos", 0), ("desligado", 0), ("parede", 0), ("eventos", 0), ("desligado", 0)], "p4": None,
             "p3": [("desligado", 1), ("parede", 0), ("eventos", 0), ("desligado", 0)]}
    plano["p4"] = plano["p2"]
    pl = plano[perfil][: n_pedidos or len(plano[perfil])]
    t = CAB
    for k, (m, desc) in enumerate(pl, 1):
        for fase in ("prefill_1", "prefill_resto", "decode"):
            ntok = {"prefill_1": 1, "prefill_resto": tokens_prompt - 1, "decode": decode}[fase]      # chamadas do modelo como as da tabela real (uma linha token por fase)
            # duas celulas de kernel de custos diferentes (camada 0: 10% do custo e metade dos lancamentos; camada 1: 90%), como as tabelas reais (uma celula por camada/componente)
            cels = ((0, 0.1, nk // 2), (1, 0.9, nk - nk // 2))
            if m == "parede":
                f = 1.0 + (disp if k > 3 else 0.0)
                t += _row(perfil, k, m, fase, "outro", "token", T * f, ntok, desc)
                for cam, share, kk in cels:
                    t += _row(perfil, k, m, fase, "experts", "kernel", K * f * share, kk, desc, cam=cam)
                t += _row(perfil, k, m, fase, "outro", "sobe", sobe * f, nk // 8, desc) + _row(perfil, k, m, fase, "cache", "cache_pedir", P * f, nt, desc) + _row(perfil, k, m, fase, "outro", "cpu", cpu * f, nt, desc)
            elif m == "eventos":
                t += _row(perfil, k, m, fase, "outro", "token", T, ntok, desc)
                for cam, share, kk in cels:
                    t += _row(perfil, k, m, fase, "experts", "kernel", K * share, kk, desc, ker_ms="%.3f" % ((est + lanc) * share), lanc="%.3f" % (lanc * share), est="%.3f" % (est * share), kn=str(kk), cam=cam)
    open(pref + ".fases.tsv", "w").write(t)
    open(pref + ".lotes.tsv", "w").write("perfil\tpedido\n%s\t2\n" % perfil)
    r = "perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n"
    for k, (m, desc) in enumerate(pl, 1):
        base = 1.0
        vals = {"decode_s": base * (r1 if m == "parede" else 1.0), "prefill_resto_s": 2.0 * (r1 if m == "parede" else 1.0)}
        if m == "parede" and k > 3:
            vals = {a: b * (1.0 + disp) for a, b in vals.items()}
        rows = dict((a, "%.6f" % b) for a, b in vals.items())
        rows.update({"prefill_tokens": str(tokens_prompt), "decode_passos": str(decode), "experts_chamadas_ref": str(ref),
                     "experts_chamadas_grade": str((tokens_prompt + decode) * CAMADAS if grade is None else grade)})
        if m == "eventos":
            rows["eventos_falhas"] = "0"
        for a, b in rows.items():
            r += "%s\t%d\t%s\t%d\t%s\t%s\n" % (perfil, k, m, desc, a, b)
    for a, b in zip(("gemv_chave", "gemv_expert_chave", "experts_grade_chave", "experts_grade_explicita"), chaves):
        r += "%s\t0\tgeral\t0\t%s\t%s\n" % (perfil, a, b)
    open(pref + ".resumo.tsv", "w").write(r)
    return veredito


def valida(pasta, vered=None, chaves_efetivas="/".join(CHAVES), ruim=None, perfis=PERFIS):
    vered = vered or {}
    linhas = ["G14-VALIDADE v1", "estado=VALIDA", "rc=0", "chaves_efetivas=" + chaves_efetivas]
    for pf in PERFIS:
        linhas.append("veredito_%s=%s" % (pf, vered.get(pf, "VALIDO")))
    for pf in perfis:
        for tb in ("fases", "lotes", "resumo"):
            h = sha_arquivo(os.path.join(pasta, "perfil-%s.%s.tsv" % (pf, tb)))
            linhas.append("%s_%s_sha256=%s" % (pf, tb, ("0" * 64) if ruim == (pf, tb) else h))
    open(os.path.join(pasta, "validade-g14.txt"), "w").write("\n".join(linhas + ["FIM-VALIDADE"]) + "\n")


def _saida(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = fn(*a)
    return buf.getvalue(), r


def autoteste():
    global contextlib
    import contextlib as _c
    contextlib = _c
    import tempfile
    # --- as constantes do criterio ---
    assert abs(F_MIN - (1 - 1 / 1.15)) < 1e-15 and TETO_MIN == 1.15 and MARGEM == 1.5 and R1_MAX == 1.05 and R2_MAX == 0.15 and DISP == 0.10 and CAMADAS == 40
    # --- ordem(): piso, A so estimado, margem, fronteiras exatas ---
    assert ordem(0.01, 0.02, 0.01)[0] == "NENHUM"
    assert ordem(0.30, 0.31, 0.05) == ("A", "B abaixo do piso")
    assert ordem(0.02, 0.03, 0.30)[0] == "B"
    assert ordem(F_MIN, F_MIN, 0.0)[0] == "A"                                  # exatamente no piso passa
    assert ordem(F_MIN - 1e-6, F_MIN - 1e-6, 0.0)[0] == "NENHUM"               # logo abaixo, nao
    assert ordem(0.0, 0.0, F_MIN)[0] == "B" and ordem(0.0, 0.0, F_MIN - 1e-6)[0] == "NENHUM"
    assert ordem(0.10, 0.20, 0.01)[0] == "SEM ORDEM"                           # A so passa com G2 estimado e B abaixo
    assert ordem(0.10, 0.20, 0.30)[0] == "B"                                   # A so estimado, B passa e B >= 1,5 x A(hi)
    assert ordem(0.10, 0.20, 0.25)[0] == "SEM ORDEM"                           # B < 1,5 x A(hi)
    assert ordem(0.30, 0.30, 0.20)[0] == "A"                                   # A = 1,5 B exato
    assert ordem(0.30, 0.30, 0.2001)[0] == "SEM ORDEM"                         # logo abaixo de 1,5x
    assert ordem(0.20, 0.30, 0.30)[0] == "SEM ORDEM"                           # B = 1,0 x A(hi)
    assert ordem(0.20, 0.20, 0.30)[0] == "B"                                   # B = 1,5 x A exato
    assert ordem(0.20, 0.20, 0.2999)[0] == "SEM ORDEM"
    assert ordem(0.40, 0.45, 0.30)[0] == "SEM ORDEM"                           # as duas passam, A = 1,33 B
    assert abs(teto(F_MIN) - 1.15) < 1e-9 and abs(teto(0.5) - 2.0) < 1e-12 and teto(1.0) == float("inf")
    # --- combina(): mesma classe, discordancia, NAO DECIDE ---
    assert combina(("A", "x"), ("A", "y"))[0] == "A" and combina(("B", "x"), ("A", "y"))[0] == "NAO DECIDE" and "discordam" in combina(("B", "x"), ("A", "y"))[1]
    assert combina(("NAO DECIDE", "r"), ("A", "y"))[0] == "NAO DECIDE" and combina(("A", "y"), ("NAO DECIDE", "r"))[0] == "NAO DECIDE"
    assert combina(("SEM ORDEM", "x"), ("SEM ORDEM", "y"))[0] == "SEM ORDEM" and combina(("NENHUM", "x"), ("NENHUM", "y"))[0] == "NENHUM"
    # --- fixture e numeros: T=1000 em 10 chamadas (100 ms/token), K=600, est=500, lanc=100, sobe=50, P=100, cpu=50 ---
    # G1=100 (10%), G2 estimado 500 / bruto 600, G3 estimado = 600+50-500 = 150 (15%), G3 bruto = 50 (5%), G4 = 50, G5 = 1000-100-650-50 = 200 (R2 = 20%: FALHA)
    # para um perfil valido a R2 tem de passar: nao atribuido 15%: exclusivo = K + sobe + cpu + P = 800 (+ o resto), logo T = 800/0,85
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for pf in PERFIS:
            fixture(pasta, pf, T=800.0 / 0.85, K=600.0, est=500.0, lanc=100.0, sobe=50.0, P=100.0, cpu=50.0)
        valida(pasta)
        for pf in PERFIS:
            assert perfil_valido(pasta, pf) == (True, "ok"), perfil_valido(pasta, pf)
        pref = os.path.join(pasta, "perfil-p2")
        c = caso(pref, "decode")
        assert c is not None and abs(c["n_tok"] - DECODE_PASSOS) < 1e-9 and abs(c["ge"]["r2_frac"] - 0.15) < 1e-5, c
        lo, hi, fb, g2e, g2b = frac(c)
        T = 800.0 / 0.85
        assert abs(fb - 100.0 / T) < 1e-6 and abs(hi - 150.0 / T) < 1e-6 and abs(lo - 50.0 / T) < 1e-6 and abs(g2e - 500.0 / T) < 1e-6 and abs(g2b - 600.0 / T) < 1e-6, (lo, hi, fb)
        assert c["ge"]["G3k_lancar_e_esperar_kernels"] == 100.0 and c["ge"]["G3o_aloca_sobe_baixa_sync"] == 50.0, c["ge"]
        assert c["ops"]["kernel"] == 400 and c["ops"]["sobe"] == 50 and c["n_tok"] == DECODE_PASSOS
        assert abs(c["tok_ms"] - T / DECODE_PASSOS) < 1e-3 and abs(c["desl_ms"] - 62.5) < 1e-9, c["tok_ms"]
        v = veredito_caso(c)
        assert v[0] == "SEM ORDEM", v          # fb = 10,6%, A so estimado a 15,9% mas piso 13,04%: B abaixo do piso
        out, dec = _saida(decide, pasta)
        assert "LANCAMENTOS POR TOKEN (parede): kernels 25.0" in out and "FORA DO KERNEL:" in out and "DECISAO (decode, p2 e p4 juntos): SEM ORDEM" in out, out
        assert "teto pratico (50% da parcela, so relato)" in out and "referencia da G13 (decode medio, sem sonda) 18.74 ms" in out, out
        assert "TETO A (G3 inteira a zero)" in out and "TETO B (G1 inteira a zero)" in out and "ORDEM NO PREFILL (so relato, nao decide): p2=SEM ORDEM, p4=SEM ORDEM, p3=SEM ORDEM" in out, out
    # --- cenarios completos pela CLI de decisao ---
    def cena(**kw):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = os.path.join(tmp, "r")
            ve = kw.pop("vered", None); ce = kw.pop("chaves_efetivas", "/".join(CHAVES)); ruim = kw.pop("ruim", None); alt = kw.pop("alt", {})
            for pf in PERFIS:
                fixture(pasta, pf, **dict(dict(T=1000.0, K=500.0, est=450.0, lanc=50.0, sobe=50.0, P=100.0, cpu=50.0), **dict(kw, **alt.get(pf, {}))))
            valida(pasta, ve, ce, ruim)
            out, dec = _saida(decide, pasta)
        return out, dec
    # A domina: G3 = 500+50-450 = 100... aumenta a parcela de lancamento: K=700, est=300 => G3 = 450 (45%), G1 = 10%: A (R2: exclusivo 700+50+50+100 = 900, T=1000 => 10%)
    out, dec = cena(K=700.0, est=300.0, lanc=50.0)
    assert dec[0] == "A" and "DECISAO (decode, p2 e p4 juntos): A" in out and "CASO p2/decode: A" in out and "CASO p4/decode: A" in out, out
    # B domina: copia 40% no passo, lancamento pequeno
    out, dec = cena(K=400.0, est=380.0, lanc=20.0, P=400.0, sobe=20.0)
    assert dec[0] == "B" and "CASO p2/decode: B" in out, out
    # as duas passam e A < 1,5 B: sem ordem; nenhum passa: NENHUM
    out, dec = cena(K=600.0, est=300.0, lanc=50.0, P=250.0, sobe=20.0)    # G3 = 320 (32%), lo: 320-50=270? (bruto = 350) G3b = 270, G1 = 250
    assert dec[0] == "SEM ORDEM", (dec, out)
    out, dec = cena(K=700.0, est=680.0, lanc=20.0, P=20.0, sobe=10.0, cpu=130.0)
    assert dec[0] == "NENHUM", (dec, out[-600:])
    # p2 e p4 discordam: p4 com copia grande
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, alt={"p4": dict(K=400.0, est=380.0, lanc=20.0, P=400.0, sobe=20.0)})
    assert dec[0] == "NAO DECIDE" and "discordam" in dec[1], dec
    # R1 fora (1,0501), na fronteira (1,05) passa
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, r1=1.0501)
    assert dec[0] == "NAO DECIDE" and "R1 falhou" in dec[1], dec
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, r1=1.05)
    assert dec[0] == "A", dec
    # R2 fora (16% nao atribuido): T=1000, exclusivo = 840
    out, dec = cena(K=640.0, est=300.0, lanc=50.0, P=100.0, sobe=50.0, cpu=50.0)
    assert dec[0] == "NAO DECIDE" and "R2 falhou" in dec[1], dec
    # dispersao entre as duas medidas de parede (decode_s): 10% passa, acima NAO DECIDE
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, disp=0.1111, r1=0.95)           # |a-b|/media = 0,1111/1,0556 = 10,5%
    assert dec[0] == "NAO DECIDE" and "dispersao" in dec[1], dec
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, disp=0.10, r1=0.95)             # 0,1/1,05 = 9,5%
    assert dec[0] == "A", dec
    # perfil p4 SEM PROVA (veredito) = sem decisao; p3 SEM PROVA nao impede o decode, so o relato do p3
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, vered={"p4": "SEM PROVA"})
    assert dec[0] == "SEM PROVA" and "CASO p4/decode: SEM PROVA" in out, (dec, out)
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, vered={"p3": "SEM PROVA"})
    assert dec[0] == "A" and "CASO p3/prefill_resto: SEM PROVA" in out, (dec, out)
    # chaves efetivas erradas (validade, tabela), hash, caminho: SEM PROVA
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, chaves_efetivas="v2a/v1/grade")
    assert dec[0] == "SEM PROVA" and "chaves efetivas registradas na validade" in out, out
    for ch in (("v1", "v2a", "grade", "false"), ("v2a", "v1", "grade", "false"), ("v2a", "v2a", "ref", "false"), ("v2a", "v2a", "grade", "true")):
        out, dec = cena(K=700.0, est=300.0, lanc=50.0, chaves=ch)
        assert dec[0] == "SEM PROVA" and "chaves efetivas na tabela" in out, (ch, out)
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, ruim=("p2", "fases"))
    assert dec[0] == "SEM PROVA" and "hash da tabela fases" in out, out
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, ref=1)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out, out
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, grade=123)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out, out
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, n_pedidos=6)
    assert dec[0] == "SEM PROVA" and "pedidos no resumo" in out, out
    # eventos com falha: perfil valido mas sem G2 => NAO DECIDE
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for pf in PERFIS:
            fixture(pasta, pf, T=1000.0, K=700.0, est=300.0, lanc=50.0, sobe=50.0, P=100.0, cpu=50.0)
        for pf in ("p2",):
            pr = os.path.join(pasta, "perfil-%s.resumo.tsv" % pf)
            s = open(pr).read().replace("eventos\t0\teventos_falhas\t0", "eventos\t0\teventos_falhas\t2")
            open(pr, "w").write(s)
        valida(pasta)
        out, dec = _saida(decide, pasta)
        assert dec[0] == "NAO DECIDE" and "falta parede ou eventos validos" in dec[1], (dec, out)
        # tabela adulterada depois da validade: hash nao confere; ausencia de validade
        with open(os.path.join(pasta, "perfil-p4.resumo.tsv"), "a") as f:
            f.write("x\n")
        out, dec = _saida(decide, pasta)
        assert dec[0] == "SEM PROVA", (dec, out)
        os.remove(os.path.join(pasta, "validade-g14.txt"))
        out, dec = _saida(decide, pasta)
        assert dec[0] == "SEM PROVA" and "validade-g14.txt ausente" in out, out
    # chave efetiva duplicada ou ausente na tabela (validade refeita): SEM PROVA, "sem as chaves efetivas"
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for modo in ("duplicada", "ausente"):
            for pf in PERFIS:
                fixture(pasta, pf, T=1000.0, K=700.0, est=300.0, lanc=50.0, sobe=50.0, P=100.0, cpu=50.0)
            pr = os.path.join(pasta, "perfil-p2.resumo.tsv")
            linhas = open(pr).read().split("\n")
            alvo = [l for l in linhas if l.split("\t")[4:5] == ["gemv_chave"]]
            assert len(alvo) == 1, alvo
            if modo == "duplicada":
                linhas.insert(linhas.index(alvo[0]), alvo[0])
            else:
                linhas.remove(alvo[0])
            open(pr, "w").write("\n".join(linhas))
            valida(pasta)
            okp, motp = perfil_valido(pasta, "p2")
            assert okp is False and "sem as chaves efetivas" in motp, (modo, okp, motp)
            out, dec = _saida(decide, pasta)
            assert dec[0] == "SEM PROVA", (modo, dec, out)
    # linha curta e coluna excedente no resumo: ValueError, sem excecao solta
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for pf in PERFIS:
            fixture(pasta, pf, T=1000.0, K=700.0, est=300.0, lanc=50.0, sobe=50.0, P=100.0, cpu=50.0)
        for ruim_txt in ("p2\t1\tparede\n", "p2\t1\tparede\t0\tdecode_s\t1\textra\n"):
            for pf in PERFIS:
                fixture(pasta, pf, T=1000.0, K=700.0, est=300.0, lanc=50.0, sobe=50.0, P=100.0, cpu=50.0)
            with open(os.path.join(pasta, "perfil-p2.resumo.tsv"), "a") as f:
                f.write(ruim_txt)
            valida(pasta)
            out, dec = _saida(decide, pasta)
            assert dec[0] == "SEM PROVA" and "tabela ilegivel" in out, out
            okp, motp = perfil_valido(pasta, "p2")     # direto: a validade do perfil devolve a recusa, sem excecao solta
            assert okp is False and "tabela ilegivel" in motp, (okp, motp)
        try:
            le(os.path.join(pasta, "perfil-p2.resumo.tsv"))
        except ValueError:
            pass
        else:
            raise AssertionError("le() aceitou linha mal formada")
        # CLI: tabela ausente e codigo de saida
        out, rc = _saida(main, ["x", "decide", os.path.join(pasta, "nao-existe")])
        assert rc == 0 and "SEM PROVA" in out, (rc, out)    # perfis ausentes viram SEM PROVA por perfil, sem excecao
    # --- referencia da G13 e relato (nao decide): passo sem sonda fora de 15% e avisado ---
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for pf in PERFIS:
            fixture(pasta, pf, T=1000.0, K=700.0, est=300.0, lanc=50.0, sobe=50.0, P=100.0, cpu=50.0)
        valida(pasta)
        out, dec = _saida(decide, pasta)
        assert "relato: referencia da G13" in out and "ATENCAO: fora de 15%" in out and dec[0] == "A", out     # passo sem sonda = 1000/16 = 62,5 ms
    # --- cobertura e tempos obrigatorios (rev-1 P2) e contadores contra as constantes (rev-2 P3) ---
    def adultera(perfil, f_fases=None, f_resumo=None, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = os.path.join(tmp, "r")
            for pf in PERFIS:
                fixture(pasta, pf, T=1000.0, K=700.0, est=680.0, lanc=20.0, sobe=10.0, P=20.0, cpu=130.0, **(kw if pf == perfil else {}))
            for f, fn in (("fases", f_fases), ("resumo", f_resumo)):
                if fn:
                    cam = os.path.join(pasta, "perfil-%s.%s.tsv" % (perfil, f))
                    cab, *ls = open(cam).read().split("\n")
                    open(cam, "w").write("\n".join([cab] + [l2 for l2 in (fn(l.split("\t")) for l in ls if l) if l2]) + "\n")
            valida(pasta)
            out, dec = _saida(decide, pasta)
            return out, dec, perfil_valido(pasta, perfil)
    out, dec, pv = adultera("p2")
    assert dec[0] == "NENHUM" and pv == (True, "ok"), (dec, pv)             # fixture integra segue em NENHUM
    out, dec, pv = adultera("p3")
    assert pv == (True, "ok"), pv

    def tira(pred):
        return lambda c: None if pred(c) else "\t".join(c)

    def troca(pred, idx, novo):
        return lambda c: "\t".join(c[:idx] + [novo] + c[idx + 1:]) if pred(c) else "\t".join(c)
    # fases: cada coluna do TSV de fases: 0 perfil 1 pedido 2 modo 3 descartado 4 fase 6 componente 7 operacao
    casos_f = {
        "pedido de parede inteiro": tira(lambda c: c[1] == "5"),
        "pedido de eventos inteiro": tira(lambda c: c[1] == "6"),
        "token do decode": tira(lambda c: c[1] == "5" and c[4] == "decode" and c[7] == "token"),
        "kernel do prefill_resto (parede)": tira(lambda c: c[1] == "5" and c[4] == "prefill_resto" and c[7] == "kernel"),
        "kernel do decode (eventos)": tira(lambda c: c[1] == "3" and c[4] == "decode" and c[7] == "kernel"),
        "soma_ms NaN": troca(lambda c: c[1] == "5" and c[4] == "decode" and c[7] == "token", 10, "nan"),
        "soma_ms inf": troca(lambda c: c[1] == "5" and c[4] == "decode" and c[7] == "token", 10, "inf"),
    }
    for nome, fn in casos_f.items():
        out, dec, pv = adultera("p2", f_fases=fn)
        assert pv[0] is False and "cobertura incompleta" in pv[1] and dec[0] == "SEM PROVA" and "CASO p2/decode: SEM PROVA" in out, (nome, pv, dec)
    # --- celulas DENTRO de cada pedido (rev-1 P2 da rodada 269): a fixture tem duas celulas de kernel (camada 0 e 1) de custos diferentes; coluna 5 = camada, 9 = n, 17 = ker_n ---
    kern = lambda c, ped, fase, cam: c[1] == ped and c[4] == fase and c[7] == "kernel" and c[5] == cam
    dup = lambda pred: (lambda c: "\t".join(c) + "\n" + "\t".join(c) if pred(c) else "\t".join(c))
    casos_c = [("celula de kernel de parede (decode)", "p2", tira(lambda c: kern(c, "5", "decode", "0")), "celulas de kernel"),
               ("celula de kernel de parede (prefill_resto, a de custo alto)", "p2", tira(lambda c: kern(c, "5", "prefill_resto", "1")), "celulas de kernel"),
               ("celula de kernel de parede na medida de referencia", "p4", tira(lambda c: kern(c, "2", "decode", "1")), "celulas de kernel"),
               ("celula de kernel de eventos (decode)", "p2", tira(lambda c: kern(c, "6", "decode", "0")), "celulas de kernel"),
               ("celula de kernel de eventos (prefill_resto)", "p4", tira(lambda c: kern(c, "3", "prefill_resto", "1")), "celulas de kernel"),
               ("celula de kernel de parede do p3", "p3", tira(lambda c: kern(c, "2", "decode", "0")), "celulas de kernel"),
               ("celula de kernel de eventos do p3", "p3", tira(lambda c: kern(c, "3", "prefill_resto", "1")), "celulas de kernel"),
               ("contagem divergente na parede", "p2", troca(lambda c: kern(c, "5", "decode", "0"), 9, "199"), "celulas de kernel"),
               ("contagem divergente nos eventos (n e ker_n juntos)", "p4", lambda c: "\t".join(c[:9] + ["199"] + c[10:17] + ["199"]) if kern(c, "6", "decode", "1") and c[2] == "eventos" else "\t".join(c), "celulas de kernel"),
               ("contagem divergente no p3", "p3", troca(lambda c: kern(c, "2", "prefill_resto", "1"), 9, "201"), "celulas de kernel"),
               ("eventos com ker_n menor que n (amostragem incompleta)", "p2", troca(lambda c: kern(c, "3", "decode", "1"), 17, "199"), "amostragem incompleta"),
               ("eventos do p3 com ker_n menor que n", "p3", troca(lambda c: kern(c, "3", "decode", "0"), 17, "1"), "amostragem incompleta"),
               ("celula de kernel duplicada na parede", "p2", dup(lambda c: kern(c, "5", "decode", "0")), "duplicada"),
               ("celula de kernel duplicada nos eventos", "p4", dup(lambda c: kern(c, "6", "prefill_resto", "1")), "duplicada"),
               ("celula de token duplicada", "p2", dup(lambda c: c[1] == "5" and c[4] == "decode" and c[7] == "token"), "duplicada"),
               ("token de parede com n fora dos passos de decode", "p2", troca(lambda c: c[1] == "5" and c[4] == "decode" and c[7] == "token", 9, "10"), "chamadas de token"),
               ("token de parede com n fora dos tokens de prefill", "p4", troca(lambda c: c[1] == "2" and c[4] == "prefill_resto" and c[7] == "token", 9, "53"), "chamadas de token"),
               ("token de eventos ausente", "p2", tira(lambda c: c[1] == "6" and c[4] == "decode" and c[7] == "token"), "chamadas de token"),
               ("token de eventos com n errado", "p4", troca(lambda c: c[1] == "3" and c[4] == "prefill_resto" and c[7] == "token", 9, "9"), "chamadas de token"),
               ("token do p3 com n errado", "p3", troca(lambda c: c[1] == "3" and c[4] == "decode" and c[7] == "token", 9, "15"), "chamadas de token")]
    for nome, pf, fn, trecho in casos_c:
        out, dec, pv = adultera(pf, f_fases=fn)
        assert pv[0] is False and "cobertura incompleta" in pv[1] and trecho in pv[1] and (dec[0] == "SEM PROVA" or pf == "p3"), (nome, pv, dec)      # o p3 so alimenta o relato: a decisao vem de p2 e p4
        assert dec[0] not in ("A", "B") and ("CASO %s/decode: SEM PROVA" % pf) in out, (nome, out)
    out, dec, pv = adultera("p2", f_fases=tira(lambda c: c[4] == "decode" and c[7] == "kernel"))      # nenhuma celula de kernel em nenhuma medida: referencia vazia nao vale
    assert pv[0] is False and "sem kernel" in pv[1] and dec[0] == "SEM PROVA", (pv, dec)
    # o p3 compara as suas unicas medidas (parede 2 x eventos 3) e o p2 tem de seguir integro com as celulas intactas
    out, dec, pv = adultera("p3")
    assert pv == (True, "ok"), pv
    out, dec, pv = adultera("p3", f_fases=tira(lambda c: c[1] == "2"))
    assert pv[0] is False and "cobertura incompleta" in pv[1], pv
    # resumo: colunas 1 pedido 2 modo 3 descartado 4 chave 5 valor
    for chave in ("decode_s", "prefill_resto_s"):
        for pedido, modo in (("2", "parede"), ("5", "parede"), ("4", "desligado"), ("7", "desligado")):
            alvo = lambda c, chave=chave, pedido=pedido: c[1] == pedido and c[4] == chave
            for rot, fn in (("ausente", tira(alvo)), ("NaN", troca(alvo, 5, "nan")), ("Inf", troca(alvo, 5, "inf")), ("zero", troca(alvo, 5, "0")), ("negativo", troca(alvo, 5, "-1.0")), ("lixo", troca(alvo, 5, "NA"))):
                out, dec, pv = adultera("p2", f_resumo=fn)
                assert pv[0] is False and dec[0] == "SEM PROVA" and "SEM PROVA" in out, (chave, pedido, modo, rot, pv, dec)
                assert dec[0] not in ("A", "B"), (chave, pedido, rot)
    out, dec, pv = adultera("p3", f_resumo=tira(lambda c: c[1] == "2" and c[4] == "decode_s"))
    assert pv[0] is False and "decode_s" in pv[1], pv
    out, dec, pv = adultera("p3", f_resumo=troca(lambda c: c[1] == "4" and c[4] == "prefill_resto_s", 5, "nan"))
    assert pv[0] is False, pv
    # numero de medidas por modo: uma a menos ou a mais (pedido 5 parede vira desligado: 1 parede, 3 desligados)
    out, dec, pv = adultera("p2", f_resumo=troca(lambda c: c[1] == "5", 2, "desligado"))
    assert pv[0] is False and "medida(s) de parede" in pv[1], pv
    out, dec, pv = adultera("p3", f_resumo=troca(lambda c: c[1] == "4", 2, "parede"))
    assert pv[0] is False and "medida(s)" in pv[1], pv
    # A/B decidido com K=700/est=300 (perfil integro) continua A, e as fronteiras R1 e dispersao ficam como estavam
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, r1=1.05)
    assert dec[0] == "A", dec
    # contadores contra as constantes: decode=8 coerente com o contador (rev-2), prompt de outro tamanho, p3 com 2217
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, decode=8)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out and "decode_passos=8" in out, out
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, tokens_prompt=54)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out, out
    out, dec = cena(K=700.0, est=300.0, lanc=50.0, alt={"p4": dict(tokens_prompt=37), "p2": dict(tokens_prompt=53), "p3": dict(tokens_prompt=2217)})
    assert dec[0] == "A", dec
    # --- helpers de medida ---
    assert num("NA") is None and num("1.5") == 1.5 and mediana([1.0, 3.0, None]) == 2.0 and mediana([]) is None
    d = {1: {"decode_s": "10"}, 2: {"decode_s": "10.5"}, 3: {"decode_s": "10"}}
    m = {1: ("desligado", True), 2: ("parede", False), 3: ("desligado", False)}
    assert abs(razao(d, m, "decode_s", "parede") - 1.05) < 1e-12
    d = {2: {"decode_s": "10"}, 5: {"decode_s": "11"}}; m = {2: ("parede", False), 5: ("parede", False)}
    assert abs(dispersao(d, m, "decode_s", "parede") - 1.0 / 10.5) < 1e-12 and dispersao({2: {"decode_s": "10"}}, {2: ("parede", False)}, "decode_s", "parede") is None
    print("autoteste ok")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
