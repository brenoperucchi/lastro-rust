#!/usr/bin/env python3
"""Analisador das tabelas do G15 (so biblioteca padrao; rodar com `python3 -I`). Criterio: CRITERIO.md ao lado.
Uso: analisa-g15.py resumo <prefixo>          (le <prefixo>.fases.tsv, .lotes.tsv e .resumo.tsv; imprime tabelas por modo, por componente, grupos e contagem de lancamentos)
     analisa-g15.py decide <pasta-do-resultado> (valida a evidencia de cada perfil e braco, aplica R1, R2, dispersao e a REGRA DE RANQUEAMENTO DO PROXIMO GARGALO do CRITERIO.md, secao 4)
     analisa-g15.py autoteste
Constantes e regra: as do CRITERIO.md (congeladas antes dos dados). So soma, mediana, razao e a regra escrita; nenhuma conclusao fora dela. Falha fechado: toda excecao vira SEM PROVA."""
import sys, math, csv, statistics, io, collections, hashlib, os

# --- constantes do CRITERIO.md (as da G14, sem mudanca; contestaveis ANTES da janela, depois nao se mudam) ---
TETO_MIN = 1.15                      # uma frente so merece uma unidade de engenharia se tirar a parcela inteira der pelo menos 1,15x (a mesma X da G13 e da G14)
F_MIN = 1.0 - 1.0 / TETO_MIN         # a mesma condicao como fracao do passo (0,1304...)
MARGEM = 1.5                         # uma frente precede a outra se a fracao dela e pelo menos 1,5x a da outra (a da G6/G10/G14)
R1_MAX = 1.05                        # parede/desligado
R2_MAX = 0.15                        # nao atribuido, no modo parede
DISP = 0.10                          # dispersao maxima entre as duas medidas do mesmo modo (p2 e p4)
REALIZAVEL = 0.5                     # so RELATO: teto pratico = fracao realizavel da parcela
DESVIO_REF = 0.15                    # so RELATO: aviso se um passo sem sonda fugir da referencia (G14 ou controle) em mais de 15%
CAMADAS = 40
DECODE_PASSOS = 16
PERFIS = ("p2", "p4", "p3")          # braco principal (padroes novos)
CONTROLES = ("c2", "c4")             # braco de controle (ref/ref), so relato
BRACOS = {"p2": ("principal", "p2", "perfil-p2"), "p4": ("principal", "p4", "perfil-p4"), "p3": ("principal", "p3", "perfil-p3"),
          "c2": ("controle", "p2", "controle-p2"), "c4": ("controle", "p4", "controle-p4")}   # id -> (braco, prompt, prefixo dos arquivos)
PEDIDOS = {"p2": 7, "p4": 7, "p3": 4}
TOKENS_PROMPT = {"p2": 53, "p4": 37, "p3": 2217}      # tokens do prompt de cada perfil (roteiro; prefill_tokens do resumo tem de ser este)
MEDIDAS = {"p2": 2, "p4": 2, "p3": 1}                 # medidas nao descartadas por modo (parede, eventos, desligado)
FASES_OBRIG = ("prefill_resto", "decode")
# chaves efetivas de cada braco, na ordem das linhas gerais do resumo: braco, rascunho, copia, fios, denso, experts, agrupamento, agrupamento explicito
CHAVES_TAB = ("braco", "rascunho_chave", "cache_chave", "cache_fios", "gemv_chave", "gemv_expert_chave", "experts_grade_chave", "experts_grade_explicita")
CHAVES = {"principal": ("fixo", "paralelo", "3", "v2a", "v2a", "grade", "false"), "controle": ("ref", "ref", "3", "v2a", "v2a", "grade", "false")}
# operacoes de GPU por token de DECODE (contagem exata da unidade A: `rascunho_fixo::contagem_decode`, confirmada nas janelas A, AB-JUNTAS e G14), por braco
OPS_TOKEN = {"principal": {"kernel": 972, "aloca": 0, "sobe": 182, "baixa": 253, "sync": 40}, "controle": {"kernel": 972, "aloca": 372, "sobe": 262, "baixa": 333, "sync": 40}}
FATIA_BYTES = 1114112                # so para os fixtures do autoteste (fatia de expert do Groot)
# referencias so de RELATO (ms por token SEM sonda, medianas dos desligados): G14 (ref/ref, 17/11) e as razoes da janela AB-JUNTAS (18/11)
REF_G14_MS = {("p2", "decode"): 18.70, ("p4", "decode"): 18.69, ("p3", "decode"): 19.01, ("p2", "prefill_resto"): 36.34, ("p4", "prefill_resto"): 31.83, ("p3", "prefill_resto"): 48.86}
REF_AB_RAZAO = {("decode", "p2"): 1.286, ("decode", "p4"): 1.283, ("prefill_resto", "p2+p4"): 1.409, ("prefill_resto", "p3"): 1.469}
SUB_PEDIR = ("cache_memcpy", "cache_h2d", "cache_espera", "cache_sync")
OPS_GPU = ("kernel", "aloca", "sobe", "baixa", "sync")
FRENTES = ("C", "L", "O", "B", "R")
NOME_FRENTE = {"C": "execucao dos kernels (G2)", "L": "lancar e esperar kernels (G3k)", "O": "aloca, sobe, baixa e sync fora dos kernels (G3o)", "B": "copia de experts e cache (G1)", "R": "CPU marcada: roteamento e somas (G4)"}
OPS_DA_FRENTE = {"C": ("kernel",), "L": ("kernel",), "O": ("aloca", "sobe", "baixa", "sync"), "B": ("cache_pedir",), "R": ("cpu",)}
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


def ops_ms(fases, par, fase):
    """Mediana, entre os pedidos de parede, do tempo (ms, soma sobre camadas e componentes) de cada operacao na fase: kernel, aloca, sobe, baixa, sync, cache_pedir (inclusivo) e cpu."""
    por = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in fases:
        p = int(r["pedido"])
        if p in par and r["modo"] == "parede" and r["fase"] == fase:
            por[p][r["operacao"]] += float(r["soma_ms"])
    return {o: (mediana([por[p].get(o, 0.0) for p in par]) or 0.0) for o in OPS_GPU + ("cpu", "cache_pedir")}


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
            "desl_ms": passo_desligado_ms(d, meta, fase), "opms": {k: v / nt for k, v in ops_ms(fases, par, fase).items()}}


def fracoes(c):
    """Fracoes do passo de parede de cada frente, (baixa, alta): C = G2 (baixa com G2 estimado, alta com G2 bruto); L = G3k (baixa com G2 bruto, alta com G2 estimado);
    O = G3o; B = G1; R = G4 (as tres ultimas nao dependem de G2: baixa = alta). Como G2 + G3k e o tempo de parede dos kernels, os extremos de C e de L se compensam."""
    t = c["ge"]["token_ms"]
    return {"C": (c["ge"]["G2_execucao_de_kernel"] / t, c["gb"]["G2_execucao_de_kernel"] / t),
            "L": (c["gb"]["G3k_lancar_e_esperar_kernels"] / t, c["ge"]["G3k_lancar_e_esperar_kernels"] / t),
            "O": (c["ge"]["G3o_aloca_sobe_baixa_sync"] / t,) * 2,
            "B": (c["ge"]["G1_copia_de_experts"] / t,) * 2,
            "R": (c["ge"]["G4_cpu_marcada"] / t,) * 2}


def ordem_n(f):
    """Regra de ranqueamento do proximo gargalo (CRITERIO.md secao 4), generalizacao exata da regra A/B da G14 para cinco frentes. `f` = {frente: (baixa, alta)}.
    Passam o piso as frentes com alta >= F_MIN ('contendem'); uma contende 'a seco' se a baixa tambem >= F_MIN. O LIDER e a frente a seco de maior baixa; ele vence se a baixa dele e pelo
    menos MARGEM vezes a ALTA de cada outra que contende; senao SEM ORDEM. Devolve (classe, motivo), classe em C, L, O, B, R, NENHUM, SEM ORDEM."""
    cont = {k: v for k, v in f.items() if v[1] >= F_MIN - EPS}
    if not cont:
        return "NENHUM", "nenhuma frente passa o piso de %.2fx" % TETO_MIN
    secos = sorted(k for k, v in cont.items() if v[0] >= F_MIN - EPS)
    if not secos:
        return "SEM ORDEM", "as frentes %s so passam o piso com o extremo favoravel de G2" % "".join(sorted(cont))
    lider = max(secos, key=lambda k: (cont[k][0], k))
    for k in sorted(cont):
        if k != lider and cont[lider][0] < MARGEM * cont[k][1] - EPS:
            return "SEM ORDEM", "%s e %s dentro de %.1fx uma da outra" % (lider, k, MARGEM)
    outros = "".join(sorted(k for k in cont if k != lider))
    return lider, ("unica acima do piso" if not outros else "%s >= %.1fx de cada outra acima do piso (%s)" % (lider, MARGEM, outros))


def teto(f):
    return 1.0 / (1.0 - f) if f < 1.0 else float("inf")


def veredito_caso(c):
    """(classe, motivo) do caso: NAO DECIDE se R1, R2 ou a dispersao falham; senao `ordem_n`."""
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
    return ordem_n(fracoes(c))


def alvos(c, frente, n=5):
    """Maiores (componente, operacao) da frente (modo parede), ms/token, so RELATO: onde dentro do grupo esta o tempo. Devolve (lista, soma da frente em ms/token)."""
    ops = OPS_DA_FRENTE[frente]
    lin = sorted(((k, v) for k, v in c["comp"].items() if k[1] in ops), key=lambda kv: -kv[1][0])
    return lin[:n], sum(v[0] for k, v in lin)


def relata_caso(rotulo, perfil, fase, c, v):
    """Imprime o caso e devolve (classe, motivo). `rotulo` = p2, c2 etc.; `perfil` = o prompt (p2, p4, p3)."""
    print("== CASO %s/%s: ms por token (mediana dos pedidos de parede nao descartados), %d chamada(s) do modelo" % (rotulo, fase, c["n_tok"]))
    t = c["tok_ms"]
    desl = c["desl_ms"]
    print("passo de parede %.2f ms/token; sem sonda %s ms/token; R1 parede/desligado = %s" % (t, "n/d" if desl is None else "%.2f" % desl, "n/d" if c["r1"] is None else "%.3f" % c["r1"]))
    ref = REF_G14_MS.get((perfil, fase))
    if desl is not None and ref:
        dev = abs(desl - ref) / ref
        print("relato: referencia da G14 (ref/ref, sem sonda, 17/11) %.2f ms; este passo difere %.1f%% (G14/este = %.3fx)%s" % (ref, 100 * dev, ref / desl, "  ATENCAO: fora de %.0f%%" % (100 * DESVIO_REF) if dev > DESVIO_REF and rotulo.startswith("c") else ""))
    print("grupo | ms/token (G2 estimado) | % do passo | ms/token (G2 bruto) | % do passo")
    for k in ("G1_copia_de_experts", "G2_execucao_de_kernel", "G3_lancamento_espera_copias_pequenas", "G3k_lancar_e_esperar_kernels", "G3o_aloca_sobe_baixa_sync", "G4_cpu_marcada", "G5_nao_atribuido"):
        x, y = c["ge"][k] / c["n_tok"], c["gb"][k] / c["n_tok"]
        print("%s | %.2f | %.1f | %.2f | %.1f" % (k, x, 100 * x / t, y, 100 * y / t))
    print("R2 (nao atribuido, parede): %.1f%%; dispersao parede %s, desligado %s" % (100 * c["ge"]["r2_frac"], "n/d" if c["disp_parede"] is None else "%.1f%%" % (100 * c["disp_parede"]), "n/d" if c["disp_desl"] is None else "%.1f%%" % (100 * c["disp_desl"])))
    o = c["ops"]; nt = c["n_tok"]
    gpu = sum(o[x] for x in OPS_GPU)
    print("LANCAMENTOS POR TOKEN (parede): kernels %.1f, aloca %.1f, sobe %.1f, baixa %.1f, sync %.1f; operacoes de GPU %.1f; cache_pedir %.1f; trechos de CPU marcados %.1f" % (
        o["kernel"] / nt, o["aloca"] / nt, o["sobe"] / nt, o["baixa"] / nt, o["sync"] / nt, gpu / nt, o["cache_pedir"] / nt, o["cpu"] / nt))
    print("POR OPERACAO (parede, ms/token | % do passo): " + "; ".join("%s %.2f | %.1f" % (k, c["opms"][k], 100 * c["opms"][k] / t) for k in OPS_GPU + ("cache_pedir", "cpu")))
    fk_est = 1.0 - c["ge"]["G2_execucao_de_kernel"] / c["ge"]["token_ms"]; fk_bru = 1.0 - c["gb"]["G2_execucao_de_kernel"] / c["ge"]["token_ms"]
    print("FORA DO KERNEL: %.1f%% do passo com G2 estimado (%.1f%% com G2 bruto, limite inferior): %.2f ms de %.2f ms por token" % (100 * fk_est, 100 * fk_bru, fk_est * t, t))
    print("maiores componentes.operacao (ms/token | operacoes/token | % do passo)")
    for k in sorted(c["comp"], key=lambda k: -c["comp"][k][0])[:12]:
        ms, n = c["comp"][k]
        print("  %s.%s%s | %.2f | %.1f | %.1f" % (k[0], k[1], "*" if k[1] == "cache_pedir" else "", ms, n, 100 * ms / t))
    print("(* cache_pedir e inclusivo: ja contem cache_memcpy, cache_h2d, espera e cache_sync; nao somar)")
    f = fracoes(c)
    print("FRENTES (fracao do passo baixa a alta | teto teorico com a parcela inteira a zero | teto pratico com %.0f%%, so relato):" % (100 * REALIZAVEL))
    for k in sorted(FRENTES, key=lambda k: (-f[k][0], k)):
        lo, hi = f[k]
        print("  %s %s: %.1f%% a %.1f%% | %.3fx a %.3fx | %.3fx a %.3fx%s" % (k, NOME_FRENTE[k], 100 * lo, 100 * hi, teto(lo), teto(hi), teto(REALIZAVEL * lo), teto(REALIZAVEL * hi), "  (abaixo do piso de %.0f%%)" % (100 * F_MIN) if hi < F_MIN - EPS else ""))
    if v[0] in FRENTES:
        a, soma = alvos(c, v[0])
        print("ALVOS dentro da frente %s (so relato, ms/token de parede; a soma da frente nesta lista e %.2f ms): %s" % (v[0], soma, "; ".join("%s.%s %.2f ms (%.0f%% da lista)" % (k[0], k[1], m[0], 100 * m[0] / soma if soma else 0) for k, m in a)))
    print("CASO %s/%s: %s (%s)" % (rotulo, fase, v[0], v[1]))
    return v


def resumo(prefixo):
    r = le(prefixo + ".resumo.tsv"); fases = le(prefixo + ".fases.tsv")
    d, meta, geral = por_pedido(r)
    print("== pedidos")
    print("pedido modo descartado prefill_tok_s decode_tok_s decode_mediana_ms experts_ref experts_grade rascunho_ref rascunho_fixo pedacos_ref pedacos_paralelo hits misses bypass")
    for p in sorted(d):
        k = d[p]
        print(" ".join(str(x) for x in (p, meta[p][0], int(meta[p][1]), k.get("prefill_tok_s"), k.get("decode_tok_s"), k.get("decode_mediana_ms"), k.get("experts_chamadas_ref"), k.get("experts_chamadas_grade"), k.get("rascunho_chamadas_ref"), k.get("rascunho_chamadas_fixo"), k.get("copia_pedacos_ref"), k.get("copia_pedacos_paralelo"), k.get("cache_hits"), k.get("cache_misses"), k.get("cache_bypass"))))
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
    """validade-g15.txt: primeira linha 'G15-VALIDADE v1', ultima 'FIM-VALIDADE', chave=valor no meio. None se ausente ou malformado."""
    try:
        linhas = open(caminho, encoding="utf-8").read().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if not linhas or linhas[0] != "G15-VALIDADE v1" or linhas[-1] != "FIM-VALIDADE":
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
    """Chaves efetivas registradas em UMA linha cada pelo teste (CHAVES_TAB, na ordem): tupla de textos, ou None se ausente, duplicada ou malformada."""
    try:
        d, meta, geral = por_pedido(le(pref + ".resumo.tsv"))
    except (OSError, ValueError, UnicodeDecodeError, csv.Error):
        return None
    out = []
    for k in CHAVES_TAB:
        if len(geral.get(k, [])) != 1:
            return None
        out.append(geral[k][0])
    return tuple(out)


def contadores_ok(pref, perfil=None, braco="principal"):
    """Cada pedido: decode_passos = DECODE_PASSOS e prefill_tokens = o do perfil (se dado); prova de caminho do braco: experts() so pelo agrupamento, (tokens do prompt + passos de decode) x 40
    chamadas e nenhuma pelo ref; rascunho (n+d) x 40 chamadas SO no caminho do braco (principal fixo, controle ref); copia: so o caminho do braco (principal paralelo, com TODOS os pedacos
    divididos entre os fios; controle ref, nenhum dividido), igual as copias e aos bytes do proprio dispositivo, ao menos uma copia, e os bytes do dispositivo iguais aos transferidos pelo cache. (ok, motivo)"""
    d, meta, geral = por_pedido(le(pref + ".resumo.tsv"))
    if not d:
        return False, "resumo sem pedidos"
    par = braco == "principal"
    for p, k in sorted(d.items()):
        n, dec = num(k.get("prefill_tokens")), num(k.get("decode_passos"))
        v = {c: num(k.get(c)) for c in ("experts_chamadas_ref", "experts_chamadas_grade", "rascunho_chamadas_ref", "rascunho_chamadas_fixo", "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref",
                                       "copia_bytes_paralelo", "copia_divididos", "dispositivo_copias", "dispositivo_bytes_copiados", "cache_bytes_transferidos")}
        if None in (n, dec) or None in v.values():
            return False, "pedido %d sem contador ou sem tokens" % p
        if dec != DECODE_PASSOS or (perfil is not None and n != TOKENS_PROMPT[perfil]):
            return False, "pedido %d: decode_passos=%s prefill_tokens=%s, esperado %d e %s" % (p, k.get("decode_passos"), k.get("prefill_tokens"), DECODE_PASSOS, TOKENS_PROMPT.get(perfil, "?"))
        esp = (n + dec) * CAMADAS
        if v["experts_chamadas_ref"] != 0 or v["experts_chamadas_grade"] != esp:
            return False, "pedido %d: experts() ref=%d grade=%d, esperado ref=0 grade=%d" % (p, v["experts_chamadas_ref"], v["experts_chamadas_grade"], esp)
        er, ef = (0, esp) if par else (esp, 0)
        if (v["rascunho_chamadas_ref"], v["rascunho_chamadas_fixo"]) != (er, ef):
            return False, "pedido %d: rascunho ref=%d fixo=%d, esperado ref=%d fixo=%d (braco %s)" % (p, v["rascunho_chamadas_ref"], v["rascunho_chamadas_fixo"], er, ef, braco)
        cop, byt = v["dispositivo_copias"], v["dispositivo_bytes_copiados"]
        if par:
            ok = v["copia_pedacos_ref"] == 0 and v["copia_bytes_ref"] == 0 and v["copia_pedacos_paralelo"] == cop and v["copia_bytes_paralelo"] == byt and v["copia_divididos"] == v["copia_pedacos_paralelo"]
        else:
            ok = v["copia_pedacos_paralelo"] == 0 and v["copia_bytes_paralelo"] == 0 and v["copia_divididos"] == 0 and v["copia_pedacos_ref"] == cop and v["copia_bytes_ref"] == byt
        if not ok or cop <= 0 or byt != v["cache_bytes_transferidos"]:
            return False, "pedido %d: copia fora do caminho do braco %s (pedacos ref=%d paralelo=%d divididos=%d, bytes ref=%d paralelo=%d, dispositivo %d copias e %d bytes, cache transferiu %d bytes)" % (
                p, braco, v["copia_pedacos_ref"], v["copia_pedacos_paralelo"], v["copia_divididos"], v["copia_bytes_ref"], v["copia_bytes_paralelo"], cop, byt, v["cache_bytes_transferidos"])
    return True, "ok"


def ops_ok(pref, braco):
    """Efeito do rascunho nas operacoes de GPU por token de DECODE: em todo pedido de parede nao descartado, kernel/aloca/sobe/baixa/sync por token iguais a OPS_TOKEN[braco] (contagem exata da
    unidade A; o fixo zera a alocacao e tira 80 subidas e 80 descidas). Nao e prova de tempo, e prova de que o caminho do braco e o que foi medido. (ok, motivo)"""
    d, meta, geral = por_pedido(le(pref + ".resumo.tsv")); fases = le(pref + ".fases.tsv")
    par = sorted(p for p in d if meta[p] == ("parede", False))
    if not par:
        return False, "sem pedido de parede"
    for p in par:
        nt, ops = lancamentos(fases, {p}, "decode")
        if nt <= 0:
            return False, "pedido %d: sem chamadas de token no decode" % p
        got = {o: ops[o] / nt for o in OPS_GPU}
        if any(abs(got[o] - OPS_TOKEN[braco][o]) > 1e-9 for o in OPS_GPU):
            return False, "pedido %d: operacoes por token de decode %s, esperado %s (braco %s)" % (p, {o: round(got[o], 3) for o in OPS_GPU}, OPS_TOKEN[braco], braco)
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


def perfil_valido(pasta, ident):
    """(ok, motivo) para um id (p2, p4, p3 do principal; c2, c4 do controle): a validade da MESMA execucao diz VALIDO, as chaves efetivas da validade e da tabela sao as do braco, os hashes
    batem, o numero de pedidos e o do roteiro, os contadores de caminho e as operacoes por token de decode conferem e a cobertura esta completa."""
    braco, perfil, nome = BRACOS[ident]
    kv = le_chave_valor(os.path.join(pasta, "validade-g15.txt"))
    if kv is None:
        return False, "validade-g15.txt ausente ou malformada"
    esp_ch = "/".join(CHAVES[braco][:6])   # a validade registra as 6 chaves de ambiente (sem experts_grade_explicita, que so existe na tabela)
    chv = kv.get("chaves_efetivas" if braco == "principal" else "chaves_controle")
    if chv != esp_ch:
        return False, "chaves efetivas do braco %s registradas na validade ('%s') diferem de %s" % (braco, chv if chv is not None else "ausente", esp_ch)
    if kv.get("veredito_" + ident) != "VALIDO":
        return False, "veredito de %s e '%s', nao VALIDO" % (ident, kv.get("veredito_" + ident, "ausente"))
    pref = os.path.join(pasta, nome)
    for t in ("fases", "lotes", "resumo"):
        cam = "%s.%s.tsv" % (pref, t)
        if not os.path.isfile(cam):
            return False, "tabela %s ausente" % t
        if kv.get("%s_%s_sha256" % (ident, t)) != sha_arquivo(cam):
            return False, "hash da tabela %s nao confere com a validade" % t
    try:
        for t in ("fases", "resumo"):
            le("%s.%s.tsv" % (pref, t))
    except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
        return False, "tabela ilegivel: %s" % e
    ch = chaves_da_tabela(pref)
    if ch is None:
        return False, "tabela sem as chaves efetivas (uma linha de cada)"
    if ch != (braco,) + CHAVES[braco]:
        return False, "chaves efetivas na tabela %s, esperado %s (braco, rascunho, copia, fios, denso, experts, agrupamento, explicito)" % ("/".join(ch), "/".join((braco,) + CHAVES[braco]))
    try:
        d, meta, geral = por_pedido(le(pref + ".resumo.tsv"))
        ok, m = contadores_ok(pref, perfil, braco)
        cok, cm = cobertura_ok(pref, perfil) if ok else (True, "ok")
        ook, om = ops_ok(pref, braco) if ok and cok else (True, "ok")
    except (OSError, ValueError, UnicodeDecodeError, csv.Error) as e:
        return False, "tabela ilegivel: %s" % e
    if len(d) != PEDIDOS[perfil]:
        return False, "%d pedidos no resumo, o roteiro tem %d" % (len(d), PEDIDOS[perfil])
    if not ok:
        return False, "caminho nao mostrou efeito: " + m
    if not cok:
        return False, "cobertura incompleta: " + cm
    if not ook:
        return False, "caminho nao mostrou efeito: " + om
    return True, "ok"


def combina(v2, v4):
    """Decisao de decode: so p2 e p4 juntos. Mesma classe nos dois = essa classe; NAO DECIDE em qualquer um ou classes diferentes = NAO DECIDE."""
    if v2[0] == "NAO DECIDE" or v4[0] == "NAO DECIDE":
        return "NAO DECIDE", "p2: %s (%s); p4: %s (%s)" % (v2[0], v2[1], v4[0], v4[1])
    if v2[0] != v4[0]:
        return "NAO DECIDE", "p2 e p4 discordam: %s contra %s" % (v2[0], v4[0])
    return v2[0], "p2: %s; p4: %s" % (v2[1], v4[1])


ERROS_ANALISE = (OSError, ValueError, UnicodeDecodeError, csv.Error, KeyError, IndexError, ZeroDivisionError, TypeError, AttributeError, OverflowError)


def compara_controle(casos):
    """RELATO (nunca decide): principal contra controle ref/ref da MESMA janela, por prompt (p2, p4), e contra as referencias G14 e AB-JUNTAS. `casos` = {(id, fase): caso}."""
    linhas = []
    for perfil, c_id in (("p2", "c2"), ("p4", "c4")):
        for fase in ("decode", "prefill_resto"):
            p, c = casos.get((perfil, fase)), casos.get((c_id, fase))
            if p is None or c is None:
                linhas.append("CONTROLE %s %s: n/d (principal ou controle sem caso valido); comparar com os numeros da G14 e da AB-JUNTAS" % (perfil, fase))
                continue
            if not p["desl_ms"] or not c["desl_ms"]:
                linhas.append("CONTROLE %s %s: n/d (sem passo sem sonda)" % (perfil, fase))
                continue
            r = c["desl_ms"] / p["desl_ms"]
            ref_ab = REF_AB_RAZAO.get((fase, perfil))
            ref_g14 = REF_G14_MS.get((perfil, fase))
            dev14 = abs(c["desl_ms"] - ref_g14) / ref_g14 if ref_g14 else None
            linhas.append("CONTROLE %s %s: sem sonda controle %.2f ms, principal %.2f ms, controle/principal %.3fx (AB-JUNTAS %s); controle contra a G14 (%.2f ms) %s%s" % (
                perfil, fase, c["desl_ms"], p["desl_ms"], r, "n/d" if ref_ab is None else "%.3fx" % ref_ab, ref_g14 or 0.0,
                "n/d" if dev14 is None else "difere %.1f%%" % (100 * dev14), "  ATENCAO: controle fora de %.0f%% da G14 (a janela de hoje nao e comparavel com a G14)" % (100 * DESVIO_REF) if dev14 is not None and dev14 > DESVIO_REF else ""))
            gc = c["ge"]["G1_copia_de_experts"] / c["n_tok"]; gp = p["ge"]["G1_copia_de_experts"] / p["n_tok"]
            linhas.append("  G1 (copia de experts) ms/token: controle %.2f, principal %.2f; operacoes de GPU por token: controle %.1f, principal %.1f" % (
                gc, gp, sum(c["ops"][o] for o in OPS_GPU) / c["n_tok"], sum(p["ops"][o] for o in OPS_GPU) / p["n_tok"]))
    return linhas


def decide(pasta):
    resultados, casos = {}, {}
    for ident in PERFIS + CONTROLES:
        braco, perfil, nome = BRACOS[ident]
        try:
            ok, motivo = perfil_valido(pasta, ident)
        except ERROS_ANALISE as e:
            ok, motivo = False, "tabela ilegivel: %s" % e
        print("== validade %s (%s): %s" % (ident, braco, "VALIDO (veredito, chaves, hashes, contadores e operacoes por token conferem)" if ok else "SEM PROVA: " + motivo))
        for fase in ("prefill_resto", "decode"):
            if not ok:
                print("CASO %s/%s: SEM PROVA" % (ident, fase))
                resultados[(ident, fase)] = ("SEM PROVA", motivo)
                continue
            try:
                c = caso(os.path.join(pasta, nome), fase)
                v = veredito_caso(c)
                if c is None:
                    print("CASO %s/%s: %s (%s)" % (ident, fase, v[0], v[1]))
                    resultados[(ident, fase)] = v
                else:
                    casos[(ident, fase)] = c
                    resultados[(ident, fase)] = relata_caso(ident, perfil, fase, c, v)
            except ERROS_ANALISE as e:
                print("CASO %s/%s: SEM PROVA (tabela ilegivel ou inconsistente: %s)" % (ident, fase, e))
                resultados[(ident, fase)] = ("SEM PROVA", "tabela ilegivel ou inconsistente")
    d2, d4 = resultados[("p2", "decode")], resultados[("p4", "decode")]
    if d2[0] == "SEM PROVA" or d4[0] == "SEM PROVA":
        dec = ("SEM PROVA", "p2: %s; p4: %s" % (d2[0], d4[0]))
    else:
        dec = combina(d2, d4)
    print("DECISAO (decode, p2 e p4 juntos): %s (%s)" % dec)
    pre = ", ".join("%s=%s" % (p, resultados[(p, "prefill_resto")][0]) for p in PERFIS)
    print("ORDEM NO PREFILL (so relato, nao decide): %s" % pre)
    print("ORDEM NO DECODE DO p3 (so relato, nao decide): %s" % resultados[("p3", "decode")][0])
    if dec[0] in FRENTES and any(resultados[(p, "prefill_resto")][0] in FRENTES and resultados[(p, "prefill_resto")][0] != dec[0] for p in PERFIS):
        print("ATENCAO: o prefill aponta outra frente em pelo menos um prompt; a decisao e a do decode (CRITERIO.md secao 4), o relatorio discute")
    try:
        for l in compara_controle(casos):
            print(l)
    except ERROS_ANALISE as e:
        print("CONTROLE: SEM PROVA no relato (%s); comparar com os numeros da G14 e da AB-JUNTAS" % e)
    for ident in CONTROLES:
        if resultados[(ident, "decode")][0] == "SEM PROVA":
            print("CONTROLE %s: SEM PROVA (so relato; a decisao do principal nao depende dele)" % ident)
    print("C = execucao dos kernels (G2); L = lancar e esperar kernels (G3k); O = aloca, sobe, baixa e sync (G3o); B = copia de experts e cache (G1); R = CPU marcada (G4). So ranqueamento pela regra congelada; tetos sao limites teoricos (parcela inteira a zero).")
    print("O resultado e uma MEDICAO: a proposta da unidade seguinte vai no relatorio e volta ao coordenador antes de virar codigo.")
    return dec


def main(argv):
    if len(argv) == 2 and argv[1] == "autoteste":
        autoteste()
    elif len(argv) == 3 and argv[1] == "resumo":
        try:
            resumo(argv[2])
        except Exception as e:
            print("resumo: tabela ilegivel ou inconsistente:", e); return 1
    elif len(argv) == 3 and argv[1] == "decide":
        try:
            decide(argv[2])
        except Exception as e:
            print("DECISAO (decode, p2 e p4 juntos): SEM PROVA (tabela ilegivel ou erro inesperado: %s)" % e); return 1
    else:
        print(__doc__); return 2
    return 0


# --- autoteste ---
CAB = "perfil\tpedido\tmodo\tdescartado\tfase\tcamada\tcomponente\toperacao\tinclusivo\tn\tsoma_ms\tmax_ms\tprimeiro_ms\tlentas\tker_ms\tlanc_ms\test_ms\tker_n\n"


def _row(perfil, p, m, fase, comp, op, ms, n, desc=0, ker_ms="NA", lanc="NA", est="NA", kn="NA", cam=0):
    return "%s\t%d\t%s\t%d\t%s\t%d\t%s\t%s\t0\t%d\t%.3f\t%.3f\t0\t0\t%s\t%s\t%s\t%s\n" % (perfil, p, m, desc, fase, cam, comp, op, n, ms, ms, ker_ms, lanc, est, kn)


def fixture(pasta, ident, T=None, K=600.0, est=500.0, lanc=100.0, sobe=50.0, P=100.0, cpu=50.0, nt=10, r1=1.0, disp=0.0, ref=0, grade=None, chaves=None,
            tokens_prompt=None, decode=DECODE_PASSOS, n_pedidos=None, ops=None, rasc=None, copia=None, copias=1000):
    """Tabelas sinteticas de um perfil ou controle (pedidos como o roteiro). Por fase, o passo de parede tem T ms (padrao: o necessario para 10% de nao atribuido) em `nt` chamadas;
    kernels de K ms de parede (n = operacoes por token do braco x chamadas), sobe `sobe`, cache_pedir `P`, cpu `cpu`, aloca/baixa/sync com 0 ms; eventos: est e lanc em ms (G2 bruto =
    est + lanc). `r1` = razao parede/desligado de decode_s e prefill_resto_s; `disp` desloca a segunda medida de parede; `ops`, `rasc` e `copia` sobrepoem as contagens do braco."""
    braco, perfil, nome = BRACOS[ident]
    os.makedirs(pasta, exist_ok=True)
    if T is None:
        T = (P + K + sobe + cpu) / 0.9
    tokens_prompt = TOKENS_PROMPT[perfil] if tokens_prompt is None else tokens_prompt
    opsb = dict(OPS_TOKEN[braco], **(ops or {}))
    pref = os.path.join(pasta, nome)
    plano = {"p2": [("desligado", 1), ("parede", 0), ("eventos", 0), ("desligado", 0), ("parede", 0), ("eventos", 0), ("desligado", 0)], "p4": None,
             "p3": [("desligado", 1), ("parede", 0), ("eventos", 0), ("desligado", 0)]}
    plano["p4"] = plano["p2"]
    pl = plano[perfil][: n_pedidos or len(plano[perfil])]
    t = CAB
    for k, (m, desc) in enumerate(pl, 1):
        for fase in ("prefill_1", "prefill_resto", "decode"):
            ntok = {"prefill_1": 1, "prefill_resto": tokens_prompt - 1, "decode": decode}[fase]      # chamadas do modelo como as da tabela real (uma linha token por fase)
            nk = opsb["kernel"] * ntok
            cels = ((0, 0.1, nk // 2), (1, 0.9, nk - nk // 2))       # duas celulas de kernel de custos diferentes, como as tabelas reais (uma celula por camada/componente)
            if m == "parede":
                f = 1.0 + (disp if k > 3 else 0.0)
                t += _row(perfil, k, m, fase, "outro", "token", T * f, ntok, desc)
                for cam, share, kk in cels:
                    t += _row(perfil, k, m, fase, "experts", "kernel", K * f * share, kk, desc, cam=cam)
                t += _row(perfil, k, m, fase, "outro", "sobe", sobe * f, opsb["sobe"] * ntok, desc) + _row(perfil, k, m, fase, "cache", "cache_pedir", P * f, nt, desc) + _row(perfil, k, m, fase, "outro", "cpu", cpu * f, nt, desc)
                for op in ("aloca", "baixa", "sync"):
                    if opsb[op] > 0:
                        t += _row(perfil, k, m, fase, "outro", op, 0.0, opsb[op] * ntok, desc)
            elif m == "eventos":
                t += _row(perfil, k, m, fase, "outro", "token", T, ntok, desc)
                for cam, share, kk in cels:
                    t += _row(perfil, k, m, fase, "experts", "kernel", K * share, kk, desc, ker_ms="%.3f" % ((est + lanc) * share), lanc="%.3f" % (lanc * share), est="%.3f" % (est * share), kn=str(kk), cam=cam)
    open(pref + ".fases.tsv", "w").write(t)
    open(pref + ".lotes.tsv", "w").write("perfil\tpedido\n%s\t2\n" % perfil)
    r = "perfil\tpedido\tmodo\tdescartado\tchave\tvalor\n"
    par = braco == "principal"
    esp = (tokens_prompt + decode) * CAMADAS
    rd = rasc if rasc is not None else ((0, esp) if par else (esp, 0))
    cp = dict({"copia_pedacos_ref": 0 if par else copias, "copia_pedacos_paralelo": copias if par else 0, "copia_bytes_ref": 0 if par else copias * FATIA_BYTES,
               "copia_bytes_paralelo": copias * FATIA_BYTES if par else 0, "copia_divididos": copias if par else 0, "dispositivo_copias": copias,
               "dispositivo_bytes_copiados": copias * FATIA_BYTES, "cache_bytes_transferidos": copias * FATIA_BYTES}, **(copia or {}))
    for k, (m, desc) in enumerate(pl, 1):
        vals = {"decode_s": r1 if m == "parede" else 1.0, "prefill_resto_s": 2.0 * (r1 if m == "parede" else 1.0)}
        if m == "parede" and k > 3:
            vals = {a: b * (1.0 + disp) for a, b in vals.items()}
        rows = dict((a, "%.6f" % b) for a, b in vals.items())
        rows.update({"prefill_tokens": str(tokens_prompt), "decode_passos": str(decode), "experts_chamadas_ref": str(ref),
                     "experts_chamadas_grade": str(esp if grade is None else grade), "rascunho_chamadas_ref": str(rd[0]), "rascunho_chamadas_fixo": str(rd[1])})
        rows.update({a: str(b) for a, b in cp.items()})
        if m == "eventos":
            rows["eventos_falhas"] = "0"
        for a, b in rows.items():
            r += "%s\t%d\t%s\t%d\t%s\t%s\n" % (perfil, k, m, desc, a, b)
    for a, b in zip(CHAVES_TAB, chaves if chaves is not None else (braco,) + CHAVES[braco]):
        r += "%s\t0\tgeral\t0\t%s\t%s\n" % (perfil, a, b)
    open(pref + ".resumo.tsv", "w").write(r)


def valida(pasta, vered=None, chaves_efetivas="/".join(CHAVES["principal"][:6]), chaves_controle="/".join(CHAVES["controle"][:6]), ruim=None, ids=PERFIS + CONTROLES):
    vered = vered or {}
    linhas = ["G15-VALIDADE v1", "estado=VALIDA", "rc=0", "chaves_efetivas=" + chaves_efetivas, "chaves_controle=" + chaves_controle]
    for i in PERFIS + CONTROLES:
        linhas.append("veredito_%s=%s" % (i, vered.get(i, "VALIDO")))
    for i in ids:
        for tb in ("fases", "lotes", "resumo"):
            h = sha_arquivo(os.path.join(pasta, "%s.%s.tsv" % (BRACOS[i][2], tb)))
            linhas.append("%s_%s_sha256=%s" % (i, tb, ("0" * 64) if ruim == (i, tb) else h))
    open(os.path.join(pasta, "validade-g15.txt"), "w").write("\n".join(linhas + ["FIM-VALIDADE"]) + "\n")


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
    IDS = PERFIS + CONTROLES
    # --- as constantes do criterio (as da G14, sem mudanca) ---
    assert abs(F_MIN - (1 - 1 / 1.15)) < 1e-15 and TETO_MIN == 1.15 and MARGEM == 1.5 and R1_MAX == 1.05 and R2_MAX == 0.15 and DISP == 0.10 and CAMADAS == 40 and REALIZAVEL == 0.5
    assert OPS_TOKEN["principal"] == {"kernel": 972, "aloca": 0, "sobe": 182, "baixa": 253, "sync": 40} and sum(OPS_TOKEN["principal"].values()) == 1447
    assert OPS_TOKEN["controle"] == {"kernel": 972, "aloca": 372, "sobe": 262, "baixa": 333, "sync": 40} and sum(OPS_TOKEN["controle"].values()) == 1979
    assert CHAVES["principal"] == ("fixo", "paralelo", "3", "v2a", "v2a", "grade", "false") and CHAVES["controle"] == ("ref", "ref", "3", "v2a", "v2a", "grade", "false")
    # --- ordem_n(): equivale a regra A/B da G14 quando so duas frentes contendem (O no papel de A, B no de B) ---
    o = lambda lo, hi, fb, extra=None: ordem_n(dict({"O": (lo, hi), "B": (fb, fb), "C": (0.0, 0.0), "L": (0.0, 0.0), "R": (0.0, 0.0)}, **(extra or {})))
    assert o(0.01, 0.02, 0.01)[0] == "NENHUM"
    assert o(0.30, 0.31, 0.05) == ("O", "unica acima do piso")
    assert o(0.02, 0.03, 0.30)[0] == "B"
    assert o(F_MIN, F_MIN, 0.0)[0] == "O"                                      # exatamente no piso passa
    assert o(F_MIN - 1e-6, F_MIN - 1e-6, 0.0)[0] == "NENHUM"                   # logo abaixo, nao
    assert o(0.0, 0.0, F_MIN)[0] == "B" and o(0.0, 0.0, F_MIN - 1e-6)[0] == "NENHUM"
    assert o(0.10, 0.20, 0.01)[0] == "SEM ORDEM"                               # so passa com o extremo favoravel e a outra esta abaixo
    assert o(0.10, 0.20, 0.30)[0] == "B"                                       # so alta, a outra passa a seco e e >= 1,5 x alta
    assert o(0.10, 0.20, 0.25)[0] == "SEM ORDEM"                               # B < 1,5 x alta
    assert o(0.30, 0.30, 0.20)[0] == "O"                                       # 1,5 x exato
    assert o(0.30, 0.30, 0.2001)[0] == "SEM ORDEM"                             # logo abaixo de 1,5x
    assert o(0.20, 0.30, 0.30)[0] == "SEM ORDEM"                               # B = 1,0 x alta
    assert o(0.20, 0.20, 0.30)[0] == "B"                                       # B = 1,5 x exato
    assert o(0.20, 0.20, 0.2999)[0] == "SEM ORDEM"
    assert o(0.40, 0.45, 0.30)[0] == "SEM ORDEM"                               # as duas passam, 1,33x
    assert o(0.40, 0.40, 0.2666)[0] == "O"
    # cinco frentes: cada uma pode vencer; o lider contra a ALTA das outras; uma frente abaixo do piso nao contende
    for k in FRENTES:
        f = {x: (0.05, 0.05) for x in FRENTES}
        f[k] = (0.40, 0.40)
        assert ordem_n(f)[0] == k, k
        g = dict(f)
        g["C" if k != "C" else "L"] = (0.27, 0.27)               # outra frente acima do piso e a menos de 1,5x: sem ordem; a 1,5x exato: lider
        assert ordem_n(g)[0] == "SEM ORDEM", k
        g["C" if k != "C" else "L"] = (0.40 / 1.5, 0.40 / 1.5)
        assert ordem_n(g)[0] == k, k
    assert ordem_n({"C": (0.40, 0.60), "L": (0.30, 0.50), "O": (0, 0), "B": (0, 0), "R": (0, 0)})[0] == "SEM ORDEM"      # C contra a alta de L: 0,40 < 1,5 x 0,50
    assert ordem_n({"C": (0.60, 0.70), "L": (0.0, 0.30), "O": (0, 0), "B": (0, 0), "R": (0, 0)})[0] == "C"               # C = 2 x alta de L
    assert ordem_n({"C": (0.0, 0.50), "L": (0.0, 0.50), "O": (0, 0), "B": (0, 0), "R": (0, 0)})[0] == "SEM ORDEM"        # ninguem a seco
    assert abs(teto(F_MIN) - 1.15) < 1e-9 and abs(teto(0.5) - 2.0) < 1e-12 and teto(1.0) == float("inf")
    # --- combina(): mesma classe, discordancia, NAO DECIDE ---
    assert combina(("C", "x"), ("C", "y"))[0] == "C" and combina(("B", "x"), ("C", "y"))[0] == "NAO DECIDE" and "discordam" in combina(("B", "x"), ("C", "y"))[1]
    assert combina(("NAO DECIDE", "r"), ("C", "y"))[0] == "NAO DECIDE" and combina(("C", "y"), ("NAO DECIDE", "r"))[0] == "NAO DECIDE"
    assert combina(("SEM ORDEM", "x"), ("SEM ORDEM", "y"))[0] == "SEM ORDEM" and combina(("NENHUM", "x"), ("NENHUM", "y"))[0] == "NENHUM"
    # --- fixture e numeros: K=600, est=500, lanc=100, sobe=50, P=100, cpu=50 e T = 800/0,9 (10% de nao atribuido) ---
    # G1=100, G2 estimado 500 / bruto 600, G3k estimado 100 / bruto 0, G3o = 50 (so sobe), G4 = 50
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for i in IDS:
            fixture(pasta, i)
        valida(pasta)
        for i in IDS:
            assert perfil_valido(pasta, i) == (True, "ok"), (i, perfil_valido(pasta, i))
        c = caso(os.path.join(pasta, "perfil-p2"), "decode")
        T = 800.0 / 0.9
        assert c is not None and abs(c["n_tok"] - DECODE_PASSOS) < 1e-9 and abs(c["ge"]["r2_frac"] - 0.10) < 1e-5, c
        f = fracoes(c)
        assert all(abs(a - b) < 1e-6 for a, b in zip(f["C"], (500.0 / T, 600.0 / T))) and all(abs(a - b) < 1e-6 for a, b in zip(f["L"], (0.0, 100.0 / T))), f
        assert abs(f["O"][0] - 50.0 / T) < 1e-6 and abs(f["B"][0] - 100.0 / T) < 1e-6 and abs(f["R"][1] - 50.0 / T) < 1e-6 and f["O"][0] == f["O"][1], f
        assert c["ge"]["G3k_lancar_e_esperar_kernels"] == 100.0 and c["ge"]["G3o_aloca_sobe_baixa_sync"] == 50.0, c["ge"]
        # G3 total = (kernel + aloca + sobe + baixa + sync) menos G2: estimado 650 - 500 = 150 (G3k 100 + G3o 50), bruto 650 - 600 = 50; sem as outras operacoes o total perderia a parte G3o
        assert abs(c["ge"]["G3_lancamento_espera_copias_pequenas"] - 150.0) < 1e-9 and abs(c["gb"]["G3_lancamento_espera_copias_pequenas"] - 50.0) < 1e-9, (c["ge"], c["gb"])
        assert abs(c["ge"]["G3_lancamento_espera_copias_pequenas"] - c["ge"]["G3k_lancar_e_esperar_kernels"] - c["ge"]["G3o_aloca_sobe_baixa_sync"]) < 1e-9
        # ops_ok sem nenhum pedido de parede nao descartado: recusa por si so (a contagem de medidas da cobertura nao e a unica guarda)
        pref_sp = os.path.join(pasta, "perfil-p2")
        r_orig = open(pref_sp + ".resumo.tsv").read()
        open(pref_sp + ".resumo.tsv", "w").write(r_orig.replace("\tparede\t", "\tdesligado\t"))
        assert ops_ok(pref_sp, "principal") == (False, "sem pedido de parede"), ops_ok(pref_sp, "principal")
        open(pref_sp + ".resumo.tsv", "w").write(r_orig)
        assert c["ops"]["kernel"] == 972 * DECODE_PASSOS and c["ops"]["sobe"] == 182 * DECODE_PASSOS and c["ops"]["aloca"] == 0 and c["n_tok"] == DECODE_PASSOS
        assert abs(c["tok_ms"] - T / DECODE_PASSOS) < 1e-3 and abs(c["desl_ms"] - 62.5) < 1e-9, c["tok_ms"]
        assert abs(c["opms"]["sobe"] - 50.0 / DECODE_PASSOS) < 1e-9 and abs(c["opms"]["kernel"] - 600.0 / DECODE_PASSOS) < 1e-9 and c["opms"]["aloca"] == 0.0, c["opms"]
        assert veredito_caso(c)[0] == "C", veredito_caso(c)
        out, dec = _saida(decide, pasta)
        assert dec[0] == "C" and "DECISAO (decode, p2 e p4 juntos): C" in out and "LANCAMENTOS POR TOKEN (parede): kernels 972.0, aloca 0.0, sobe 182.0, baixa 253.0, sync 40.0" in out, out
        assert "POR OPERACAO (parede, ms/token | % do passo):" in out and "FORA DO KERNEL:" in out and "FRENTES (fracao do passo baixa a alta" in out and "ALVOS dentro da frente C" in out, out
        assert "referencia da G14 (ref/ref, sem sonda, 17/11) 18.70 ms" in out and "ORDEM NO PREFILL (so relato, nao decide): p2=C, p4=C, p3=C" in out, out
        assert "CONTROLE p2 decode: sem sonda controle 62.50 ms, principal 62.50 ms, controle/principal 1.000x (AB-JUNTAS 1.286x)" in out and "CASO c2/decode: C" in out and "CASO c4/prefill_resto: C" in out, out
        assert "uma MEDICAO" in out and "volta ao coordenador" in out, out
        # o ATENCAO da G14 so aparece no controle (o principal e esperado mais rapido que a G14)
        assert "ATENCAO: fora de 15%" in out.split("== CASO c2/decode")[1] and "ATENCAO: fora de 15%" not in out.split("== CASO c2/decode")[0], out
    # --- cenarios completos pela CLI de decisao ---
    def cena(**kw):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = os.path.join(tmp, "r")
            ve = kw.pop("vered", None); ce = kw.pop("chaves_efetivas", "/".join(CHAVES["principal"][:6])); cc = kw.pop("chaves_controle", "/".join(CHAVES["controle"][:6])); ruim = kw.pop("ruim", None); alt = kw.pop("alt", {})
            for i in IDS:
                fixture(pasta, i, **dict(kw, **alt.get(i, {})))
            valida(pasta, ve, ce, cc, ruim)
            out, dec = _saida(decide, pasta)
        return out, dec
    V = {"C": dict(), "L": dict(K=800.0, est=200.0, lanc=50.0), "O": dict(sobe=500.0, K=270.0, est=250.0, lanc=5.0, P=20.0, cpu=20.0),
         "B": dict(P=500.0, K=200.0, est=190.0, lanc=5.0, sobe=10.0, cpu=10.0), "R": dict(cpu=500.0, K=200.0, est=190.0, lanc=5.0, P=10.0, sobe=10.0)}
    for k, kw in V.items():                                                    # cada frente pode ser a decisao, nos dois prompts
        out, dec = cena(**kw)
        assert dec[0] == k and ("DECISAO (decode, p2 e p4 juntos): %s" % k) in out and ("CASO p2/decode: %s" % k) in out and ("CASO p4/decode: %s" % k) in out, (k, dec, out[-900:])
        assert "ALVOS dentro da frente %s" % k in out, (k, out)
    out, dec = cena(P=300.0, sobe=20.0, cpu=20.0, K=300.0, est=250.0, lanc=20.0)         # B 42% contra C 35% a 38%: sem ordem
    assert dec[0] == "SEM ORDEM" and "dentro de 1.5x" in dec[1], (dec, out[-500:])
    # p2 e p4 discordam
    out, dec = cena(alt={"p4": V["B"]})
    assert dec[0] == "NAO DECIDE" and "discordam" in dec[1], dec
    # R1 fora (1,0501), na fronteira (1,05) passa
    out, dec = cena(r1=1.0501)
    assert dec[0] == "NAO DECIDE" and "R1 falhou" in dec[1], dec
    out, dec = cena(r1=1.05)
    assert dec[0] == "C", dec
    # R2 fora (16% nao atribuido): T=1000, exclusivo = 840; 15% passa (T = 800/0,85)
    out, dec = cena(T=1000.0, K=640.0, est=300.0, lanc=50.0)
    assert dec[0] == "NAO DECIDE" and "R2 falhou" in dec[1], dec
    out, dec = cena(T=800.0 / 0.85)
    assert dec[0] == "C", dec
    # dispersao entre as duas medidas de parede (decode_s): 10% passa, acima NAO DECIDE
    out, dec = cena(disp=0.1111, r1=0.95)
    assert dec[0] == "NAO DECIDE" and "dispersao" in dec[1], dec
    out, dec = cena(disp=0.10, r1=0.95)
    assert dec[0] == "C", dec
    # perfil p4 SEM PROVA (veredito) = sem decisao; p3 SEM PROVA nao impede o decode; o CONTROLE SEM PROVA nunca impede a decisao
    out, dec = cena(vered={"p4": "SEM PROVA"})
    assert dec[0] == "SEM PROVA" and "CASO p4/decode: SEM PROVA" in out, (dec, out)
    out, dec = cena(vered={"p3": "SEM PROVA"})
    assert dec[0] == "C" and "CASO p3/prefill_resto: SEM PROVA" in out, (dec, out)
    out, dec = cena(vered={"c2": "SEM PROVA", "c4": "REPROVA"})
    assert dec[0] == "C" and "CONTROLE c2: SEM PROVA" in out and "CONTROLE c4: SEM PROVA" in out and "CONTROLE p2 decode: n/d" in out, (dec, out)
    out, dec = cena(chaves_controle="fixo/paralelo/3/v2a/v2a/grade")
    assert dec[0] == "C" and "chaves efetivas do braco controle registradas na validade" in out and "CONTROLE c2: SEM PROVA" in out, (dec, out)
    # chaves efetivas erradas (validade e tabela): SEM PROVA do principal
    out, dec = cena(chaves_efetivas="fixo/paralelo/3/v2a/v1/grade")
    assert dec[0] == "SEM PROVA" and "chaves efetivas do braco principal registradas na validade" in out, out
    P0 = ("principal",) + CHAVES["principal"]
    mudancas = [(1, "ref"), (2, "ref"), (3, "4"), (4, "v1"), (5, "v1"), (6, "ref"), (7, "true"), (0, "controle")]
    for pos, novo in mudancas:
        ch = P0[:pos] + (novo,) + P0[pos + 1:]
        out, dec = cena(chaves=ch)
        assert dec[0] == "SEM PROVA" and "chaves efetivas na tabela" in out, (ch, out)
    for pos, novo in ((1, "fixo"), (2, "paralelo"), (0, "principal")):          # o controle com chaves do principal tambem e SEM PROVA (so o controle)
        C0 = ("controle",) + CHAVES["controle"]
        out, dec = cena(alt={"c2": dict(chaves=C0[:pos] + (novo,) + C0[pos + 1:])})
        assert dec[0] == "C" and "== validade c2 (controle): SEM PROVA: chaves efetivas na tabela" in out, (pos, out)
    out, dec = cena(ruim=("p2", "fases"))
    assert dec[0] == "SEM PROVA" and "hash da tabela fases" in out, out
    out, dec = cena(ref=1)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out, out
    out, dec = cena(grade=123)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out, out
    out, dec = cena(n_pedidos=6)
    assert dec[0] == "SEM PROVA" and "pedidos no resumo" in out, out
    # prova de caminho do rascunho, da copia e das operacoes por token, em cada braco
    esp2 = (53 + 16) * 40
    casos_caminho = [("principal com rascunho ref", dict(alt={"p2": dict(rasc=(esp2, 0))}), "p2", "rascunho ref="),
                     ("principal com uma chamada de rascunho a menos", dict(alt={"p2": dict(rasc=(0, esp2 - 1))}), "p2", "rascunho ref="),
                     ("principal com rascunho dos dois caminhos", dict(alt={"p4": dict(rasc=(1, (37 + 16) * 40))}), "p4", "rascunho ref="),
                     ("controle com rascunho fixo", dict(alt={"c2": dict(rasc=(0, esp2))}), "c2", "rascunho ref="),
                     ("principal com copia ref", dict(alt={"p2": dict(copia=dict(copia_pedacos_ref=1000, copia_pedacos_paralelo=0, copia_bytes_ref=1000 * FATIA_BYTES, copia_bytes_paralelo=0, copia_divididos=0))}), "p2", "copia fora do caminho"),
                     ("principal com pedaco nao dividido", dict(alt={"p2": dict(copia=dict(copia_divididos=999))}), "p2", "copia fora do caminho"),
                     ("principal com pedacos diferentes das copias do dispositivo", dict(alt={"p4": dict(copia=dict(dispositivo_copias=1001))}), "p4", "copia fora do caminho"),
                     ("principal com bytes diferentes dos do dispositivo", dict(alt={"p2": dict(copia=dict(copia_bytes_paralelo=1000 * FATIA_BYTES - 1))}), "p2", "copia fora do caminho"),
                     ("principal com bytes do cache diferentes dos do dispositivo", dict(alt={"p3": dict(copia=dict(cache_bytes_transferidos=7))}), "p3", "copia fora do caminho"),
                     ("principal sem nenhuma copia", dict(alt={"p2": dict(copia=dict(copia_pedacos_paralelo=0, copia_bytes_paralelo=0, copia_divididos=0, dispositivo_copias=0, dispositivo_bytes_copiados=0, cache_bytes_transferidos=0))}), "p2", "copia fora do caminho"),
                     ("controle com copia paralela", dict(alt={"c4": dict(copia=dict(copia_pedacos_paralelo=1000, copia_bytes_paralelo=1000 * FATIA_BYTES, copia_pedacos_ref=0, copia_bytes_ref=0))}), "c4", "copia fora do caminho"),
                     ("controle com pedaco dividido", dict(alt={"c2": dict(copia=dict(copia_divididos=1))}), "c2", "copia fora do caminho"),
                     ("principal com alocacao (rascunho ref nas operacoes)", dict(alt={"p2": dict(ops=dict(aloca=372, sobe=262, baixa=333))}), "p2", "operacoes por token de decode"),
                     ("principal com uma subida a mais", dict(alt={"p4": dict(ops=dict(sobe=183))}), "p4", "operacoes por token de decode"),
                     ("principal com um kernel a menos", dict(alt={"p3": dict(ops=dict(kernel=971))}), "p3", "operacoes por token de decode"),
                     ("controle sem alocacao", dict(alt={"c2": dict(ops=dict(aloca=0, sobe=182, baixa=253))}), "c2", "operacoes por token de decode"),
                     ("controle com um sync a menos", dict(alt={"c4": dict(ops=dict(sync=39))}), "c4", "operacoes por token de decode")]
    for nome, kw, ident, trecho in casos_caminho:
        out, dec = cena(**kw)
        ok_, mot = None, None
        assert ("== validade %s (" % ident) in out and "SEM PROVA: caminho nao mostrou efeito" in out and trecho in out, (nome, out)
        if ident in ("p2", "p4"):
            assert dec[0] == "SEM PROVA", (nome, dec)
        elif ident == "p3":
            assert dec[0] == "C", (nome, dec)
        else:
            assert dec[0] == "C" and "CONTROLE %s: SEM PROVA" % ident in out, (nome, dec, out)
    # eventos com falha: perfil valido mas sem G2 => NAO DECIDE
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for i in IDS:
            fixture(pasta, i)
        pr = os.path.join(pasta, "perfil-p2.resumo.tsv")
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
        os.remove(os.path.join(pasta, "validade-g15.txt"))
        out, dec = _saida(decide, pasta)
        assert dec[0] == "SEM PROVA" and "validade-g15.txt ausente" in out, out
    # chave efetiva duplicada ou ausente na tabela (validade refeita): SEM PROVA, "sem as chaves efetivas" (em cada uma das oito linhas)
    for chave_t in CHAVES_TAB:
        for modo in ("duplicada", "ausente"):
            with tempfile.TemporaryDirectory() as tmp:
                pasta = os.path.join(tmp, "r")
                for i in IDS:
                    fixture(pasta, i)
                pr = os.path.join(pasta, "perfil-p2.resumo.tsv")
                linhas = open(pr).read().split("\n")
                alvo = [l for l in linhas if l.split("\t")[4:5] == [chave_t]]
                assert len(alvo) == 1, (chave_t, alvo)
                if modo == "duplicada":
                    linhas.insert(linhas.index(alvo[0]), alvo[0])
                else:
                    linhas.remove(alvo[0])
                open(pr, "w").write("\n".join(linhas))
                valida(pasta)
                okp, motp = perfil_valido(pasta, "p2")
                assert okp is False and "sem as chaves efetivas" in motp, (chave_t, modo, okp, motp)
                out, dec = _saida(decide, pasta)
                assert dec[0] == "SEM PROVA", (chave_t, modo, dec, out)
    # linha curta e coluna excedente no resumo: ValueError, sem excecao solta
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for ruim_txt in ("p2\t1\tparede\n", "p2\t1\tparede\t0\tdecode_s\t1\textra\n"):
            for i in IDS:
                fixture(pasta, i)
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
        # CLI: tabela ausente e codigo de saida; pasta inexistente vira SEM PROVA por id, sem excecao
        out, rc = _saida(main, ["x", "decide", os.path.join(pasta, "nao-existe")])
        assert rc == 0 and "SEM PROVA" in out and "DECISAO (decode, p2 e p4 juntos): SEM PROVA" in out, (rc, out)
    # falha fechado: qualquer excecao dentro da analise vira SEM PROVA (nunca traceback nem decisao)
    with tempfile.TemporaryDirectory() as tmp:
        pasta = os.path.join(tmp, "r")
        for i in IDS:
            fixture(pasta, i)
        valida(pasta)
        orig = globals()["veredito_caso"]
        def explode(c):
            raise ZeroDivisionError("sintetica")
        globals()["veredito_caso"] = explode
        try:
            out, dec = _saida(decide, pasta)
        finally:
            globals()["veredito_caso"] = orig
        assert dec[0] == "SEM PROVA" and "CASO p2/decode: SEM PROVA" in out, (dec, out[-400:])
        globals()["decide"], d0 = (lambda p: (_ for _ in ()).throw(RuntimeError("inesperado"))), globals()["decide"]
        try:
            out, rc = _saida(main, ["x", "decide", pasta])
        finally:
            globals()["decide"] = d0
        assert rc == 1 and "DECISAO (decode, p2 e p4 juntos): SEM PROVA (tabela ilegivel ou erro inesperado: inesperado)" in out, (rc, out)
        o_, r_ = _saida(main, ["x", "resumo", os.path.join(pasta, "nao-existe")])
        assert r_ == 1 and "resumo: tabela ilegivel" in o_, (r_, o_)
    # --- cobertura e tempos obrigatorios e contadores contra as constantes ---
    def adultera(ident, f_fases=None, f_resumo=None, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = os.path.join(tmp, "r")
            for i in IDS:
                fixture(pasta, i, K=700.0, est=680.0, lanc=20.0, sobe=10.0, P=20.0, cpu=130.0, **(kw if i == ident else {}))
            for f, fn in (("fases", f_fases), ("resumo", f_resumo)):
                if fn:
                    cam = os.path.join(pasta, "%s.%s.tsv" % (BRACOS[ident][2], f))
                    cab, *ls = open(cam).read().split("\n")
                    open(cam, "w").write("\n".join([cab] + [l2 for l2 in (fn(l.split("\t")) for l in ls if l) if l2]) + "\n")
            valida(pasta)
            out, dec = _saida(decide, pasta)
            return out, dec, perfil_valido(pasta, ident)
    out, dec, pv = adultera("p2")
    assert dec[0] == "C" and pv == (True, "ok"), (dec, pv)             # fixture integra segue valida
    out, dec, pv = adultera("p3")
    assert pv == (True, "ok"), pv
    out, dec, pv = adultera("c2")
    assert pv == (True, "ok") and dec[0] == "C", pv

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
        assert pv[0] is False and dec[0] == "SEM PROVA" and "CASO p2/decode: SEM PROVA" in out, (nome, pv, dec)
        assert pv[0] is False and ("cobertura incompleta" in pv[1] or "caminho nao mostrou efeito" in pv[1]), (nome, pv)
    # --- celulas DENTRO de cada pedido: a fixture tem duas celulas de kernel (camada 0 e 1) de custos diferentes; coluna 5 = camada, 9 = n, 17 = ker_n ---
    kern = lambda c, ped, fase, cam: c[1] == ped and c[4] == fase and c[7] == "kernel" and c[5] == cam
    dup = lambda pred: (lambda c: "\t".join(c) + "\n" + "\t".join(c) if pred(c) else "\t".join(c))
    # a contagem de kernels por token do decode e provada por `ops_ok` (caminho); estes casos miram a cobertura, entao so mexem em fases que o `ops_ok` nao le (prefill_resto) ou em eventos
    casos_c = [("celula de kernel de parede (prefill_resto)", "p2", tira(lambda c: kern(c, "5", "prefill_resto", "0")), "celulas de kernel"),
               ("celula de kernel de parede (prefill_resto, a de custo alto)", "p2", tira(lambda c: kern(c, "5", "prefill_resto", "1")), "celulas de kernel"),
               ("celula de kernel de parede na medida de referencia", "p4", tira(lambda c: kern(c, "2", "prefill_resto", "1")), "celulas de kernel"),
               ("celula de kernel de eventos (decode)", "p2", tira(lambda c: kern(c, "6", "decode", "0")), "celulas de kernel"),
               ("celula de kernel de eventos (prefill_resto)", "p4", tira(lambda c: kern(c, "3", "prefill_resto", "1")), "celulas de kernel"),
               ("celula de kernel de parede do p3", "p3", tira(lambda c: kern(c, "2", "prefill_resto", "0")), "celulas de kernel"),
               ("celula de kernel de eventos do p3", "p3", tira(lambda c: kern(c, "3", "prefill_resto", "1")), "celulas de kernel"),
               ("celula de kernel de parede do controle", "c2", tira(lambda c: kern(c, "5", "prefill_resto", "0")), "celulas de kernel"),
               ("contagem divergente na parede (prefill_resto)", "p2", troca(lambda c: kern(c, "5", "prefill_resto", "0"), 9, "199"), "celulas de kernel"),
               ("contagem divergente nos eventos (n e ker_n juntos)", "p4", lambda c: "\t".join(c[:9] + ["199"] + c[10:17] + ["199"]) if kern(c, "6", "decode", "1") and c[2] == "eventos" else "\t".join(c), "celulas de kernel"),
               ("contagem divergente no p3", "p3", troca(lambda c: kern(c, "2", "prefill_resto", "1"), 9, "201"), "celulas de kernel"),
               ("eventos com ker_n menor que n (amostragem incompleta)", "p2", troca(lambda c: kern(c, "3", "decode", "1"), 17, "199"), "amostragem incompleta"),
               ("eventos do p3 com ker_n menor que n", "p3", troca(lambda c: kern(c, "3", "decode", "0"), 17, "1"), "amostragem incompleta"),
               ("nenhuma celula de kernel em nenhuma medida do prefill_resto (referencia vazia)", "p2", tira(lambda c: c[4] == "prefill_resto" and c[7] == "kernel"), "sem kernel em prefill_resto"),
               ("celula de kernel duplicada na parede", "p2", dup(lambda c: kern(c, "5", "prefill_resto", "0")), "duplicada"),
               ("celula de kernel duplicada nos eventos", "p4", dup(lambda c: kern(c, "6", "prefill_resto", "1")), "duplicada"),
               ("celula de token duplicada", "p2", dup(lambda c: c[1] == "5" and c[4] == "decode" and c[7] == "token"), "duplicada"),
               ("token de parede com n fora dos passos de decode", "p2", troca(lambda c: c[1] == "5" and c[4] == "decode" and c[7] == "token", 9, "10"), "chamadas de token"),
               ("token de parede com n fora dos tokens de prefill", "p4", troca(lambda c: c[1] == "2" and c[4] == "prefill_resto" and c[7] == "token", 9, "53"), "chamadas de token"),
               ("token de eventos ausente", "p2", tira(lambda c: c[1] == "6" and c[4] == "decode" and c[7] == "token"), "chamadas de token"),
               ("token de eventos com n errado", "p4", troca(lambda c: c[1] == "3" and c[4] == "prefill_resto" and c[7] == "token", 9, "9"), "chamadas de token"),
               ("token do p3 com n errado", "p3", troca(lambda c: c[1] == "3" and c[4] == "decode" and c[7] == "token", 9, "15"), "chamadas de token")]
    for nome, ident, fn, trecho in casos_c:
        out, dec, pv = adultera(ident, f_fases=fn)
        assert pv[0] is False and "cobertura incompleta" in pv[1] and trecho in pv[1], (nome, pv, dec)
        assert dec[0] not in FRENTES or ident in ("p3", "c2"), (nome, dec)
        assert ("CASO %s/decode: SEM PROVA" % ident) in out, (nome, out)
        if ident in ("p2", "p4"):
            assert dec[0] == "SEM PROVA", (nome, dec)
    out, dec, pv = adultera("p2", f_fases=tira(lambda c: c[4] == "decode" and c[7] == "kernel"))      # nenhuma celula de kernel em nenhuma medida: o caminho nao prova e a referencia vazia nao vale
    assert pv[0] is False and dec[0] == "SEM PROVA", (pv, dec)
    out, dec, pv = adultera("p3", f_fases=tira(lambda c: c[1] == "2"))
    assert pv[0] is False and ("cobertura incompleta" in pv[1] or "caminho nao mostrou efeito" in pv[1]), pv
    # resumo: colunas 1 pedido 2 modo 3 descartado 4 chave 5 valor
    for chave in ("decode_s", "prefill_resto_s"):
        for pedido, modo in (("2", "parede"), ("5", "parede"), ("4", "desligado"), ("7", "desligado")):
            alvo = lambda c, chave=chave, pedido=pedido: c[1] == pedido and c[4] == chave
            for rot, fn in (("ausente", tira(alvo)), ("NaN", troca(alvo, 5, "nan")), ("Inf", troca(alvo, 5, "inf")), ("zero", troca(alvo, 5, "0")), ("negativo", troca(alvo, 5, "-1.0")), ("lixo", troca(alvo, 5, "NA"))):
                out, dec, pv = adultera("p2", f_resumo=fn)
                assert pv[0] is False and dec[0] == "SEM PROVA" and "SEM PROVA" in out, (chave, pedido, modo, rot, pv, dec)
    out, dec, pv = adultera("p3", f_resumo=tira(lambda c: c[1] == "2" and c[4] == "decode_s"))
    assert pv[0] is False and "decode_s" in pv[1], pv
    out, dec, pv = adultera("p3", f_resumo=troca(lambda c: c[1] == "4" and c[4] == "prefill_resto_s", 5, "nan"))
    assert pv[0] is False, pv
    out, dec, pv = adultera("c4", f_resumo=troca(lambda c: c[1] == "2" and c[4] == "decode_s", 5, "nan"))
    assert pv[0] is False and dec[0] == "C" and "CONTROLE c4: SEM PROVA" in out, (pv, dec)
    # numero de medidas por modo: uma a menos ou a mais (pedido 5 parede vira desligado: 1 parede, 3 desligados)
    out, dec, pv = adultera("p2", f_resumo=troca(lambda c: c[1] == "5", 2, "desligado"))
    assert pv[0] is False and "medida(s) de parede" in pv[1], pv
    out, dec, pv = adultera("p3", f_resumo=troca(lambda c: c[1] == "4", 2, "parede"))
    assert pv[0] is False and "medida(s)" in pv[1], pv
    # contadores contra as constantes: decode=8 coerente com o contador, prompt de outro tamanho, p3 com 2217
    out, dec = cena(decode=8)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out and "decode_passos=8" in out, out
    out, dec = cena(tokens_prompt=54)
    assert dec[0] == "SEM PROVA" and "caminho nao mostrou efeito" in out, out
    out, dec = cena(alt={"p4": dict(tokens_prompt=37), "p2": dict(tokens_prompt=53), "p3": dict(tokens_prompt=2217)})
    assert dec[0] == "C", dec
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
