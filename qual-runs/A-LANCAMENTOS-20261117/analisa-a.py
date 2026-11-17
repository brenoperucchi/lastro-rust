#!/usr/bin/env python3
"""A (lancamentos por token): aplica a regra CONGELADA (CRITERIO.md, secao 3) as tabelas do teste rascunho_integra (chave LASTRO_RASCUNHO: via ref e via fixo, 4 prompts, prefill e decode,
mais a contagem de operacoes de GPU por token de decode). Uso:
  analisa-a.py <prefixo>      (le <prefixo>.resumo.tsv e <prefixo>.passos.tsv e, na MESMA pasta, validade-a.txt escrito pelo roteiro no fim da janela;
                               so decide se a validade da mesma execucao for coerente e os hashes das duas tabelas baterem)
  analisa-a.py autoteste
Nenhuma constante da regra vem do dado: os limites do teste (lim_cruzado_*) sao conferidos contra as constantes abaixo. Falha FECHADA: tabela ausente, ilegivel, com celula nao
numerica, NaN ou fora do roteiro e SEM PROVA, nunca SUCESSO. O microbench nao existe nesta unidade."""
import sys, csv, os, hashlib, statistics

VIAS = ("ref", "fixo")
CASOS = [("p2", 16), ("p4", 16), ("p1", 16), ("p3", 4)]          # (prompt, passos de decode), na ordem do roteiro
TOKENS = {"p2": 53, "p4": 37, "p1": 5, "p3": 2217}               # tokens de prompt (dumps do G-1); o teste grava prefill_tokens e o analisador confere
PEQUENOS = ("p2", "p4", "p1")                                    # entram na decisao de decode
CAMADAS = 40
SEQ_PEQUENO = [("ref", 1), ("fixo", 1), ("ref", 0), ("fixo", 0), ("fixo", 0), ("ref", 0)]   # (via, descartado)
SEQ_P3 = [("ref", 1), ("fixo", 0), ("ref", 0)]
ROTEIRO = []
for _c, _d in CASOS:
    for _v, _x in (SEQ_P3 if _c == "p3" else SEQ_PEQUENO):
        ROTEIRO.append((_c, _v, _x))                              # (caso, via, descartado) do pedido 1 a 21
X_GANHO = 1.08        # SUCESSO: ms por passo de decode (agregado de p2, p4 e p1) ref / fixo >= 1,08 (>= 1,5 ms de 18,75; meta minima realista, ver CRITERIO.md 3)
X_PISO = 1.04         # e em CADA um dos tres prompts pequenos >= 1,04
X_AMBICIOSA = 1.15    # SO RELATO: o ganho que a estimativa otimista do plano (4 ms) sustentaria; nunca decide
P_MIN = 0.95          # prefill: razao ref_s / fixo_s (= razao de tok/s fixo / ref) >= 0,95, no agregado dos pequenos e no p3 separado
DISP = 0.05           # as duas medianas de uma via (pedidos medidos) de um prompt diferem entre si ate 5% da media; senao NAO DECIDE
EMPATE = (0.95, 1.05)  # ganho dentro desta faixa e rotulado EMPATE (e NAO MELHORA)
CRUZ_L2 = 2.0e-6      # limite cruzado fixo x ref, L2 relativo (o do G12)
CRUZ_ABS = 2.8371810914e-05   # limite cruzado fixo x ref, abs (o do G12)
FORCADOS = 5
TETO_NOMINAL = 12 * 1024 ** 3
CAMPOS_PEDIDO = ("decode_mediana_ms", "decode_passos", "prefill_tokens", "prefill_s", "ids_gerados", "cruzado_l2_max", "cruzado_abs_max", "falhas", "div_passo", "div_gap",
                 "rascunho_chamadas_ref", "rascunho_chamadas_fixo", "experts_chamadas_ref", "experts_chamadas_grade", "chamadas_esperadas")
OPS = ("kernel", "aloca", "sobe", "baixa", "sync")
OPS_TOKENS = 16                      # passos de decode do pedido de contagem (p2)
ALOCA_MAX_FRAC = 0.02                # prova de efeito: aloca(fixo) <= 2% de aloca(ref) por token
TOTAL_MAX_FRAC = 0.85                # prova de efeito: operacoes de GPU totais (fixo) <= 85% das de ref (o plano espera 73%)
CHAVES_FIXAS = (("chave_densa", "v2a"), ("chave_experts", "v2a"), ("chave_agrupamento", "grade"))


def linha_ok(r, esperado):
    """ValueError se a linha nao tem EXATAMENTE as colunas do cabecalho: coluna ausente (valor None) ou excedente (chave None do DictReader)."""
    if not isinstance(r, dict) or list(r.keys()) != list(esperado) or any(not isinstance(v, str) for v in r.values()):
        raise ValueError("linha com colunas ausentes ou excedentes")


def le_tsv(caminho, esperado):
    with open(caminho) as f:
        r = csv.DictReader(f, delimiter="\t")
        if r.fieldnames != esperado:
            raise ValueError(f"cabecalho inesperado em {caminho}")
        linhas = list(r)
    for n, l in enumerate(linhas, start=2):
        try:
            linha_ok(l, esperado)
        except ValueError:
            raise ValueError(f"linha {n} de {caminho} com colunas ausentes ou excedentes")
    return linhas


COLS_RESUMO = ["pedido", "caso", "via", "descartado", "campo", "valor"]
COLS_PASSOS = ["pedido", "caso", "via", "descartado", "passo", "ms", "id", "margem"]


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def organiza(resumo, passos):
    pedidos, geral = {}, {}
    for r in resumo:
        linha_ok(r, COLS_RESUMO)
        p = int(r["pedido"])
        if p == 0:
            geral[r["campo"]] = r["valor"]
        else:
            d = pedidos.setdefault(p, {"_caso": r["caso"], "_via": r["via"], "_desc": int(r["descartado"])})
            if (d["_caso"], d["_via"], d["_desc"]) != (r["caso"], r["via"], int(r["descartado"])):
                raise ValueError(f"pedido {p} com caso, via ou descartado inconsistente")
            if r["campo"] in d:
                raise ValueError(f"pedido {p} com o campo {r['campo']} repetido")
            d[r["campo"]] = r["valor"]
    ps = {}
    for r in passos:
        linha_ok(r, COLS_PASSOS)
        ps.setdefault(int(r["pedido"]), []).append((int(r["passo"]), r["ms"], int(r["id"]), num(r["margem"]), r["caso"], r["via"], int(r["descartado"])))
    return pedidos, geral, ps


def mediana_passos(pl, n):
    ms = [num(m) for (p, m, _, _, _, _, _) in pl if p >= 1]
    return None if len(ms) != n or None in ms else statistics.median(ms)


def valida_estrutura(pedidos, geral, ps):
    """None se o roteiro e as tabelas estao completos e coerentes; senao o motivo (vira SEM PROVA)."""
    if sorted(pedidos) != list(range(1, len(ROTEIRO) + 1)):
        return "pedidos diferentes do roteiro congelado"
    decode = dict(CASOS)
    for i, (caso, via, desc) in enumerate(ROTEIRO, start=1):
        d = pedidos[i]
        if (d["_caso"], d["_via"], d["_desc"]) != (caso, via, desc):
            return f"pedido {i} fora do roteiro (esperado {caso} {via}, descartado={desc})"
        for k in CAMPOS_PEDIDO:
            if k not in d:
                return f"pedido {i} sem o campo {k}"
        n = decode[caso]
        if num(d["decode_passos"]) != n or num(d["prefill_tokens"]) != TOKENS[caso]:
            return f"pedido {i}: decode_passos ou prefill_tokens diferentes do congelado"
        pl = ps.get(i, [])
        if sorted(p for (p, _, _, _, _, _, _) in pl) != list(range(n + 1)):
            return f"pedido {i}: passos incompletos"
        if any((c, v, x) != (caso, via, desc) for (_, _, _, _, c, v, x) in pl):
            return f"pedido {i}: tabela de passos com caso, via ou descartado diferente"
        md = mediana_passos(pl, n)
        rm = num(d["decode_mediana_ms"])
        if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:
            return f"pedido {i}: mediana do resumo diferente da recalculada dos passos"
        pf = num(d["prefill_s"])
        if pf is None or pf <= 0:
            return f"pedido {i}: prefill_s ausente ou nao positivo"
        for k in ("cruzado_l2_max", "cruzado_abs_max", "falhas"):
            if num(d[k]) is None or num(d[k]) < 0:
                return f"pedido {i}: {k} ausente, nao numerico, NaN ou negativo ({d[k]!r})"
        if any(m is None for (p, _, _, m, _, _, _) in pl):
            return f"pedido {i}: margem ausente, nao numerica ou NaN na tabela de passos"
        ids = d["ids_gerados"].split(",")
        if len(ids) != n + 1 or any(not x.isdigit() for x in ids) or [str(i2) for (p, _, i2, _, _, _, _) in sorted(pl)] != ids:
            return f"pedido {i}: ids do resumo diferentes dos da tabela de passos"
    for k, ref in (("lim_cruzado_l2", CRUZ_L2), ("lim_cruzado_abs", CRUZ_ABS)):
        v = num(geral.get(k))
        if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:
            return f"{k} do teste diferente do congelado"
    teto, pico = num(geral.get("vram_teto_nominal")), num(geral.get("vram_pico_processo"))
    if teto != TETO_NOMINAL or pico is None:
        return "teto nominal ou pico de VRAM ausente"
    for k, v in CHAVES_FIXAS:
        if geral.get(k) != v:
            return f"{k} do teste diferente de {v}"
    if num(geral.get("ops_tokens")) != OPS_TOKENS:
        return "ops_tokens diferente do congelado"
    for via in VIAS:
        for op in OPS:
            v = num(geral.get(f"ops_{via}_{op}"))
            if v is None or v < 0 or v != int(v) or (op == "kernel" and v == 0):
                return f"contagem de operacoes ops_{via}_{op} ausente, ilegivel ou invalida"
    return None


def pedidos_do_caso(caso):
    return [i for i, (c, _, _) in enumerate(ROTEIRO, start=1) if c == caso]


def corretude(pedidos, ps):
    """(ok, motivos). Falhas contra o dump (C1) em todo pedido de todo prompt; cruzado (C2) e ids (C3) nos pedidos fixo, contra o primeiro pedido (ref) do MESMO prompt.
    C3: os ids sao validados ATE o primeiro id divergente da referencia INCLUSIVE; o primeiro desvio so e aceito em passo livre (>= 5) com gap <= 2 x CRUZ_ABS.
    O sufixo depois do primeiro desvio NAO e comparado (prefixos autorregressivos diferentes)."""
    motivos = []
    for caso, _ in CASOS:
        ids_pedidos = pedidos_do_caso(caso)
        ref_ids = [i2 for (p, _, i2, _, _, _, _) in sorted(ps[ids_pedidos[0]])]
        for i in ids_pedidos:
            d = pedidos[i]
            if num(d["falhas"]) != 0:
                motivos.append(f"pedido {i} ({caso} {d['_via']}): falhas={d['falhas']} no teste (limite D contra o dump)")
            if d["_via"] != "fixo":
                continue
            l2, ab = num(d["cruzado_l2_max"]), num(d["cruzado_abs_max"])
            if l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS:
                motivos.append(f"pedido {i} ({caso} fixo): diferenca de logits contra o ref fora do limite (L2 {d['cruzado_l2_max']}, abs {d['cruzado_abs_max']})")
            ids = [i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])]
            div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)
            if str(div if div is not None else "-") != d["div_passo"]:
                motivos.append(f"pedido {i} ({caso} fixo): primeiro desvio de id {div} diferente do registrado pelo teste ({d['div_passo']})")
            elif div is not None:
                gap = num(d["div_gap"])
                if not (div >= FORCADOS and gap is not None and gap <= 2 * CRUZ_ABS):
                    motivos.append(f"pedido {i} ({caso} fixo): primeiro id diferente do ref no passo {div} (gap {d['div_gap']}): nao e empate de logits")
            elif d["div_gap"] != "-":
                motivos.append(f"pedido {i} ({caso} fixo): sem desvio mas com div_gap registrado")
    return (not motivos), motivos


def caminho_ok(pedidos):
    """None se, em TODO pedido, o contador do rascunho do caminho pedido bate com (tokens de prompt + passos) x 40 e o da outra chave e zero, E o agrupamento dos experts rodou
    (experts_chamadas_grade = esperado, experts_chamadas_ref = 0) nos dois modos; senao o motivo (SEM PROVA)."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        d = pedidos[i]
        esp = (TOKENS[caso] + dict(CASOS)[caso]) * CAMADAS
        r, f, e = num(d["rascunho_chamadas_ref"]), num(d["rascunho_chamadas_fixo"]), num(d["chamadas_esperadas"])
        er, eg = num(d["experts_chamadas_ref"]), num(d["experts_chamadas_grade"])
        if e != esp:
            return f"pedido {i}: chamadas_esperadas {d['chamadas_esperadas']} diferente de {esp}"
        alvo, outro = (r, f) if via == "ref" else (f, r)
        if alvo != esp or outro != 0:
            return f"pedido {i} ({caso} {via}): o rascunho nao rodou como esperado (ref {d['rascunho_chamadas_ref']}, fixo {d['rascunho_chamadas_fixo']}, esperado {esp} em {via} e 0 na outra)"
        if eg != esp or er != 0:
            return f"pedido {i} ({caso} {via}): o agrupamento dos experts nao rodou como esperado (grade {d['experts_chamadas_grade']}, ref {d['experts_chamadas_ref']}, esperado {esp} e 0)"
    return None


def ops_por_token(geral, via):
    return {op: int(num(geral[f"ops_{via}_{op}"])) / OPS_TOKENS for op in OPS}


def ops_efeito(geral):
    """None se a contagem de operacoes de GPU mostra o efeito declarado; senao (rotulo, motivo): SEM PROVA se a alocacao ou o total nao cairam como o plano declara
    (o mecanismo nao mostrou efeito). Os kernels por token (REPROVA) sao comparados em decide(), antes do caminho (ordem do CRITERIO §3)."""
    ref = {op: int(num(geral[f"ops_ref_{op}"])) for op in OPS}
    fix = {op: int(num(geral[f"ops_fixo_{op}"])) for op in OPS}
    if ref["aloca"] <= 0:
        return ("SEM PROVA", "a contagem de ref nao tem alocacao: a medida da contagem nao e confiavel")
    if fix["aloca"] > ALOCA_MAX_FRAC * ref["aloca"]:
        return ("SEM PROVA", f"o fixo nao mostrou efeito na alocacao (aloca ref {ref['aloca']}, fixo {fix['aloca']}, limite {ALOCA_MAX_FRAC:.0%} do ref)")
    tr, tf = sum(ref.values()), sum(fix.values())
    if tf > TOTAL_MAX_FRAC * tr:
        return ("SEM PROVA", f"o fixo nao mostrou efeito no total de operacoes de GPU (ref {tr}, fixo {tf}, limite {TOTAL_MAX_FRAC:.0%} do ref)")
    return None


def medidos(pedidos, caso, via):
    return [i for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == via and pedidos[i]["_desc"] == 0]


def decide(resumo, passos):
    try:
        pedidos, geral, ps = organiza(resumo, passos)
    except (ValueError, KeyError) as e:
        return "SEM PROVA (tabela ilegivel: " + str(e) + ")", []
    erro = valida_estrutura(pedidos, geral, ps)
    if erro:
        return f"SEM PROVA ({erro})", []
    ok, motivos = corretude(pedidos, ps)
    linhas = [f"  {m}" for m in motivos]
    if not ok:
        return "REPROVA (corretude: " + "; ".join(motivos[:3]) + ")", linhas
    if float(geral["vram_pico_processo"]) > TETO_NOMINAL:
        return "REPROVA (VRAM acima do teto nominal de 12 GiB)", linhas
    kr, kf = int(num(geral["ops_ref_kernel"])), int(num(geral["ops_fixo_kernel"]))
    if kr != kf:   # REPROVA vem antes de qualquer SEM PROVA de caminho ou de efeito (CRITERIO §3)
        return f"REPROVA (contagem de operacoes: o numero de kernels por token mudou (ref {kr}, fixo {kf} em {OPS_TOKENS} passos): a unidade promete os mesmos kernels)", linhas
    erro = caminho_ok(pedidos)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    for via in VIAS:
        p = ops_por_token(geral, via)
        linhas.append(f"  operacoes de GPU por token de decode (p2, {via}): " + ", ".join(f"{op} {p[op]:.1f}" for op in OPS) + f", total {sum(p.values()):.1f}")
    ef = ops_efeito(geral)
    if ef:
        return f"{ef[0]} (contagem de operacoes: {ef[1]})", linhas
    # referencia reprodutivel: os pedidos ref de cada prompt dao os mesmos ids entre si (recalculado das tabelas)
    for caso, _ in CASOS:
        refs = [tuple(i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])) for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == "ref"]
        if len(set(refs)) != 1:
            return f"NAO DECIDE (os pedidos ref de {caso} nao deram os mesmos ids entre si: a referencia nao e reprodutivel)", linhas
    if geral.get("ref_ids_iguais") != "true":
        return "NAO DECIDE (o teste registrou ref_ids_iguais diferente de true)", linhas
    # decode: duas medidas por via, em cada prompt pequeno
    med = {}
    for caso in PEQUENOS:
        for via in VIAS:
            ms = [num(pedidos[i]["decode_mediana_ms"]) for i in medidos(pedidos, caso, via)]
            if len(ms) != 2 or None in ms:
                return f"SEM PROVA (faltam as duas medidas de {via} em {caso})", linhas
            media = sum(ms) / 2
            if abs(ms[0] - ms[1]) / media > DISP:
                return f"NAO DECIDE (as duas medidas de {via} em {caso} diferem {abs(ms[0] - ms[1]) / media:.3f} da media; limite {DISP})", linhas + [f"  {caso} {via}: {ms[0]:.3f} e {ms[1]:.3f} ms"]
            med[(caso, via)] = media
    soma_ref, soma_fixo = sum(med[(c, "ref")] for c in PEQUENOS), sum(med[(c, "fixo")] for c in PEQUENOS)
    ganho = soma_ref / soma_fixo
    por_caso = {c: med[(c, "ref")] / med[(c, "fixo")] for c in PEQUENOS}
    # prefill: razao de tempo ref / fixo (mesmos tokens), agregado dos pequenos (todos os pedidos medidos) e p3 separado
    def pre(casos, via):
        return sum(num(pedidos[i]["prefill_s"]) for c in casos for i in medidos(pedidos, c, via))
    for c in ("p3",):
        if len(medidos(pedidos, c, "ref")) != 1 or len(medidos(pedidos, c, "fixo")) != 1:
            return "SEM PROVA (faltam as medidas de prefill do p3)", linhas
    pre_peq = pre(PEQUENOS, "ref") / pre(PEQUENOS, "fixo")
    pre_p3 = pre(("p3",), "ref") / pre(("p3",), "fixo")
    linhas.append(f"  decode: ref {soma_ref / 3:.3f} ms/passo, fixo {soma_fixo / 3:.3f} ms/passo (medias dos 3 prompts), ganho agregado {ganho:.3f}x; por prompt " +
                  ", ".join(f"{c} {por_caso[c]:.3f}x" for c in PEQUENOS))
    linhas.append(f"  economia por passo (media dos 3 prompts): {(soma_ref - soma_fixo) / 3:.3f} ms; ganho ambicioso {X_AMBICIOSA} (so relato): {'atingido' if ganho >= X_AMBICIOSA else 'nao atingido'}")
    linhas.append(f"  prefill (razao de tok/s fixo/ref): pequenos {pre_peq:.3f}, p3 {pre_p3:.3f} (minimo {P_MIN})")
    bits = [pedidos[i].get("igual_ref_bit_a_bit", "-") for i in sorted(pedidos) if pedidos[i]["_via"] == "fixo"]
    linhas.append(f"  igualdade bit a bit com o ref (relato, nao exigida) nos pedidos fixo: {','.join(bits)}")
    if pre_peq < P_MIN or pre_p3 < P_MIN:
        return f"NAO MELHORA (REGRIDE NO PREFILL: pequenos {pre_peq:.3f}, p3 {pre_p3:.3f}, minimo {P_MIN}; corretude ok)", linhas
    if ganho >= X_GANHO and all(v >= X_PISO for v in por_caso.values()):
        return f"SUCESSO (corretude ok; ganho de decode {ganho:.3f}x >= {X_GANHO}, piso por prompt {min(por_caso.values()):.3f}x >= {X_PISO}; prefill sem regressao)", linhas
    if ganho >= X_GANHO:
        pior = min(por_caso, key=por_caso.get)
        return f"NAO MELHORA (PISO POR PROMPT: {pior} {por_caso[pior]:.3f}x < {X_PISO}; ganho agregado {ganho:.3f}x; corretude ok)", linhas
    rot = "EMPATE" if EMPATE[0] <= ganho <= EMPATE[1] else ("PIOR" if ganho < EMPATE[0] else "ABAIXO DA META")
    return f"NAO MELHORA ({rot}: ganho de decode {ganho:.3f}x < {X_GANHO}; corretude ok)", linhas


def le_validade(texto):
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != "A-VALIDADE v1" or ls[-1] != "FIM-VALIDADE":
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if "estado" in kv else None


def decide_com_validade(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura=None):
    """erro_leitura: motivo de ler as tabelas (ValueError do le_tsv); a classificacao da validade segue igual, mas a analise das tabelas vira SEM PROVA (tabela ilegivel)."""
    def analisa():
        return (f"SEM PROVA (tabela ilegivel: {erro_leitura})", []) if erro_leitura else decide(resumo, passos)
    v = le_validade(texto_validade)
    if v is None:
        return "SEM PROVA (evidencia de validade da janela ausente ou malformada: nenhuma decisao)", []
    for campo in ("estado", "rc", "veredito", "resumo_sha256", "passos_sha256"):
        if campo not in v:
            return f"SEM PROVA (registro de validade sem o campo {campo}: nenhuma decisao)", []
    if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:
        return "SEM PROVA (as tabelas lidas nao sao as da execucao validada: hash diferente)", []
    if v["estado"] == "VALIDA":
        if v["rc"] != "0" or v["veredito"] != "VALIDO":
            return f"SEM PROVA (registro contraditorio: estado=VALIDA com rc={v['rc']} e veredito={v['veredito']})", []
        return analisa()
    if v["veredito"] == "REPROVA":
        r, ls = analisa()
        return f"REPROVA (veredito do teste na janela: REPROVA, rc={v['rc']}; analise das tabelas: {r})", ls
    return f"SEM PROVA (janela {v['estado']}, rc={v['rc']}, veredito={v['veredito']}: nenhuma decisao)", []


def relatorio(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura=None):
    v, linhas = decide_com_validade(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura)
    for l in linhas:
        print(l)
    print("DECISAO:", v)
    return v


def rust_e(x):
    """Formato `{:e}` do Rust (menor representacao que volta ao mesmo f64): 2.8371810914e-5, 2e-6, 0e0."""
    from decimal import Decimal
    if x == 0:
        return "0e0"
    t = Decimal(repr(float(x))).normalize()
    sinal, digs, exp = t.as_tuple()
    ds = "".join(map(str, digs))
    e = exp + len(ds) - 1
    return ("-" if sinal else "") + ds[0] + ("." + ds[1:] if len(ds) > 1 else "") + "e" + str(e)


def autoteste():
    assert rust_e(CRUZ_ABS) == "2.8371810914e-5" and rust_e(CRUZ_L2) == "2e-6" and rust_e(0.5) == "5e-1" and rust_e(123.0) == "1.23e2" and float(rust_e(CRUZ_ABS)) == CRUZ_ABS
    assert len(ROTEIRO) == 21 and ROTEIRO[0] == ("p2", "ref", 1) and ROTEIRO[-1] == ("p3", "ref", 0)
    gap_ref = {}   # passo -> gap gravado pelo teste (padrao: gap largo)

    def sint(ms=None, pre=None, divs=None, cruz=None, falhas=None, ref_ids="true", pico=7 * 1024 ** 3, lims=None, cham=None, exp=None, ops=None, sem=(), chaves=None, ops_tokens=None, nan_em=None):
        """ms = {pedido: ms por passo}; pre = {pedido: prefill_s}; divs = {pedido: {passo: id}}; cruz = {pedido: (l2, abs)}; falhas = {pedido: n}; cham = {pedido: (ref, fixo)} (contadores do rascunho); exp = {pedido: (ref, grade)} (contadores dos experts); ops = {(via, op): n}; sem = campos gerais omitidos; nan_em = {(pedido, campo): texto}."""
        res, pas = [], []
        dec = dict(CASOS)
        for i, (caso, via, d) in enumerate(ROTEIRO, start=1):
            n = dec[caso]
            ids = [100 + k for k in range(n + 1)]
            if divs and i in divs:
                for pp, vv in divs[i].items():
                    ids[pp] = vv
            base_ms = 53.0 if via == "ref" else 45.0
            msi = (ms or {}).get(i, base_ms)
            l2, ab = (cruz or {}).get(i, (1e-7, 1e-6) if via == "fixo" else (0.0, 0.0))
            esp = (TOKENS[caso] + n) * CAMADAS
            r, g = (cham or {}).get(i, (esp, 0) if via == "ref" else (0, esp))
            er, eg = (exp or {}).get(i, (0, esp))
            campos = {"decode_mediana_ms": f"{msi:.4f}", "decode_passos": str(n), "prefill_tokens": str(TOKENS[caso]), "prefill_s": f"{(pre or {}).get(i, 10.0):.6f}",
                      "ids_gerados": ",".join(map(str, ids)), "cruzado_l2_max": rust_e(l2), "cruzado_abs_max": rust_e(ab), "falhas": str((falhas or {}).get(i, 0)),
                      "div_passo": "-", "div_gap": "-", "rascunho_chamadas_ref": str(r), "rascunho_chamadas_fixo": str(g), "experts_chamadas_ref": str(er), "experts_chamadas_grade": str(eg),
                      "chamadas_esperadas": str(esp), "igual_ref_bit_a_bit": "true"}
            for (pp, kk), tt in (nan_em or {}).items():
                if pp == i:
                    campos[kk] = tt
            if divs and i in divs:
                campos["div_passo"] = str(min(divs[i]))
                campos["div_gap"] = rust_e(gap_ref.get(min(divs[i]), 5.0))
            for k, v in campos.items():
                res.append({"pedido": str(i), "caso": caso, "via": via, "descartado": str(d), "campo": k, "valor": v})
            for p in range(n + 1):
                pas.append({"pedido": str(i), "caso": caso, "via": via, "descartado": str(d), "passo": str(p), "ms": "n/d" if p == 0 else f"{msi:.4f}", "id": str(ids[p]), "margem": rust_e(5.0)})
        l = lims or (CRUZ_L2, CRUZ_ABS)
        for k, v in [("lim_cruzado_l2", l[0] if isinstance(l[0], str) else rust_e(l[0])), ("lim_cruzado_abs", l[1] if isinstance(l[1], str) else rust_e(l[1])), ("vram_teto_nominal", str(TETO_NOMINAL)),
                     ("vram_pico_processo", str(pico)), ("ref_ids_iguais", ref_ids), ("ops_tokens", str(ops_tokens if ops_tokens is not None else OPS_TOKENS))]:
            res.append({"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": k, "valor": v})
        for k, v in (chaves or dict(CHAVES_FIXAS)).items():
            res.append({"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": k, "valor": v})
        base_ops = {"ref": dict(kernel=972, aloca=372, sobe=262, baixa=333, sync=40), "fixo": dict(kernel=972, aloca=0, sobe=182, baixa=253, sync=40)}
        for via in VIAS:
            for op in OPS:
                n = (ops or {}).get((via, op), base_ops[via][op] * OPS_TOKENS)
                res.append({"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": f"ops_{via}_{op}", "valor": str(n)})
        res = [x for x in res if not (x["pedido"] == "0" and x["campo"] in sem)]
        return res, pas

    def cl(**kw):
        return decide(*sint(**kw))[0]

    def pid(caso, via, k=0):   # numero do k-esimo pedido MEDIDO (descartado=0) da via no prompt
        return [i for i, (c, v, d) in enumerate(ROTEIRO, start=1) if c == caso and v == via and d == 0][k]
    PEQ = {c: [pid(c, "ref", 0), pid(c, "ref", 1), pid(c, "fixo", 0), pid(c, "fixo", 1)] for c in PEQUENOS}

    def ms_fixo(g, caso="p2"):
        return {PEQ[c][2]: 53.0 / g for c in PEQUENOS} | {PEQ[c][3]: 53.0 / g for c in PEQUENOS}
    ok = cl()
    assert ok.startswith("SUCESSO"), ok   # 53 / 45 = 1,178 em todos
    # fronteira do ganho agregado (X_GANHO = 1,08): 1,09 passa, 1,07 nao (ABAIXO DA META)
    assert cl(ms=ms_fixo(1.09)).startswith("SUCESSO"), cl(ms=ms_fixo(1.09))
    assert "ABAIXO DA META" in cl(ms=ms_fixo(1.07)), cl(ms=ms_fixo(1.07))
    # fronteira exata (>=): ref 54,0 e fixo 50,0 = 1,08 passa; fixo 50,01 nao (em todos os prompts)
    assert cl(ms={i: 54.0 for c in PEQUENOS for i in PEQ[c][:2]} | {i: 50.0 for c in PEQUENOS for i in PEQ[c][2:]}).startswith("SUCESSO")
    assert cl(ms={i: 54.0 for c in PEQUENOS for i in PEQ[c][:2]} | {i: 50.01 for c in PEQUENOS for i in PEQ[c][2:]}).startswith("NAO MELHORA")
    # piso por prompt (X_PISO = 1,04): um prompt a 1,04 exato passa, abaixo reprova o rotulo (NAO MELHORA piso) mesmo com agregado alto
    m = ms_fixo(53.0 / 40.0)
    m.update({PEQ["p1"][0]: 52.0, PEQ["p1"][1]: 52.0, PEQ["p1"][2]: 50.0, PEQ["p1"][3]: 50.0})   # agregado alto (p2, p4 em 1,325), p1 no piso exato (52,0 / 50,0 = 1,04)
    assert cl(ms=m).startswith("SUCESSO"), cl(ms=m)
    m.update({PEQ["p1"][0]: 51.9, PEQ["p1"][1]: 51.9})   # 51,9 / 50,0 = 1,038
    assert "PISO POR PROMPT" in cl(ms=m), cl(ms=m)
    # empate e pior
    assert "EMPATE" in cl(ms=ms_fixo(1.0))
    assert "PIOR" in cl(ms=ms_fixo(0.8))
    # prefill: regressao reprova o rotulo; fronteira exata de 0,95 passa (ref 19 s, fixo 20 s = 0,95), 20,1 s nao
    def prefs(ref_s, fixo_s, casos):
        return {i: (ref_s if v == "ref" else fixo_s) for i, (c, v, d) in enumerate(ROTEIRO, start=1) if c in casos}
    assert cl(pre=prefs(19.0, 20.0, PEQUENOS)).startswith("SUCESSO"), cl(pre=prefs(19.0, 20.0, PEQUENOS))
    assert "REGRIDE NO PREFILL" in cl(pre=prefs(19.0, 20.1, PEQUENOS)), cl(pre=prefs(19.0, 20.1, PEQUENOS))
    p3g = pid("p3", "fixo")
    assert cl(pre=prefs(19.0, 20.0, ("p3",))).startswith("SUCESSO"), cl(pre=prefs(19.0, 20.0, ("p3",)))
    assert "REGRIDE NO PREFILL" in cl(pre=prefs(19.0, 20.1, ("p3",)))
    # prefill melhor em p3 nao compensa regressao nos pequenos (separados) e vice-versa
    assert "REGRIDE NO PREFILL" in cl(pre=prefs(19.0, 20.1, PEQUENOS) | prefs(50.0, 5.0, ("p3",)))
    assert "REGRIDE NO PREFILL" in cl(pre=prefs(19.0, 20.1, ("p3",)) | prefs(50.0, 5.0, PEQUENOS))
    # evidencia do caminho: contador errado em qualquer pedido = SEM PROVA (nao e corretude)
    g1 = PEQ["p2"][2]
    esp_p2 = (TOKENS["p2"] + 16) * CAMADAS
    assert cl(cham={g1: (0, esp_p2 - 1)}).startswith("SEM PROVA"), cl(cham={g1: (0, esp_p2 - 1)})
    assert cl(cham={g1: (esp_p2, 0)}).startswith("SEM PROVA")                  # o pedido fixo rodou so no ref
    assert cl(cham={g1: (1, esp_p2)}).startswith("SEM PROVA")                  # os dois caminhos tocados no mesmo pedido
    assert cl(cham={PEQ["p4"][0]: (0, (TOKENS["p4"] + 16) * CAMADAS)}).startswith("SEM PROVA")   # ref que rodou o fixo
    assert cl(cham={pid("p3", "fixo"): (0, 0)}).startswith("SEM PROVA")
    r, p = sint(); [x.update(valor="1") for x in r if x["pedido"] == "1" and x["campo"] == "chamadas_esperadas"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(valor="40") for x in r if x["pedido"] == "1" and x["campo"] == "prefill_tokens"]; assert decide(r, p)[0].startswith("SEM PROVA")
    # VRAM acima do teto reprova antes do caminho; no limite exato passa
    assert cl(pico=TETO_NOMINAL + 1).startswith("REPROVA")
    assert cl(pico=TETO_NOMINAL).startswith("SUCESSO")
    assert cl(pico=13 * 1024 ** 3, cham={g1: (0, 0)}).startswith("REPROVA")
    # mediana ausente: SEM PROVA
    r, p = sint(); r = [x for x in r if not (x["pedido"] == "3" and x["campo"] == "decode_mediana_ms")]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(valor="n/d") for x in r if x["pedido"] == "3" and x["campo"] == "decode_mediana_ms"]; assert decide(r, p)[0].startswith("SEM PROVA")
    # contadores dos experts (o agrupamento tem de rodar nos DOIS modos) e chaves fixas
    assert cl(exp={g1: (esp_p2, 0)}).startswith("SEM PROVA"), cl(exp={g1: (esp_p2, 0)})      # o agrupamento nao rodou (laco por expert)
    assert cl(exp={1: (1, esp_p2)}).startswith("SEM PROVA")
    assert cl(chaves={"chave_densa": "v2a", "chave_experts": "v2a", "chave_agrupamento": "ref"}).startswith("SEM PROVA")
    assert cl(chaves={"chave_densa": "v1", "chave_experts": "v2a", "chave_agrupamento": "grade"}).startswith("SEM PROVA")
    assert cl(sem=("chave_agrupamento",)).startswith("SEM PROVA")
    # celulas numericas: NaN, texto ou negativo em campo exigido = SEM PROVA (fecha, nunca vira SUCESSO nem REPROVA)
    for campo, ruim in (("cruzado_l2_max", "NaN"), ("cruzado_abs_max", "nan"), ("cruzado_abs_max", "inf"), ("cruzado_l2_max", "abc"), ("cruzado_l2_max", "-1e-7"), ("falhas", "NaN"), ("prefill_s", "NaN"), ("decode_mediana_ms", "NaN")):
        assert cl(nan_em={(PEQ["p2"][2], campo): ruim}).startswith("SEM PROVA"), (campo, ruim, cl(nan_em={(PEQ["p2"][2], campo): ruim}))
    r_, p_ = sint(); [x.update(margem="NaN") for x in p_ if x["pedido"] == "5" and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    # contagem de operacoes: ausente, ilegivel, fora do congelado ou sem efeito
    for ruim in ("aloca", "sobe", "baixa", "sync", "kernel"):
        assert cl(sem=(f"ops_ref_{ruim}",)).startswith("SEM PROVA"), ruim
        assert cl(sem=(f"ops_fixo_{ruim}",)).startswith("SEM PROVA"), ruim
    assert cl(ops={("fixo", "aloca"): "NaN"}).startswith("SEM PROVA")
    assert cl(ops={("ref", "kernel"): 0, ("fixo", "kernel"): 0}).startswith("SEM PROVA")
    assert cl(ops={("fixo", "sobe"): -1}).startswith("SEM PROVA")
    assert cl(ops_tokens=15).startswith("SEM PROVA")
    assert cl(ops={("fixo", "kernel"): 972 * OPS_TOKENS + 1}).startswith("REPROVA (contagem de operacoes"), cl(ops={("fixo", "kernel"): 972 * OPS_TOKENS + 1})   # os kernels mudaram
    # REPROVA por kernels vence o SEM PROVA de caminho e de agrupamento (achado 1 do parecer 271)
    assert cl(cham={g1: (0, 0)}, ops={("fixo", "kernel"): 972 * OPS_TOKENS + 1}).startswith("REPROVA (contagem de operacoes"), cl(cham={g1: (0, 0)}, ops={("fixo", "kernel"): 972 * OPS_TOKENS + 1})
    assert cl(exp={g1: (2760, 0)}, ops={("fixo", "kernel"): 972 * OPS_TOKENS + 1}).startswith("REPROVA (contagem de operacoes"), cl(exp={g1: (2760, 0)}, ops={("fixo", "kernel"): 972 * OPS_TOKENS + 1})
    assert cl(ops={("ref", "aloca"): 0}).startswith("SEM PROVA")                       # a medida de ref nao tem alocacao
    n_ref = 372 * OPS_TOKENS
    lim_a = int(ALOCA_MAX_FRAC * n_ref)                                               # 119
    assert cl(ops={("fixo", "aloca"): lim_a}).startswith("SUCESSO"), cl(ops={("fixo", "aloca"): lim_a})
    assert cl(ops={("fixo", "aloca"): lim_a + 1}).startswith("SEM PROVA"), cl(ops={("fixo", "aloca"): lim_a + 1})
    tot_ref = (972 + 372 + 262 + 333 + 40) * OPS_TOKENS
    base_f = dict(kernel=972, aloca=0, sobe=182, baixa=253, sync=40)
    # total de fixo no limite (85% do de ref) passa; um a mais nao (a diferenca entra na descida)
    alvo = int(TOTAL_MAX_FRAC * tot_ref)
    extra = alvo - sum(v * OPS_TOKENS for v in base_f.values())
    assert extra > 0
    assert cl(ops={("fixo", "baixa"): 253 * OPS_TOKENS + extra}).startswith("SUCESSO"), cl(ops={("fixo", "baixa"): 253 * OPS_TOKENS + extra})
    assert cl(ops={("fixo", "baixa"): 253 * OPS_TOKENS + extra + 1}).startswith("SEM PROVA")
    assert cl(ops={("fixo", "aloca"): 372 * OPS_TOKENS, ("fixo", "sobe"): 262 * OPS_TOKENS, ("fixo", "baixa"): 333 * OPS_TOKENS}).startswith("SEM PROVA")   # fixo igual ao ref: nenhum efeito
    # so a alocacao zerada (372 a menos de 1979, 81% do ref) ja passa o limite de total de 85%: o limite de total nao exige o corte de sobe e baixa
    assert cl(ops={("fixo", "sobe"): 262 * OPS_TOKENS, ("fixo", "baixa"): 333 * OPS_TOKENS}).startswith("SUCESSO")
    # VRAM e corretude antes da contagem: REPROVA vence SEM PROVA de efeito
    assert cl(pico=TETO_NOMINAL + 1, ops={("fixo", "aloca"): 9999}).startswith("REPROVA")
    assert cl(falhas={PEQ["p2"][0]: 1}, ops={("fixo", "aloca"): 9999}).startswith("REPROVA")
    # CLI: tabelas ausentes ou ilegiveis = SEM PROVA, sem traceback
    import tempfile, io, contextlib
    with tempfile.TemporaryDirectory() as td:
        def cli(pref):
            b = io.StringIO()
            with contextlib.redirect_stdout(b):
                rc = executa(pref)
            return rc, b.getvalue()
        pref = os.path.join(td, "a")
        rc, o = cli(pref); assert rc == 0 and o.startswith("DECISAO: SEM PROVA"), o
        open(pref + ".resumo.tsv", "w").write("pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n")
        rc, o = cli(pref); assert rc == 0 and o.startswith("DECISAO: SEM PROVA"), o
        open(pref + ".passos.tsv", "w").write("lixo\n")
        rc, o = cli(pref); assert o.startswith("DECISAO: SEM PROVA"), o
        os.remove(pref + ".passos.tsv"); os.mkdir(pref + ".passos.tsv")
        rc, o = cli(pref); assert o.startswith("DECISAO: SEM PROVA"), o
    # linhas TSV curtas ou com colunas a mais: ValueError na leitura; direto em decide() = SEM PROVA (nunca excecao)
    with tempfile.TemporaryDirectory() as td:
        def cli2(pref):
            b = io.StringIO()
            with contextlib.redirect_stdout(b):
                rc = executa(pref)
            return b.getvalue()
        def grava(rows, cab, nome):
            with open(nome, "w") as f:
                f.write("\t".join(cab) + "\n")
                for r in rows:
                    f.write("\t".join(r) + "\n")
        rs, ps_ = sint()
        def tsv(res, pas, extra_r=None, extra_p=None):
            pref = os.path.join(td, "t")
            grava([[x[c] for c in COLS_RESUMO] for x in res] + (extra_r or []), COLS_RESUMO, pref + ".resumo.tsv")
            grava([[x[c] for c in COLS_PASSOS] for x in pas] + (extra_p or []), COLS_PASSOS, pref + ".passos.tsv")
            hs = [hashlib.sha256(open(pref + s_, "rb").read()).hexdigest() for s_ in (".resumo.tsv", ".passos.tsv")]
            return pref, hs
        def validade(hs, est, rc, ver):
            open(os.path.join(td, "validade-a.txt"), "w").write(f"A-VALIDADE v1\nestado={est}\nrc={rc}\nveredito={ver}\nresumo_sha256={hs[0]}\npassos_sha256={hs[1]}\nFIM-VALIDADE\n")
        # tabela boa: a CLI decide
        pref, hs = tsv(rs, ps_); validade(hs, "VALIDA", 0, "VALIDO")
        assert cli2(pref).strip().endswith("SUCESSO (corretude ok; ganho de decode 1.178x >= 1.08, piso por prompt 1.178x >= 1.04; prefill sem regressao)") or "DECISAO: SUCESSO" in cli2(pref)
        casos_ruins = {
            "resumo curto": dict(extra_r=[["1"]]),
            "resumo ids sem valor": dict(extra_r=[["1", "p2", "ref", "1", "ids_gerados"]]),
            "resumo excedente": dict(extra_r=[["1", "p2", "ref", "1", "campo", "v", "sobra"]]),
            "passos curto": dict(extra_p=[["1"]]),
            "passos excedente": dict(extra_p=[["1", "p2", "ref", "1", "0", "n/d", "1", "1.0", "sobra"]]),
        }
        for nome, kw in casos_ruins.items():
            pref, hs = tsv(rs, ps_, **kw)
            validade(hs, "VALIDA", 0, "VALIDO")
            o = cli2(pref)
            assert o.startswith("DECISAO: SEM PROVA (tabela ilegivel") and "Traceback" not in o, (nome, o)
            validade(hs, "INVALIDA", 3, "REPROVA")
            o = cli2(pref)
            assert o.startswith("DECISAO: REPROVA (veredito do teste na janela: REPROVA, rc=3; analise das tabelas: SEM PROVA (tabela ilegivel"), (nome, o)
            validade(hs, "INVALIDA", 3, "SEM PROVA")
            assert cli2(pref).startswith("DECISAO: SEM PROVA"), nome
        # ids_gerados sem a coluna valor (linha curta no meio do resumo completo)
        pref, hs = tsv([x for x in rs if not (x["pedido"] == "3" and x["campo"] == "ids_gerados")], ps_, extra_r=[["3", "p2", "ref", "0", "ids_gerados"]])
        validade(hs, "VALIDA", 0, "VALIDO")
        assert cli2(pref).startswith("DECISAO: SEM PROVA (tabela ilegivel"), cli2(pref)
        # tabela ilegivel com hash que nao bate: SEM PROVA de hash (nunca REPROVA)
        pref, hs = tsv(rs, ps_, extra_r=[["1"]]); validade(["0", "0"], "INVALIDA", 3, "REPROVA")
        assert cli2(pref).startswith("DECISAO: SEM PROVA (as tabelas lidas nao sao as da execucao validada"), cli2(pref)
        # sem validade: SEM PROVA
        os.remove(os.path.join(td, "validade-a.txt"))
        assert cli2(pref).startswith("DECISAO: SEM PROVA"), cli2(pref)
    # entradas diretas de decide(): valores ausentes (None) ou colunas a mais = SEM PROVA, sem excecao
    r_, p_ = sint(); [x.update(valor=None) for x in r_ if x["pedido"] == "3" and x["campo"] == "ids_gerados"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(passo=None) for x in p_ if x["pedido"] == "1" and x["passo"] == "0"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); r_[0][None] = ["sobra"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); del r_[0]["valor"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); p_[0][None] = ["sobra"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); r_[0]["extra"] = "x"; assert decide(r_, p_)[0].startswith("SEM PROVA")   # coluna a mais com valor texto: so a checagem das chaves pega
    r_, p_ = sint(); p_[0]["extra"] = "x"; assert decide(r_, p_)[0].startswith("SEM PROVA")
    # descartados nao entram na decisao (ref e fixo descartados lentos)
    assert cl(ms={1: 400.0, 2: 400.0, 7: 400.0, 8: 400.0, 13: 400.0, 14: 400.0}).startswith("SUCESSO")
    # dispersao entre as duas medidas da mesma via no mesmo prompt: 5,0% passa, 5,7% nao (para ref e para fixo, em qualquer prompt pequeno)
    r1, r2 = PEQ["p2"][0], PEQ["p2"][1]
    assert cl(ms={r1: 51.75, r2: 54.25}).startswith("SUCESSO"), cl(ms={r1: 51.75, r2: 54.25})
    assert cl(ms={r1: 51.0, r2: 54.0}).startswith("NAO DECIDE")
    assert cl(ms={PEQ["p4"][2]: 40.0, PEQ["p4"][3]: 45.0}).startswith("NAO DECIDE")
    assert cl(ms={PEQ["p1"][0]: 60.0}).startswith("NAO DECIDE")
    # ref nao reprodutivel entre si (recalculado das tabelas e pela bandeira)
    assert cl(ref_ids="false").startswith("NAO DECIDE")
    assert cl(divs={PEQ["p2"][1]: {9: 999}}).startswith("NAO DECIDE")
    assert cl(divs={pid("p3", "ref"): {2: 999}}).startswith("NAO DECIDE")
    # corretude: cruzado no limite passa, acima reprova, em qualquer prompt (inclusive p3); falha contra o dump reprova em ref tambem
    assert cl(cruz={PEQ["p2"][2]: (CRUZ_L2, CRUZ_ABS)}).startswith("SUCESSO")
    assert cl(cruz={PEQ["p4"][3]: (CRUZ_L2 * 1.01, 1e-6)}).startswith("REPROVA")
    assert cl(cruz={PEQ["p1"][2]: (1e-7, CRUZ_ABS * 1.01)}).startswith("REPROVA")
    assert cl(cruz={p3g: (CRUZ_L2 * 1.01, 1e-6)}).startswith("REPROVA")
    assert cl(falhas={PEQ["p2"][0]: 1}).startswith("REPROVA")
    assert cl(falhas={p3g: 1}).startswith("REPROVA")
    assert cl(falhas={1: 1}).startswith("REPROVA")   # o ref descartado (referencia) tambem
    # ids (C3), contra o ref do MESMO prompt: passo forcado nunca; passo livre so com gap <= 2 x CRUZ_ABS (limite exato passa, 1% acima reprova)
    gq = PEQ["p4"][3]
    assert cl(divs={gq: {3: 999}}).startswith("REPROVA")
    assert cl(divs={gq: {9: 999}}).startswith("REPROVA")
    gap_ref[9] = 2 * CRUZ_ABS
    assert cl(divs={gq: {9: 999}}).startswith("SUCESSO"), cl(divs={gq: {9: 999}})
    gap_ref[9] = 2 * CRUZ_ABS * 1.01
    assert cl(divs={gq: {9: 999}}).startswith("REPROVA")
    gap_ref[9] = 2 * CRUZ_ABS; gap_ref[3] = 0.0
    assert cl(divs={gq: {3: 999}}).startswith("REPROVA"), "passo forcado nunca e empate"
    # p3 so tem 4 passos: todos forcados, qualquer desvio reprova
    gap_ref[2] = 0.0
    assert cl(divs={p3g: {2: 999}}).startswith("REPROVA")
    # duas divergencias no mesmo pedido: so o primeiro conta
    gap_ref[10] = 5.0
    assert cl(divs={gq: {9: 999, 10: 998}}).startswith("SUCESSO"), cl(divs={gq: {9: 999, 10: 998}})
    gap_ref[9], gap_ref[10] = 5.0, 0.0
    assert cl(divs={gq: {9: 999, 10: 998}}).startswith("REPROVA")
    gap_ref.clear()
    # o desvio registrado tem de ser o das tabelas
    r_, p_ = sint(divs={gq: {9: 999}}); [x.update(valor="12") for x in r_ if x["pedido"] == str(gq) and x["campo"] == "div_passo"]
    assert decide(r_, p_)[0].startswith("REPROVA")
    r_, p_ = sint(); [x.update(valor="1e-9") for x in r_ if x["pedido"] == str(gq) and x["campo"] == "div_gap"]
    assert decide(r_, p_)[0].startswith("REPROVA")
    # formato do Rust: a linha exata passa; o formato antigo de 6 casas e SEM PROVA
    assert cl(lims=("2e-6", "2.8371810914e-5")).startswith("SUCESSO")
    assert cl(lims=("2e-6", "2.837181e-5")).startswith("SEM PROVA")
    assert cl(lims=("2.000000e-6", "2.8371810914e-5")).startswith("SUCESSO")
    assert cl(lims=(CRUZ_L2 * 2, CRUZ_ABS)).startswith("SEM PROVA")
    # roteiro trocado, passos incompletos, mediana inconsistente, ids inconsistentes: SEM PROVA
    r, p = sint(); p = [x for x in p if not (x["pedido"] == "3" and x["passo"] == "7")]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); r = [x for x in r if x["pedido"] != "21"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(via="fixo") for x in r if x["pedido"] == "1"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(ms="99.0") for x in p if x["pedido"] == "3" and x["passo"] != "0"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(id="1") for x in p if x["pedido"] == "3" and x["passo"] == "4"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(caso="p4") for x in r if x["pedido"] == "1"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); r.append(dict(r[0])); assert decide(r, p)[0].startswith("SEM PROVA")   # campo repetido
    # validade da janela: so a valida e coerente decide; REPROVA do teste vira REPROVA; o resto e SEM PROVA
    r, p = sint()
    okv = "A-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nmicro=FALHOU\nFIM-VALIDADE\n"
    assert decide_com_validade(r, p, okv, "a", "b")[0].startswith("SUCESSO")     # a falha do microbench e so relato
    assert decide_com_validade(r, p, okv, "x", "b")[0].startswith("SEM PROVA")
    assert decide_com_validade(r, p, okv, "a", "x")[0].startswith("SEM PROVA")
    rep = "A-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=REPROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n"
    assert decide_com_validade(r, p, rep, "a", "b")[0].startswith("REPROVA")
    ruins = ["A-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=SEM PROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "A-VALIDADE v1\nestado=INVALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "A-VALIDADE v1\nestado=VALIDA\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "A-VALIDADE v1\nestado=VALIDA\nrc=0\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "A-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "A-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=SEM PROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "A-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\nFIM-VALIDADE\n",
             "A-VALIDADE v1\nestado=VALIDA\nrc=0\n", "", None, "G12-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n"]
    for t in ruins:
        assert decide_com_validade(r, p, t, "a", "b")[0].startswith("SEM PROVA"), t
    print("autoteste ok")


def executa(pref):
    """CLI: le as duas tabelas (e a validade ao lado), calcula os hashes e imprime a decisao. Tabela ausente ou ilegivel = SEM PROVA, sem traceback."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-a.txt")) as f:
            val = f.read()
    except OSError:
        val = None
    try:
        hs = []
        for suf in (".resumo.tsv", ".passos.tsv"):
            with open(pref + suf, "rb") as f:
                hs.append(hashlib.sha256(f.read()).hexdigest())
    except OSError as e:
        print("DECISAO: SEM PROVA (tabela ausente ou ilegivel:", e, ")")
        return 0
    erro, resumo, passos = None, [], []
    try:
        resumo = le_tsv(pref + ".resumo.tsv", COLS_RESUMO)
        passos = le_tsv(pref + ".passos.tsv", COLS_PASSOS)
    except (ValueError, OSError, UnicodeDecodeError, csv.Error) as e:
        erro = str(e) or "tabela ilegivel"
    # tabela ilegivel com os hashes certos ainda passa pela classificacao da validade: a REPROVA registrada pela janela nao se perde
    relatorio(resumo, passos, val, hs[0], hs[1], erro)
    return 0


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        autoteste()
    elif len(sys.argv) == 2:
        sys.exit(executa(sys.argv[1]))
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
