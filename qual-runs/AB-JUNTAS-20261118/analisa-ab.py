#!/usr/bin/env python3
"""A + B JUNTAS (rascunho fixo e copia paralela dos experts do cache ligados ao mesmo tempo): aplica a regra CONGELADA (CRITERIO.md, secao 3) as tabelas do teste ab_integra
(quatro bracos na mesma execucao: ref, fixo, paralelo e juntas; 4 prompts; prefill e decode; mais as contagens de operacoes de GPU por token de decode do p2, uma por braco). Uso:
  analisa-ab.py <prefixo>      (le <prefixo>.resumo.tsv e <prefixo>.passos.tsv e, na MESMA pasta, validade-ab.txt escrito pelo roteiro no fim da janela;
                                so decide se a validade da mesma execucao for coerente e os hashes das duas tabelas baterem)
  analisa-ab.py autoteste
Nenhuma constante da regra vem do dado: os limites do teste (lim_cruzado_*) sao conferidos contra as constantes abaixo. Falha FECHADA: tabela ausente, ilegivel, com celula nao
numerica, NaN ou fora do roteiro e SEM PROVA, nunca SUCESSO. Qualquer excecao inesperada vira SEM PROVA."""
import sys, csv, os, re, hashlib, statistics

BRACOS = ("ref", "fixo", "paralelo", "juntas")
FIXO_BRACOS = ("fixo", "juntas")                                  # rascunho em fixo (unidade A)
PAR_BRACOS = ("paralelo", "juntas")                               # copia em paralelo (unidade B)
CASOS = [("p2", 16), ("p4", 16), ("p1", 16), ("p3", 4)]          # (prompt, passos de decode), na ordem do roteiro
TOKENS = {"p2": 53, "p4": 37, "p1": 5, "p3": 2217}               # tokens de prompt (dumps do G-1); o teste grava prefill_tokens e o analisador confere
PEQUENOS = ("p2", "p4", "p1")                                    # entram na decisao de decode
PEFILL_PEQ = ("p2", "p4")                                        # entram na decisao de prefill dos pequenos (o p1 tem 4 tokens depois do primeiro: so ruido)
CAMADAS = 40
FIOS = 3
SEQ_PEQUENO = [("ref", 1), ("juntas", 1), ("fixo", 1), ("paralelo", 1),
               ("ref", 0), ("juntas", 0), ("fixo", 0), ("paralelo", 0), ("paralelo", 0), ("fixo", 0), ("juntas", 0), ("ref", 0)]   # (braco, descartado)
SEQ_P3 = [("ref", 1), ("juntas", 0), ("paralelo", 0), ("ref", 0)]
ROTEIRO = []
for _c, _d in CASOS:
    for _v, _x in (SEQ_P3 if _c == "p3" else SEQ_PEQUENO):
        ROTEIRO.append((_c, _v, _x))                              # (caso, braco, descartado) do pedido 1 a 40
OPS = ("kernel", "aloca", "sobe", "baixa", "sync")
OPS_TOKENS = 16
# --- limites da decisao (CRITERIO.md 3; cada numero e derivado dos resultados A e B ja medidos, com o piso de 5% das unidades A e B) ---
DEC_REF_MIN = 1.217       # decode: ref / juntas (soma dos 3 pequenos) >= 0,95 x 1,281 (A sozinha, RELATORIO A: ganho agregado 1,281x), arredondado para cima ao milesimo
PISO_PROMPT = 1.04        # decode por prompt pequeno: ref / juntas >= 1,04 (o X_PISO da A; a A sozinha deu 1,277, 1,288 e 1,279)
P_PEQ_REF_MIN = 1.164     # prefill p2+p4: ref / juntas (so prefill_resto) >= 0,95 x 1,225 (B sozinha, a maior das duas: A 1,116, B 1,225), arredondado para cima
P_P3_REF_MIN = 1.250      # prefill p3: ref / juntas >= 0,95 x 1,315 (B sozinha; A 1,084), arredondado para cima ao milesimo
SOZINHA_MIN = 0.95        # na MESMA janela: tempo do braco sozinho / tempo de juntas >= 0,95 (decode vs fixo e vs paralelo; prefill p2+p4 vs fixo e vs paralelo; prefill p3 vs paralelo)
DISP = 0.05               # as duas medidas de um braco em um mesmo prompt pequeno diferem entre si ate 5% da media (5,0% passa); senao NAO DECIDE
ALOCA_MAX_FRAC = 0.02     # prova de efeito do rascunho fixo (A): aloca(fixo ou juntas) <= 2% de aloca(ref)
TOTAL_MAX_FRAC = 0.85     # idem: operacoes de GPU totais (fixo ou juntas) <= 85% das de ref (a A sozinha deu 1447 de 1979 = 73%)
CRUZ_L2 = 2.0e-6          # limite cruzado braco x ref, L2 relativo (o do G12, da A e da B)
CRUZ_ABS = 2.8371810914e-05   # limite cruzado braco x ref, abs
FORCADOS = 5
TETO_NOMINAL = 12 * 1024 ** 3
CAMPOS_INTEIROS = ("dispositivo_copias", "dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos", "cache_bytes_transferidos",
                   "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref", "copia_bytes_paralelo", "copia_divididos",
                   "rascunho_chamadas_ref", "rascunho_chamadas_fixo", "experts_chamadas_ref", "experts_chamadas_grade", "chamadas_esperadas")
CAMPOS_PEDIDO = ("decode_mediana_ms", "decode_passos", "prefill_tokens", "prefill_s", "prefill_resto_s", "ids_gerados", "cruzado_l2_max", "cruzado_abs_max", "falhas", "div_passo", "div_gap", "igual_ref_bit_a_bit") + CAMPOS_INTEIROS
# o que as unidades prometem IGUAL entre todos os bracos, nos pedidos MEDIDOS de cada prompt (mesmos bytes copiados, mesmas copias, mesmos acertos e faltas)
CAMPOS_IGUAIS = ("dispositivo_bytes_copiados", "dispositivo_copias", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos")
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


def inteiro(x):
    """Inteiro decimal nao negativo escrito so com digitos ('5.0', '1e3', '-1', '0.5', 'NaN', 'inf' e texto nao sao inteiros); senao None."""
    return int(x) if isinstance(x, str) and re.fullmatch(r"[0-9]+", x) else None


def finito0(x):
    v = num(x)
    return v if v is not None and v >= 0 else None


def organiza(resumo, passos):
    pedidos, geral = {}, {}
    for r in resumo:
        linha_ok(r, COLS_RESUMO)
        p = int(r["pedido"])
        if p == 0:
            if r["campo"] in geral:
                raise ValueError(f"campo geral {r['campo']} repetido")
            geral[r["campo"]] = r["valor"]
        else:
            d = pedidos.setdefault(p, {"_caso": r["caso"], "_via": r["via"], "_desc": int(r["descartado"])})
            if (d["_caso"], d["_via"], d["_desc"]) != (r["caso"], r["via"], int(r["descartado"])):
                raise ValueError(f"pedido {p} com caso, braco ou descartado inconsistente")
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
    return None if len(ms) != n or None in ms or any(m < 0 for m in ms) else statistics.median(ms)


def ops_de(geral, braco):
    """As cinco contagens de operacoes de GPU do braco (p2, 16 passos de decode) como inteiros, ou None se alguma falta ou e invalida."""
    out = {}
    for op in OPS:
        v = inteiro(geral.get(f"ops_{braco}_{op}"))
        if v is None:
            return None
        out[op] = v
    return out


def valida_estrutura(pedidos, geral, ps):
    """None se o roteiro e as tabelas estao completos e coerentes; senao o motivo (vira SEM PROVA)."""
    if sorted(pedidos) != list(range(1, len(ROTEIRO) + 1)):
        return "pedidos diferentes do roteiro congelado"
    if set(ps) != set(range(1, len(ROTEIRO) + 1)):
        return "tabela de passos com pedidos diferentes do roteiro congelado (extra, 0 ou ausente)"
    decode = dict(CASOS)
    for i, (caso, via, desc) in enumerate(ROTEIRO, start=1):
        d = pedidos[i]
        if (d["_caso"], d["_via"], d["_desc"]) != (caso, via, desc):
            return f"pedido {i} fora do roteiro (esperado {caso} {via}, descartado={desc})"
        for k in CAMPOS_PEDIDO:
            if k not in d:
                return f"pedido {i} sem o campo {k}"
        n = decode[caso]
        if inteiro(d["decode_passos"]) != n or inteiro(d["prefill_tokens"]) != TOKENS[caso]:
            return f"pedido {i}: decode_passos ou prefill_tokens diferentes do congelado"
        pl = ps.get(i, [])
        if sorted(p for (p, _, _, _, _, _, _) in pl) != list(range(n + 1)):
            return f"pedido {i}: passos incompletos"
        if any((c, v, x) != (caso, via, desc) for (_, _, _, _, c, v, x) in pl):
            return f"pedido {i}: tabela de passos com caso, braco ou descartado diferente"
        md = mediana_passos(pl, n)
        rm = num(d["decode_mediana_ms"])
        if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:
            return f"pedido {i}: mediana do resumo diferente da recalculada dos passos"
        for k in ("prefill_s", "prefill_resto_s"):
            v = num(d[k])
            if v is None or v <= 0:
                return f"pedido {i}: {k} ausente ou nao positivo"
        for k in ("cruzado_l2_max", "cruzado_abs_max"):
            if finito0(d[k]) is None:
                return f"pedido {i}: {k} ausente, nao numerico, NaN, infinito ou negativo ({d[k]!r})"
        if inteiro(d["falhas"]) is None:
            return f"pedido {i}: falhas ausente, nao inteiro, NaN ou negativo ({d['falhas']!r})"
        if d["div_passo"] != "-" and inteiro(d["div_passo"]) is None:
            return f"pedido {i}: div_passo nem '-' nem inteiro nao negativo ({d['div_passo']!r})"
        if d["div_gap"] != "-" and finito0(d["div_gap"]) is None:
            return f"pedido {i}: div_gap nem '-' nem numero finito >= 0 ({d['div_gap']!r})"
        if d["igual_ref_bit_a_bit"] not in ("true", "false", "-"):
            return f"pedido {i}: igual_ref_bit_a_bit fora de true, false e '-' ({d['igual_ref_bit_a_bit']!r})"
        p0 = [m for (p, m, _, _, _, _, _) in pl if p == 0]
        if len(p0) != 1 or (p0[0] != "n/d" and finito0(p0[0]) is None):
            return f"pedido {i}: ms do passo 0 nem 'n/d' nem numero finito >= 0"
        for k in CAMPOS_INTEIROS:
            if inteiro(d[k]) is None:
                return f"pedido {i}: {k} ausente, nao inteiro, NaN ou negativo ({d[k]!r})"
        if any(m is None or m < 0 for (p, _, _, m, _, _, _) in pl):
            return f"pedido {i}: margem ausente, nao numerica, NaN ou negativa na tabela de passos"
        ids = d["ids_gerados"].split(",")
        if len(ids) != n + 1 or any(not x.isdigit() for x in ids) or [str(i2) for (p, _, i2, _, _, _, _) in sorted(pl)] != ids:
            return f"pedido {i}: ids do resumo diferentes dos da tabela de passos"
    for k, ref in (("lim_cruzado_l2", CRUZ_L2), ("lim_cruzado_abs", CRUZ_ABS)):
        v = num(geral.get(k))
        if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:
            return f"{k} do teste diferente do congelado"
    teto, pico = inteiro(geral.get("vram_teto_nominal")), inteiro(geral.get("vram_pico_processo"))
    if teto != TETO_NOMINAL or pico is None:
        return "teto nominal ou pico de VRAM ausente"
    for k, v in CHAVES_FIXAS:
        if geral.get(k) != v:
            return f"{k} do teste diferente de {v}"
    if geral.get("ref_ids_iguais") not in ("true", "false"):
        return "ref_ids_iguais ausente ou fora de true e false"
    if inteiro(geral.get("fios")) != FIOS:
        return "fios do teste diferentes do congelado"
    if inteiro(geral.get("pedidos")) != len(ROTEIRO):
        return "numero de pedidos do teste diferente do congelado"
    if inteiro(geral.get("ops_tokens")) != OPS_TOKENS:
        return "ops_tokens diferente do congelado"
    for b in BRACOS:
        if ops_de(geral, b) is None:
            return f"contagem de operacoes de {b} ausente, ilegivel ou invalida"
        if ops_de(geral, b)["kernel"] <= 0:
            return f"contagem de operacoes de {b} sem kernels"
    return None


def pedidos_do_caso(caso):
    return [i for i, (c, _, _) in enumerate(ROTEIRO, start=1) if c == caso]


def medidos(pedidos, caso, via):
    return [i for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == via and pedidos[i]["_desc"] == 0]


def corretude(pedidos, ps):
    """(ok, motivos). Falhas contra o dump (C1) em todo pedido de todo braco e prompt; cruzado (C2) e ids (C3) nos pedidos dos bracos fixo, paralelo e juntas, contra o primeiro pedido
    (ref/ref) do MESMO prompt. C3: os ids sao validados ATE o primeiro id divergente da referencia INCLUSIVE; o primeiro desvio so e aceito em passo livre (>= 5) com gap <= 2 x CRUZ_ABS.
    O sufixo depois do primeiro desvio NAO e comparado (prefixos autorregressivos diferentes)."""
    motivos = []
    for caso, _ in CASOS:
        ids_pedidos = pedidos_do_caso(caso)
        ref_ids = [i2 for (p, _, i2, _, _, _, _) in sorted(ps[ids_pedidos[0]])]
        for i in ids_pedidos:
            d = pedidos[i]
            if num(d["falhas"]) != 0:
                motivos.append(f"pedido {i} ({caso} {d['_via']}): falhas={d['falhas']} no teste (limite D contra o dump)")
            if d["_via"] == "ref":
                continue
            l2, ab = num(d["cruzado_l2_max"]), num(d["cruzado_abs_max"])
            if l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS:
                motivos.append(f"pedido {i} ({caso} {d['_via']}): diferenca de logits contra o ref fora do limite (L2 {d['cruzado_l2_max']}, abs {d['cruzado_abs_max']})")
            ids = [i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])]
            div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)
            if str(div if div is not None else "-") != d["div_passo"]:
                motivos.append(f"pedido {i} ({caso} {d['_via']}): primeiro desvio de id {div} diferente do registrado pelo teste ({d['div_passo']})")
            elif div is not None:
                gap = num(d["div_gap"])
                if not (div >= FORCADOS and gap is not None and gap <= 2 * CRUZ_ABS):
                    motivos.append(f"pedido {i} ({caso} {d['_via']}): primeiro id diferente do ref no passo {div} (gap {d['div_gap']}): nao e empate de logits")
            elif d["div_gap"] != "-":
                motivos.append(f"pedido {i} ({caso} {d['_via']}): sem desvio mas com div_gap registrado")
    return (not motivos), motivos


def ops_iguais(geral):
    """None, ou o motivo (REPROVA): as unidades prometem os MESMOS kernels (todos os bracos) e que a copia paralela nao muda nenhuma operacao de GPU (paralelo = ref e juntas = fixo, nas cinco contagens)."""
    o = {b: ops_de(geral, b) for b in BRACOS}
    ks = {b: o[b]["kernel"] for b in BRACOS}
    if len(set(ks.values())) != 1:
        return f"o numero de kernels por token mudou entre os bracos ({ks})"
    for a, b in (("paralelo", "ref"), ("juntas", "fixo")):
        if o[a] != o[b]:
            return f"as operacoes de GPU de {a} ({o[a]}) diferem das de {b} ({o[b]}): a copia paralela nao devia mudar nenhuma"
    return None


def contagens_iguais(pedidos):
    """(motivo_reprova, motivo_nao_decide). Nos pedidos MEDIDOS de cada prompt (o cache chega ao estado estacionario no 2o pedido do prompt, G14): primeiro os `ref` medidos tem de concordar
    entre si; se nao concordam, o cache nao esta estacionario e o campo NAO DECIDE (nao e culpa das unidades); so se os `ref` concordam e algum outro braco difere o motivo e REPROVA."""
    nd = None
    for caso, _ in CASOS:
        refs = {k: {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "ref")} for k in CAMPOS_IGUAIS}
        instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]
        if instavel:   # PRIMEIRO todos os contadores ref do prompt: se algum diverge, NAO DECIDE para este prompt e nenhuma diferenca de cache dos outros bracos e atribuida as unidades; os demais prompts seguem
            k = instavel[0]
            nd = nd or f"{caso}: {k} difere entre os pedidos ref medidos ({sorted(v for v in refs[k] if v is not None)}): o cache nao esta estacionario"
            continue
        for k in CAMPOS_IGUAIS:
            ref = refs[k]
            for b in BRACOS[1:]:
                outro = {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, b)}
                if outro and outro != ref:
                    return f"{caso}: {k} de {b} ({sorted(v for v in outro if v is not None)}) difere do ref ({sorted(v for v in ref if v is not None)})", None
    return None, nd


def caminho_ok(pedidos, geral):
    """None se, em TODO pedido, os caminhos pedidos rodaram (rascunho fixo so em fixo e juntas, copia paralela so em paralelo e juntas, todos os pedacos divididos entre os fios, bytes do
    dispositivo = bytes do cache, agrupamento em grade) e se o rascunho fixo mostrou efeito nas operacoes de GPU; senao o motivo (SEM PROVA)."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        d = pedidos[i]
        esp = (TOKENS[caso] + dict(CASOS)[caso]) * CAMADAS
        if inteiro(d["chamadas_esperadas"]) != esp:
            return f"pedido {i}: chamadas_esperadas {d['chamadas_esperadas']} diferente de {esp}"
        copias, bytes_ = inteiro(d["dispositivo_copias"]), inteiro(d["dispositivo_bytes_copiados"])
        if copias == 0 or bytes_ != inteiro(d["cache_bytes_transferidos"]):
            return f"pedido {i} ({caso} {via}): copias {d['dispositivo_copias']} ou bytes do dispositivo {d['dispositivo_bytes_copiados']} incoerentes com os do cache ({d['cache_bytes_transferidos']})"
        par = via in PAR_BRACOS
        pv, po = ("paralelo", "ref") if par else ("ref", "paralelo")
        ped = {v: inteiro(d[f"copia_pedacos_{v}"]) for v in ("ref", "paralelo")}
        byt = {v: inteiro(d[f"copia_bytes_{v}"]) for v in ("ref", "paralelo")}
        if (ped[pv], byt[pv], ped[po], byt[po]) != (copias, bytes_, 0, 0):
            return f"pedido {i} ({caso} {via}): a copia nao rodou como esperado (pedacos ref {ped['ref']} e paralelo {ped['paralelo']}, bytes ref {byt['ref']} e paralelo {byt['paralelo']}; esperado {copias} pedacos e {bytes_} bytes em {pv}, 0 em {po})"
        div = inteiro(d["copia_divididos"])
        if div != (copias if par else 0):
            return f"pedido {i} ({caso} {via}): pedacos divididos entre os fios {d['copia_divididos']} (esperado {copias if par else 0})"
        rf, rx = inteiro(d["rascunho_chamadas_ref"]), inteiro(d["rascunho_chamadas_fixo"])
        if (rf, rx) != ((0, esp) if via in FIXO_BRACOS else (esp, 0)):
            return f"pedido {i} ({caso} {via}): o rascunho nao rodou como esperado (ref {rf}, fixo {rx}; esperado {(0, esp) if via in FIXO_BRACOS else (esp, 0)})"
        if inteiro(d["experts_chamadas_grade"]) != esp or inteiro(d["experts_chamadas_ref"]) != 0:
            return f"pedido {i} ({caso} {via}): o agrupamento dos experts nao rodou como esperado (grade {d['experts_chamadas_grade']}, ref {d['experts_chamadas_ref']}, esperado {esp} e 0)"
    o = {b: ops_de(geral, b) for b in BRACOS}
    tr = sum(o["ref"].values())
    for b in FIXO_BRACOS:
        if o[b]["aloca"] > ALOCA_MAX_FRAC * o["ref"]["aloca"]:
            return f"o rascunho fixo nao mostrou efeito na alocacao em {b} (aloca ref {o['ref']['aloca']}, {b} {o[b]['aloca']}, limite {ALOCA_MAX_FRAC:.0%} do ref)"
        if sum(o[b].values()) > TOTAL_MAX_FRAC * tr:
            return f"o rascunho fixo nao mostrou efeito no total de operacoes de GPU em {b} (ref {tr}, {b} {sum(o[b].values())}, limite {TOTAL_MAX_FRAC:.0%} do ref)"
    return None


def decide_interno(resumo, passos):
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
    erro = ops_iguais(geral)
    if erro:
        return f"REPROVA (operacoes de GPU: {erro})", linhas
    erro, nao_decide = contagens_iguais(pedidos)
    if erro:   # REPROVA vem antes de qualquer SEM PROVA de caminho (CRITERIO §3)
        return f"REPROVA (contagens que deviam ser iguais: {erro})", linhas
    erro = caminho_ok(pedidos, geral)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    if nao_decide:   # os ref medidos discordam entre si: cache nao estacionario, nao se atribui as unidades
        return f"NAO DECIDE ({nao_decide})", linhas
    for caso, _ in CASOS:   # referencia reprodutivel: os pedidos ref de cada prompt dao os mesmos ids entre si (recalculado das tabelas)
        refs = [tuple(i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])) for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == "ref"]
        if len(set(refs)) != 1:
            return f"NAO DECIDE (os pedidos ref de {caso} nao deram os mesmos ids entre si: a referencia nao e reprodutivel)", linhas
    if geral.get("ref_ids_iguais") != "true":
        return "NAO DECIDE (o teste registrou ref_ids_iguais diferente de true)", linhas
    # duas medidas por braco nos prompts pequenos: decode (p2, p4, p1) e prefill_resto (p2, p4); dispersao <= DISP
    med, pre = {}, {}
    for caso in PEQUENOS:
        for via in BRACOS:
            ids_m = medidos(pedidos, caso, via)
            if len(ids_m) != 2:
                return f"SEM PROVA (faltam as duas medidas de {via} em {caso})", linhas
            for rot, campo, dic, usa in (("decode", "decode_mediana_ms", med, True), ("prefill", "prefill_resto_s", pre, caso in PEFILL_PEQ)):
                if not usa:
                    continue
                ms = [num(pedidos[i][campo]) for i in ids_m]
                media = sum(ms) / 2
                if abs(ms[0] - ms[1]) / media > DISP:
                    return f"NAO DECIDE (as duas medidas de {rot} de {via} em {caso} diferem {abs(ms[0] - ms[1]) / media:.3f} da media; limite {DISP})", linhas + [f"  {caso} {via} {rot}: {ms[0]:.4f} e {ms[1]:.4f}"]
                dic[(caso, via)] = media
    p3n = {"ref": 1, "juntas": 1, "paralelo": 1}
    if any(len(medidos(pedidos, "p3", v)) != n for v, n in p3n.items()) or medidos(pedidos, "p3", "fixo"):
        return "SEM PROVA (faltam as medidas de prefill do p3 ou ha medida de fixo no p3)", linhas
    dec = {v: sum(med[(c, v)] for c in PEQUENOS) for v in BRACOS}
    prp = {v: sum(pre[(c, v)] for c in PEFILL_PEQ) for v in BRACOS}
    p3 = {v: num(pedidos[medidos(pedidos, "p3", v)[0]]["prefill_resto_s"]) for v in p3n}
    d_ref, d_fixo, d_par = dec["ref"] / dec["juntas"], dec["fixo"] / dec["juntas"], dec["paralelo"] / dec["juntas"]
    dprompt = {c: med[(c, "ref")] / med[(c, "juntas")] for c in PEQUENOS}
    pp_ref, pp_fixo, pp_par = prp["ref"] / prp["juntas"], prp["fixo"] / prp["juntas"], prp["paralelo"] / prp["juntas"]
    p3_ref, p3_par = p3["ref"] / p3["juntas"], p3["paralelo"] / p3["juntas"]
    o = {b: ops_de(geral, b) for b in BRACOS}
    linhas.append(f"  operacoes de GPU por token de decode (p2): " + "; ".join(f"{b} {sum(o[b].values()) / OPS_TOKENS:.1f} (kernel {o[b]['kernel'] / OPS_TOKENS:.1f}, aloca {o[b]['aloca'] / OPS_TOKENS:.1f}, sobe {o[b]['sobe'] / OPS_TOKENS:.1f}, baixa {o[b]['baixa'] / OPS_TOKENS:.1f}, sync {o[b]['sync'] / OPS_TOKENS:.1f})" for b in BRACOS))
    linhas.append("  decode (ms/passo, media dos 3 prompts): " + ", ".join(f"{b} {dec[b] / 3:.3f}" for b in BRACOS)
                  + f"; ref/juntas {d_ref:.3f} (minimo {DEC_REF_MIN}); por prompt " + ", ".join(f"{c} {dprompt[c]:.3f}" for c in PEQUENOS) + f" (piso {PISO_PROMPT}); fixo/juntas {d_fixo:.3f} e paralelo/juntas {d_par:.3f} (minimo {SOZINHA_MIN})")
    linhas.append(f"  prefill p2+p4 (so prefill_resto): ref/juntas {pp_ref:.3f} (minimo {P_PEQ_REF_MIN}); fixo/juntas {pp_fixo:.3f} e paralelo/juntas {pp_par:.3f} (minimo {SOZINHA_MIN}); relato dos sozinhos contra o ref: fixo {prp['ref'] / prp['fixo']:.3f}, paralelo {prp['ref'] / prp['paralelo']:.3f}")
    linhas.append(f"  prefill p3: ref/juntas {p3_ref:.3f} (minimo {P_P3_REF_MIN}); paralelo/juntas {p3_par:.3f} (minimo {SOZINHA_MIN}); relato do paralelo sozinho contra o ref: {p3['ref'] / p3['paralelo']:.3f}")
    linhas.append(f"  relato do decode dos sozinhos contra o ref: fixo {dec['ref'] / dec['fixo']:.3f}, paralelo {dec['ref'] / dec['paralelo']:.3f}")
    bits = [pedidos[i].get("igual_ref_bit_a_bit", "-") for i in sorted(pedidos) if pedidos[i]["_via"] != "ref"]
    linhas.append(f"  igualdade bit a bit com o ref (relato, nao exigida) nos pedidos dos outros bracos: {','.join(bits)}")
    regride = [r for r, v, m in (("decode ref/juntas", d_ref, DEC_REF_MIN), ("decode fixo/juntas", d_fixo, SOZINHA_MIN), ("decode paralelo/juntas", d_par, SOZINHA_MIN),
                                 ("prefill p2+p4 ref/juntas", pp_ref, P_PEQ_REF_MIN), ("prefill p2+p4 fixo/juntas", pp_fixo, SOZINHA_MIN), ("prefill p2+p4 paralelo/juntas", pp_par, SOZINHA_MIN),
                                 ("prefill p3 ref/juntas", p3_ref, P_P3_REF_MIN), ("prefill p3 paralelo/juntas", p3_par, SOZINHA_MIN)) if v < m]
    regride += [f"decode {c} ref/juntas" for c in PEQUENOS if dprompt[c] < PISO_PROMPT]
    if regride:
        return f"NAO CONFIRMA (REGRIDE: {', '.join(regride)}; corretude ok)", linhas
    return (f"SUCESSO (corretude ok; decode juntas {d_ref:.3f}x >= {DEC_REF_MIN}, sem regressao contra fixo ({d_fixo:.3f}) e paralelo ({d_par:.3f}); prefill p2+p4 {pp_ref:.3f}x >= {P_PEQ_REF_MIN} e p3 {p3_ref:.3f}x >= {P_P3_REF_MIN}; "
            f"pico de VRAM dentro de 12 GiB)"), linhas


def le_validade(texto):
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != "AB-VALIDADE v1" or ls[-1] != "FIM-VALIDADE":
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if "estado" in kv else None


def decide_com_validade_interno(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura=None):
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


def decide(resumo, passos):
    """Envoltorio de seguranca: QUALQUER excecao inesperada da analise vira SEM PROVA (erro interno do analisador), nunca traceback nem decisao."""
    try:
        return decide_interno(resumo, passos)
    except Exception as e:
        return f"SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})", []


def decide_com_validade(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura=None):
    try:
        return decide_com_validade_interno(resumo, passos, texto_validade, sha_resumo, sha_passos, erro_leitura)
    except Exception as e:
        return f"SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})", []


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
    assert rust_e(CRUZ_ABS) == "2.8371810914e-5" and rust_e(CRUZ_L2) == "2e-6" and rust_e(0.5) == "5e-1" and float(rust_e(CRUZ_ABS)) == CRUZ_ABS
    assert len(ROTEIRO) == 40 and ROTEIRO[0] == ("p2", "ref", 1) and ROTEIRO[-1] == ("p3", "ref", 0)
    assert len(set(ROTEIRO[:12])) == 8 and len(CAMPOS_PEDIDO) == len(set(CAMPOS_PEDIDO))
    # as constantes congeladas conferem com o texto do CRITERIO.md (secao 3), literal a literal; e sao as derivadas dos resultados A e B
    crit = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CRITERIO.md"), encoding="utf-8").read()
    for const, lit, txt in ((DEC_REF_MIN, 1.217, "1,217"), (PISO_PROMPT, 1.04, "1,04"), (P_PEQ_REF_MIN, 1.164, "1,164"), (P_P3_REF_MIN, 1.250, "1,250"), (SOZINHA_MIN, 0.95, "0,95"), (DISP, 0.05, "5,0%"),
                            (ALOCA_MAX_FRAC, 0.02, "2%"), (TOTAL_MAX_FRAC, 0.85, "85%"), (FIOS, 3, "3 fios"), (OPS_TOKENS, 16, "16 passos"), (len(ROTEIRO), 40, "40 pedidos")):
        assert const == lit and txt in crit, (const, lit, txt)
    assert CRUZ_L2 == 2.0e-6 and CRUZ_ABS == 2.8371810914e-05 and TETO_NOMINAL == 12884901888 and "12.884.901.888" in crit and "2,8371810914e-05" in crit
    assert DEC_REF_MIN >= 0.95 * 1.281 and DEC_REF_MIN - 0.95 * 1.281 < 0.001
    assert P_PEQ_REF_MIN >= 0.95 * 1.225 and P_PEQ_REF_MIN - 0.95 * 1.225 < 0.001
    assert P_P3_REF_MIN >= 0.95 * 1.315 and P_P3_REF_MIN - 0.95 * 1.315 < 0.001
    gap_ref = {}
    COPIAS = {"p2": 9750, "p4": 8000, "p1": 3000, "p3": 686727}
    FATIA3 = 3342336
    PRE_REF = {"p2": 1.89, "p4": 1.40, "p1": 0.15, "p3": 108.0}
    DEC_REF = 18.8
    DEC_F = {"ref": 1.0, "fixo": 1 / 1.28, "paralelo": 1.0, "juntas": 1 / 1.30}
    PRE_F = {"ref": 1.0, "fixo": 1 / 1.12, "paralelo": 1 / 1.25, "juntas": 1 / 1.35}
    PRE_F3 = {"ref": 1.0, "paralelo": 1 / 1.31, "juntas": 1 / 1.40}
    OPS_REF = {"kernel": 972, "aloca": 372, "sobe": 262, "baixa": 333, "sync": 40}
    OPS_FIXO = {"kernel": 972, "aloca": 0, "sobe": 182, "baixa": 253, "sync": 40}

    def sint(ms=None, pre=None, divs=None, cruz=None, falhas=None, ref_ids="true", pico=7 * 1024 ** 3, lims=None, sem=(), chaves=None, ger=None, fios=FIOS, cam=None, nan_em=None, copias=None, ops=None):
        """ms = {pedido: ms por passo}; pre = {pedido: prefill_resto_s}; divs = {pedido: {passo: id}}; cruz = {pedido: (l2, abs)}; falhas = {pedido: n}; cam = {(pedido, campo): valor};
        ger = {chave geral: valor}; ops = {(braco, op): n}; sem = campos gerais omitidos; nan_em = {(pedido, campo): texto}; copias = {pedido: n}."""
        res, pas = [], []
        dec = dict(CASOS)
        for i, (caso, via, d) in enumerate(ROTEIRO, start=1):
            n = dec[caso]
            ids = [100 + k for k in range(n + 1)]
            if divs and i in divs:
                for pp, vv in divs[i].items():
                    ids[pp] = vv
            msi = (ms or {}).get(i, DEC_REF * DEC_F[via])
            l2, ab = (cruz or {}).get(i, (0.0, 0.0) if via == "ref" else (1e-7, 1e-6))
            esp = (TOKENS[caso] + n) * CAMADAS
            cp = (copias or {}).get(i, COPIAS[caso])
            pr = (pre or {}).get(i, PRE_REF[caso] * (PRE_F3 if caso == "p3" else PRE_F)[via])
            par, fx = via in PAR_BRACOS, via in FIXO_BRACOS
            campos = {"decode_mediana_ms": f"{msi:.4f}", "decode_passos": str(n), "prefill_tokens": str(TOKENS[caso]), "prefill_s": f"{pr * 1.1:.6f}", "prefill_resto_s": f"{pr:.6f}",
                      "ids_gerados": ",".join(map(str, ids)), "cruzado_l2_max": rust_e(l2), "cruzado_abs_max": rust_e(ab), "falhas": str((falhas or {}).get(i, 0)),
                      "div_passo": "-", "div_gap": "-", "rascunho_chamadas_ref": "0" if fx else str(esp), "rascunho_chamadas_fixo": str(esp) if fx else "0",
                      "experts_chamadas_ref": "0", "experts_chamadas_grade": str(esp), "chamadas_esperadas": str(esp),
                      "igual_ref_bit_a_bit": "true", "dispositivo_copias": str(cp), "dispositivo_bytes_copiados": str(cp * FATIA3 // 3), "cache_bytes_transferidos": str(cp * FATIA3 // 3),
                      "cache_hits": "18830", "cache_misses": str(cp // 3), "cache_bypass": str(cp // 6), "cache_despejos": "0",
                      "copia_pedacos_ref": "0" if par else str(cp), "copia_pedacos_paralelo": str(cp) if par else "0",
                      "copia_bytes_ref": "0" if par else str(cp * FATIA3 // 3), "copia_bytes_paralelo": str(cp * FATIA3 // 3) if par else "0",
                      "copia_divididos": str(cp) if par else "0"}
            for (pp, kk), tt in (nan_em or {}).items():
                if pp == i:
                    campos[kk] = tt
            for (pp, kk), tt in (cam or {}).items():
                if pp == i:
                    campos[kk] = str(tt)
            if divs and i in divs:
                campos["div_passo"] = str(min(divs[i]))
                campos["div_gap"] = rust_e(gap_ref.get(min(divs[i]), 5.0))
            for k, v in campos.items():
                res.append({"pedido": str(i), "caso": caso, "via": via, "descartado": str(d), "campo": k, "valor": v})
            for p in range(n + 1):
                pas.append({"pedido": str(i), "caso": caso, "via": via, "descartado": str(d), "passo": str(p), "ms": "n/d" if p == 0 else f"{msi:.4f}", "id": str(ids[p]), "margem": rust_e(5.0)})
        l = lims or (CRUZ_L2, CRUZ_ABS)
        geral = [("lim_cruzado_l2", l[0] if isinstance(l[0], str) else rust_e(l[0])), ("lim_cruzado_abs", l[1] if isinstance(l[1], str) else rust_e(l[1])), ("vram_teto_nominal", str(TETO_NOMINAL)),
                 ("vram_pico_processo", str(pico)), ("ref_ids_iguais", ref_ids), ("fios", str(fios)), ("pedidos", str(len(ROTEIRO))), ("ops_tokens", str(OPS_TOKENS))]
        geral += list((chaves or dict(CHAVES_FIXAS)).items())
        for b in BRACOS:
            base = OPS_FIXO if b in FIXO_BRACOS else OPS_REF
            for op in OPS:
                geral.append((f"ops_{b}_{op}", str((ops or {}).get((b, op), base[op] * OPS_TOKENS))))
        for k, v in (ger or {}).items():
            geral = [(kk, vv) for kk, vv in geral if kk != k] + [(k, v)]
        for k, v in geral:
            res.append({"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": k, "valor": v})
        res = [x for x in res if not (x["pedido"] == "0" and x["campo"] in sem)]
        return res, pas

    def cl(**kw):
        return decide(*sint(**kw))[0]

    def pid(caso, via, k=0):   # numero do k-esimo pedido MEDIDO (descartado=0) do braco no prompt
        return [i for i, (c, v, d) in enumerate(ROTEIRO, start=1) if c == caso and v == via and d == 0][k]

    def dec_de(via, razao_ref):   # decode de TODOS os pedidos medidos de `via` (3 pequenos) = ref / razao_ref; para `juntas`, os sozinhos ficam sem ganho (= ref), para o limite do ref valer sozinho
        d = {i: DEC_REF / razao_ref for i, (c, v, d_, ) in enumerate(ROTEIRO, start=1) if v == via and d_ == 0 and c in PEQUENOS}
        if via == "juntas":
            d.update({i: DEC_REF for i, (c, v, d_) in enumerate(ROTEIRO, start=1) if v in ("fixo", "paralelo") and d_ == 0 and c in PEQUENOS})
        return d

    def pre_de(via, razao_ref, casos):   # prefill_resto dos pedidos medidos de `via` nos prompts dados = ref / razao_ref; para `juntas`, os sozinhos ficam sem ganho (= ref)
        d = {i: PRE_REF[c] / razao_ref for i, (c, v, d_) in enumerate(ROTEIRO, start=1) if v == via and d_ == 0 and c in casos}
        if via == "juntas":
            d.update({i: PRE_REF[c] for i, (c, v, d_) in enumerate(ROTEIRO, start=1) if v in ("fixo", "paralelo") and d_ == 0 and c in casos})
        return d
    PQ = ("p2", "p4")
    ok = cl()
    assert ok.startswith("SUCESSO"), ok
    # decode ref/juntas: fronteira DEC_REF_MIN (1,217 passa, 1,216 nao)
    assert cl(ms=dec_de("juntas", 1.2171)).startswith("SUCESSO"), cl(ms=dec_de("juntas", 1.2171))
    r = cl(ms=dec_de("juntas", 1.2159)); assert "REGRIDE" in r and "decode ref/juntas" in r, r
    # piso por prompt (1,04): um prompt abaixo reprova mesmo com o agregado acima
    um = {pid("p1", "juntas", k): DEC_REF / 1.03 for k in (0, 1)}
    r = cl(ms=um); assert "REGRIDE" in r and "decode p1 ref/juntas" in r, r
    # juntas contra cada sozinha, mesma janela: fixo sozinha mais rapida que juntas em mais de 5% regride; no limite passa
    base_j = DEC_REF / 1.30
    assert cl(ms={i: base_j * 0.951 for i in dec_de("fixo", 1)}).startswith("SUCESSO"), cl(ms={i: base_j * 0.951 for i in dec_de("fixo", 1)})   # fixo/juntas = 0,951: fixo sozinha ate 5% mais rapida passa
    r = cl(ms={i: base_j * 0.949 for i in dec_de("fixo", 1)}); assert "REGRIDE" in r and "decode fixo/juntas" in r, r
    r = cl(ms={i: base_j * 0.949 for i in dec_de("paralelo", 1)}); assert "REGRIDE" in r and "decode paralelo/juntas" in r, r
    # prefill p2+p4: fronteira 1,164 e contra os sozinhos
    assert cl(pre=pre_de("juntas", 1.1645, PQ)).startswith("SUCESSO"), cl(pre=pre_de("juntas", 1.1645, PQ))
    r = cl(pre=pre_de("juntas", 1.1635, PQ)); assert "REGRIDE" in r and "prefill p2+p4 ref/juntas" in r, r
    pj = {c: PRE_REF[c] / 1.35 for c in PQ}
    r = cl(pre={i: pj[c] * 0.949 for i, (c, v, d) in enumerate(ROTEIRO, start=1) if v == "fixo" and d == 0 and c in PQ}); assert "REGRIDE" in r and "prefill p2+p4 fixo/juntas" in r, r
    r = cl(pre={i: pj[c] * 0.949 for i, (c, v, d) in enumerate(ROTEIRO, start=1) if v == "paralelo" and d == 0 and c in PQ}); assert "REGRIDE" in r and "prefill p2+p4 paralelo/juntas" in r, r
    # o p1 nao entra no prefill (so ruido)
    assert cl(pre={pid("p1", "juntas", 0): 5.0, pid("p1", "juntas", 1): 5.0}).startswith("SUCESSO")
    # prefill p3: fronteira 1,250 (ref/juntas) e paralelo/juntas
    assert cl(pre=pre_de("juntas", 1.2505, ("p3",))).startswith("SUCESSO"), cl(pre=pre_de("juntas", 1.2505, ("p3",)))
    r = cl(pre=pre_de("juntas", 1.2495, ("p3",))); assert "REGRIDE" in r and "prefill p3 ref/juntas" in r, r
    r = cl(pre={pid("p3", "paralelo"): PRE_REF["p3"] / 1.40 * 0.949}); assert "REGRIDE" in r and "prefill p3 paralelo/juntas" in r, r
    # descartados nao entram na decisao (todos lentos)
    lentos = {i: 400.0 for i, (c, v, d) in enumerate(ROTEIRO, start=1) if d == 1}
    assert cl(ms=lentos, pre={i: 900.0 for i in lentos}).startswith("SUCESSO")
    # dispersao entre as duas medidas do mesmo braco no mesmo prompt pequeno: 5,0% passa, 5,7% nao (decode em p2, p4, p1; prefill em p2 e p4; os quatro bracos)
    for via in BRACOS:
        a, b = pid("p2", via, 0), pid("p2", via, 1)
        m0 = DEC_REF * DEC_F[via]
        assert cl(ms={a: m0 * 0.9755, b: m0 * 1.0245}).startswith("SUCESSO"), (via, cl(ms={a: m0 * 0.9755, b: m0 * 1.0245}))
        assert cl(ms={a: m0 * 0.97, b: m0 * 1.03}).startswith("NAO DECIDE"), via
        a4, b4 = pid("p4", via, 0), pid("p4", via, 1)
        p0 = PRE_REF["p4"] * PRE_F[via]
        assert cl(pre={a4: p0 * 0.9, b4: p0 * 1.1}).startswith("NAO DECIDE"), via
    assert cl(ms={pid("p1", "ref", 0): DEC_REF * 1.2}).startswith("NAO DECIDE")
    assert cl(pre={pid("p1", "juntas", 0): 0.01, pid("p1", "juntas", 1): 9.0}).startswith("SUCESSO")
    # ref nao reprodutivel entre si
    assert cl(ref_ids="false").startswith("NAO DECIDE")
    assert cl(divs={pid("p2", "ref", 1): {9: 999}}).startswith("NAO DECIDE")
    assert cl(divs={pid("p3", "ref", 0): {2: 999}}).startswith("NAO DECIDE")
    # corretude: cruzado no limite passa, acima reprova, em cada um dos tres bracos e em qualquer prompt (inclusive p3)
    for via, caso in (("fixo", "p2"), ("paralelo", "p4"), ("juntas", "p1"), ("juntas", "p3"), ("paralelo", "p3")):
        i = pid(caso, via, 0)
        assert cl(cruz={i: (CRUZ_L2, CRUZ_ABS)}).startswith("SUCESSO"), (via, caso)
        assert cl(cruz={i: (CRUZ_L2 * 1.01, 1e-6)}).startswith("REPROVA"), (via, caso)
        assert cl(cruz={i: (1e-7, CRUZ_ABS * 1.01)}).startswith("REPROVA"), (via, caso)
        assert cl(falhas={i: 1}).startswith("REPROVA"), (via, caso)
    assert cl(falhas={1: 1}).startswith("REPROVA")   # o ref descartado (referencia) tambem
    assert cl(falhas={pid("p2", "ref", 0): 1}).startswith("REPROVA")
    # ids (C3), contra o ref do MESMO prompt: passo forcado nunca; passo livre so com gap <= 2 x CRUZ_ABS (limite exato passa, 1% acima reprova)
    gq = pid("p4", "juntas", 1)
    assert cl(divs={gq: {3: 999}}).startswith("REPROVA")
    assert cl(divs={gq: {9: 999}}).startswith("REPROVA")
    gap_ref[9] = 2 * CRUZ_ABS
    assert cl(divs={gq: {9: 999}}).startswith("SUCESSO"), cl(divs={gq: {9: 999}})
    gap_ref[9] = 2 * CRUZ_ABS * 1.01
    assert cl(divs={gq: {9: 999}}).startswith("REPROVA")
    gap_ref[9] = 2 * CRUZ_ABS; gap_ref[3] = 0.0
    assert cl(divs={gq: {3: 999}}).startswith("REPROVA"), "passo forcado nunca e empate"
    gap_ref[2] = 0.0
    assert cl(divs={pid("p3", "juntas"): {2: 999}}).startswith("REPROVA")
    gap_ref[10] = 5.0
    assert cl(divs={gq: {9: 999, 10: 998}}).startswith("SUCESSO"), cl(divs={gq: {9: 999, 10: 998}})
    gap_ref[9], gap_ref[10] = 5.0, 0.0
    assert cl(divs={gq: {9: 999, 10: 998}}).startswith("REPROVA")
    gap_ref.clear()
    r_, p_ = sint(divs={gq: {9: 999}}); [x.update(valor="12") for x in r_ if x["pedido"] == str(gq) and x["campo"] == "div_passo"]
    assert decide(r_, p_)[0].startswith("REPROVA")
    r_, p_ = sint(); [x.update(valor="1e-9") for x in r_ if x["pedido"] == str(gq) and x["campo"] == "div_gap"]
    assert decide(r_, p_)[0].startswith("REPROVA")
    # VRAM: acima do teto reprova antes das contagens e do caminho; no limite exato passa
    assert cl(pico=TETO_NOMINAL + 1).startswith("REPROVA")
    assert cl(pico=TETO_NOMINAL).startswith("SUCESSO")
    assert cl(pico=13 * 1024 ** 3, cam={(pid("p2", "juntas"), "copia_divididos"): 0}).startswith("REPROVA")
    # REPROVA: kernels diferentes, ou a copia paralela mudando operacoes de GPU
    assert cl(ops={("juntas", "kernel"): 973 * 16}).startswith("REPROVA (operacoes")
    r = cl(ops={("fixo", "kernel"): 971 * 16, ("juntas", "kernel"): 971 * 16}); assert r.startswith("REPROVA (operacoes") and "kernels" in r, r   # pares iguais, mas kernels diferentes entre ref e fixo
    assert cl(ops={("fixo", "kernel"): 971 * 16}).startswith("REPROVA (operacoes")
    assert cl(ops={("paralelo", "baixa"): 334 * 16}).startswith("REPROVA (operacoes")
    assert cl(ops={("juntas", "sobe"): 183 * 16}).startswith("REPROVA (operacoes")
    # REPROVA vence o SEM PROVA de caminho (aloca de juntas alta e kernels diferentes: reprova)
    assert cl(ops={("juntas", "aloca"): 300 * 16, ("juntas", "kernel"): 1000 * 16}).startswith("REPROVA")
    # SEM PROVA de efeito do rascunho fixo: aloca > 2% do ref (fixo e juntas, limite exato passa), total > 85%
    lim_aloca = int(ALOCA_MAX_FRAC * 372 * 16)   # 119
    for b in FIXO_BRACOS:
        o2 = {(b, "aloca"): lim_aloca}
        if b == "fixo":
            o2[("juntas", "aloca")] = lim_aloca
        else:
            o2[("fixo", "aloca")] = lim_aloca
        assert cl(ops=o2).startswith("SUCESSO"), (b, cl(ops=o2))
    assert cl(ops={("fixo", "aloca"): lim_aloca + 1, ("juntas", "aloca"): lim_aloca + 1}).startswith("SEM PROVA (caminho")
    assert cl(ops={("fixo", "aloca"): lim_aloca + 1, ("juntas", "aloca"): lim_aloca + 1}).startswith("SEM PROVA (caminho nao mostrou efeito: o rascunho fixo nao mostrou efeito na alocacao")
    tot_ref = sum(OPS_REF.values()) * 16
    alvo = int(TOTAL_MAX_FRAC * tot_ref)
    def total_de(b, t):   # leva o total de `b` a t mexendo no `sobe`
        return {(b, "sobe"): OPS_FIXO["sobe"] * 16 + (t - sum(OPS_FIXO.values()) * 16)}
    assert cl(ops=total_de("fixo", alvo) | total_de("juntas", alvo)).startswith("SUCESSO"), cl(ops=total_de("fixo", alvo) | total_de("juntas", alvo))
    assert cl(ops=total_de("fixo", alvo + 1) | total_de("juntas", alvo + 1)).startswith("SEM PROVA (caminho")
    # REPROVA por contagem que devia ser igual (bytes, copias, hits, misses, bypass, despejos) nos pedidos MEDIDOS de cada prompt; um pedido de QUALQUER braco com um a mais basta
    for campo in CAMPOS_IGUAIS:
        for via, caso in (("juntas", "p2"), ("fixo", "p4"), ("paralelo", "p1"), ("juntas", "p3")):
            i = pid(caso, via, 0)
            r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
            assert decide(r_, p_)[0].startswith("REPROVA (contagens") or campo in ("dispositivo_bytes_copiados", "dispositivo_copias"), (campo, via, caso, decide(r_, p_)[0])
        if campo in ("cache_hits", "cache_misses", "cache_bypass", "cache_despejos"):
            for i in (pid("p2", "ref", 0), pid("p4", "ref", 1), pid("p1", "ref", 0)):   # um dos ref medidos difere do outro: cache nao estacionario = NAO DECIDE
                r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
                assert decide(r_, p_)[0].startswith("NAO DECIDE (") and "estacionario" in decide(r_, p_)[0], (campo, i, decide(r_, p_)[0])
    # dispositivo_copias/bytes do pedido incoerentes com o cache (bytes) ou com os pedacos: SEM PROVA de caminho
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "juntas", 0)) and x["campo"] == "dispositivo_bytes_copiados"]
    assert decide(r_, p_)[0].startswith("REPROVA (contagens") or decide(r_, p_)[0].startswith("SEM PROVA"), decide(r_, p_)[0]
    # os ref discordam e o paralelo tambem: NAO DECIDE; ref concordando entre si em um prompt e outro braco diferente em OUTRO prompt: REPROVA vence
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "ref", 0)) and x["campo"] == "cache_hits"]
    [x.update(valor=str(int(x["valor"]) + 5)) for x in r_ if x["pedido"] == str(pid("p4", "juntas", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_)[0].startswith("REPROVA (contagens"), decide(r_, p_)[0]
    # caso do rev-1: cache_hits so no ref medido do p2 (nao estacionario) e cache_misses so em juntas p2: NAO DECIDE (nada e atribuido as unidades naquele prompt)
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "ref", 0)) and x["campo"] == "cache_hits"]
    [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "juntas", 0)) and x["campo"] == "cache_misses"]
    r = decide(r_, p_)[0]; assert r.startswith("NAO DECIDE (") and "estacionario" in r, r
    # idem com o campo instavel DEPOIS do divergente na ordem dos campos (hits do ref instavel, bypass de fixo diferente)
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p4", "ref", 1)) and x["campo"] == "cache_despejos"]
    [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p4", "fixo", 0)) and x["campo"] == "cache_hits"]
    r = decide(r_, p_)[0]; assert r.startswith("NAO DECIDE ("), r
    # p2 nao estacionario e p4 estacionario com braco divergente: REPROVA (comprovada em outro prompt)
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "ref", 0)) and x["campo"] == "cache_hits"]
    [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p4", "fixo", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_)[0].startswith("REPROVA (contagens"), decide(r_, p_)[0]
    # desvio de id ACEITO pelo C3 (empate, passo livre) que altera as contagens de cache do pedido: REPROVA (CRITERIO §2, conservador); sem alterar as contagens segue SUCESSO
    gap_ref[9] = 2 * CRUZ_ABS
    gj = pid("p4", "juntas", 1)
    assert cl(divs={gj: {9: 999}}).startswith("SUCESSO")
    r = cl(divs={gj: {9: 999}}, cam={(gj, "cache_misses"): 2667}); assert r.startswith("REPROVA (contagens"), r
    gap_ref.clear()
    # o SEM PROVA de caminho vence o NAO DECIDE do cache nao estacionario
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "ref", 0)) and x["campo"] == "cache_hits"]
    [x.update(valor="0") for x in r_ if x["pedido"] == str(pid("p2", "juntas", 0)) and x["campo"] == "copia_divididos"]
    assert decide(r_, p_)[0].startswith("SEM PROVA (caminho"), decide(r_, p_)[0]
    # prova de caminho: cada contador errado em cada braco e SEM PROVA (caminho), nunca SUCESSO nem NAO CONFIRMA
    p2 = {b: pid("p2", b, 0) for b in BRACOS}
    casos_caminho = [
        ("juntas", "copia_divididos", 0), ("paralelo", "copia_divididos", 1), ("ref", "copia_divididos", 1), ("fixo", "copia_divididos", 1),
        ("juntas", "copia_pedacos_paralelo", 0), ("juntas", "copia_pedacos_ref", 1), ("ref", "copia_pedacos_paralelo", 1), ("fixo", "copia_pedacos_paralelo", 5),
        ("juntas", "copia_bytes_paralelo", 0), ("ref", "copia_bytes_paralelo", 9), ("fixo", "copia_bytes_ref", 0),
        ("juntas", "rascunho_chamadas_fixo", 0), ("fixo", "rascunho_chamadas_fixo", 0), ("ref", "rascunho_chamadas_fixo", 7), ("paralelo", "rascunho_chamadas_fixo", 7),
        ("juntas", "rascunho_chamadas_ref", 7), ("ref", "rascunho_chamadas_ref", 0), ("paralelo", "rascunho_chamadas_ref", 0),
        ("juntas", "experts_chamadas_grade", 0), ("ref", "experts_chamadas_ref", 3), ("juntas", "chamadas_esperadas", 1),
        ("juntas", "cache_bytes_transferidos", 1),
    ]
    for via, campo, valor in casos_caminho:
        r = cl(cam={(p2[via], campo): valor})
        assert r.startswith("SEM PROVA (caminho") or r.startswith("REPROVA (contagens"), (via, campo, valor, r)
    for via, campo, valor in casos_caminho[:3] + casos_caminho[11:14]:
        assert cl(cam={(p2[via], campo): valor}).startswith("SEM PROVA (caminho"), (via, campo, valor)
    # p3 e contadores no p3 tambem contam
    assert cl(cam={(pid("p3", "juntas"), "copia_divididos"): 0}).startswith("SEM PROVA (caminho")
    assert cl(cam={(pid("p3", "paralelo"), "rascunho_chamadas_fixo"): 1}).startswith("SEM PROVA (caminho")
    # estrutura: SEM PROVA, com cada campo ausente, nao numerico, NaN, negativo ou nao inteiro em qualquer pedido
    ped_j = pid("p2", "juntas", 0)
    for campo in CAMPOS_PEDIDO:
        r_, p_ = sint(); r_ = [x for x in r_ if not (x["pedido"] == str(ped_j) and x["campo"] == campo)]
        assert decide(r_, p_)[0].startswith("SEM PROVA"), campo
    for campo in CAMPOS_INTEIROS:
        for ruim in ("1.5", "-1", "nan", "1e3", "abc", ""):
            assert cl(nan_em={(ped_j, campo): ruim}).startswith("SEM PROVA"), (campo, ruim)
    for campo in ("cruzado_l2_max", "cruzado_abs_max"):
        for ruim in ("nan", "inf", "-1e-7", "abc"):
            assert cl(nan_em={(ped_j, campo): ruim}).startswith("SEM PROVA"), (campo, ruim)
    for ruim in ("nan", "0", "-1", "abc"):
        assert cl(nan_em={(ped_j, "prefill_resto_s"): ruim}).startswith("SEM PROVA"), ruim
    for ruim in ("talvez", "True", ""):
        assert cl(nan_em={(ped_j, "igual_ref_bit_a_bit"): ruim}).startswith("SEM PROVA"), ruim
    # geral: chaves, fios, limites, contagens de operacoes
    for b in BRACOS:
        for op in OPS:
            assert cl(sem=(f"ops_{b}_{op}",)).startswith("SEM PROVA"), (b, op)
            for ruim in ("nan", "-1", "1.5", "x"):
                assert cl(ger={f"ops_{b}_{op}": ruim}).startswith("SEM PROVA"), (b, op, ruim)
    assert cl(ger={"ops_tokens": "15"}).startswith("SEM PROVA")
    assert cl(sem=("ops_tokens",)).startswith("SEM PROVA")
    assert cl(ger={"pedidos": "39"}).startswith("SEM PROVA")
    assert cl(fios=2).startswith("SEM PROVA") and cl(fios=4).startswith("SEM PROVA")
    for k, v in CHAVES_FIXAS:
        assert cl(chaves={kk: ("outra" if kk == k else vv) for kk, vv in CHAVES_FIXAS}).startswith("SEM PROVA"), k
    assert cl(chaves={"chave_densa": "v2a", "chave_experts": "v2a", "chave_agrupamento": "grade", "chave_rascunho": "ref"}).startswith("SUCESSO")   # chave extra e ignorada
    for lim in (("1e-6", None), (None, "1e-5")):
        l = (lim[0] or rust_e(CRUZ_L2), lim[1] or rust_e(CRUZ_ABS))
        assert cl(lims=l).startswith("SEM PROVA"), lim
    assert cl(lims=(CRUZ_L2 * 1.0000001, CRUZ_ABS)).startswith("SEM PROVA")
    for k in ("vram_pico_processo", "vram_teto_nominal", "lim_cruzado_l2", "lim_cruzado_abs", "ref_ids_iguais", "fios", "chave_densa"):
        assert cl(sem=(k,)).startswith("SEM PROVA"), k
    assert cl(ger={"vram_teto_nominal": str(TETO_NOMINAL + 1)}).startswith("SEM PROVA")
    # roteiro: pedido a menos, a mais, fora de ordem, descartado trocado, braco trocado
    r_, p_ = sint(); r2 = [x for x in r_ if x["pedido"] != "40"]; assert decide(r2, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); p2_ = [x for x in p_ if x["pedido"] != "40"]; assert decide(r_, p2_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(via="fixo") for x in r_ if x["pedido"] == "2"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(descartado="0") for x in r_ if x["pedido"] == "2"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); r_.append(dict(r_[0])); assert decide(r_, p_)[0].startswith("SEM PROVA")        # campo repetido
    r_, p_ = sint(); r_.append({"pedido": "41", "caso": "p2", "via": "ref", "descartado": "0", "campo": "x", "valor": "1"}); assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); del r_[5]["valor"]; assert decide(r_, p_)[0].startswith("SEM PROVA")             # coluna ausente
    r_, p_ = sint(); r_[5][None] = ["extra"]; assert decide(r_, p_)[0].startswith("SEM PROVA")        # coluna excedente
    r_, p_ = sint(); r_[5]["pedido"] = "x"; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); p_ = [x for x in p_ if not (x["pedido"] == str(ped_j) and x["passo"] == "3")]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(ms="abc") for x in p_ if x["pedido"] == str(ped_j) and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(id="1") for x in p_ if x["pedido"] == str(ped_j) and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")   # ids do resumo != passos
    r_, p_ = sint(); [x.update(margem="nan") for x in p_ if x["pedido"] == str(ped_j) and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(valor="999") for x in r_ if x["pedido"] == str(ped_j) and x["campo"] == "decode_mediana_ms"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(valor="54") for x in r_ if x["pedido"] == str(ped_j) and x["campo"] == "prefill_tokens"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    # falha fechada: qualquer excecao interna vira SEM PROVA
    assert decide(None, None)[0].startswith("SEM PROVA")
    assert decide([{"x": 1}], [])[0].startswith("SEM PROVA")
    assert decide(*sint(ger={"vram_pico_processo": "x"}))[0].startswith("SEM PROVA")
    # a ordem das classes: estrutura > REPROVA > SEM PROVA de caminho > NAO DECIDE > NAO CONFIRMA > SUCESSO
    #   estrutura + reprova: estrutura
    assert cl(falhas={ped_j: 1}, nan_em={(ped_j, "prefill_resto_s"): "nan"}).startswith("SEM PROVA")
    #   reprova + caminho: reprova
    assert cl(falhas={ped_j: 1}, cam={(ped_j, "copia_divididos"): 0}).startswith("REPROVA")
    #   caminho + nao decide + regride: caminho
    m0 = DEC_REF * DEC_F["ref"]
    assert cl(cam={(ped_j, "copia_divididos"): 0}, ms={pid("p2", "ref", 0): m0 * 1.2}, pre=pre_de("juntas", 1.0, PQ)).startswith("SEM PROVA (caminho")
    #   nao decide + regride: nao decide
    assert cl(ms={pid("p2", "ref", 0): m0 * 1.2}, pre=pre_de("juntas", 1.0, PQ)).startswith("NAO DECIDE")
    #   regride sem mais nada: NAO CONFIRMA
    assert cl(pre=pre_de("juntas", 1.0, PQ)).startswith("NAO CONFIRMA")
    # validade da mesma execucao
    r_, p_ = sint()
    def val(estado="VALIDA", rc="0", ver="VALIDO", a="a", b="b", extra=""):
        return f"AB-VALIDADE v1\nestado={estado}\nrc={rc}\nveredito={ver}\nresumo_sha256={a}\npassos_sha256={b}\n{extra}FIM-VALIDADE\n"
    assert decide_com_validade(r_, p_, val(), "a", "b")[0].startswith("SUCESSO")
    for t in (None, "", "lixo", val().replace("AB-VALIDADE v1", "B-VALIDADE v1"), val().replace("FIM-VALIDADE\n", ""), val(estado="INVALIDA", ver="SEM PROVA", rc="3"),
              val(rc="3"), val(ver="SEM PROVA"), val(estado="INVALIDA", rc="0", ver="VALIDO"), val(a="x"), val(b="x"), val().replace("estado=VALIDA\n", ""), val().replace("resumo_sha256=a\n", "")):
        assert decide_com_validade(r_, p_, t, "a", "b")[0].startswith("SEM PROVA"), t
    assert decide_com_validade(r_, p_, val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade([], [], val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b", erro_leitura="tabela ilegivel")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade([], [], val(), "a", "b", erro_leitura="x")[0].startswith("SEM PROVA")
    assert decide_com_validade(None, None, val(), "a", "b")[0].startswith("SEM PROVA")
    # CLI: tabela ausente ou ilegivel e SEM PROVA sem traceback; tabela valida com validade coerente decide
    import tempfile, io, contextlib
    raiz = os.environ.get("TMPDIR") or ""
    assert raiz and not raiz.startswith("/tmp"), "o autoteste so roda com TMPDIR fora do /tmp (RAM): use roda-autoteste.sh ou TMPDIR em ~/Devs/lastro-rust/tmp"
    with tempfile.TemporaryDirectory(dir=raiz) as dd:
        pref = os.path.join(dd, "ab")
        def roda():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                executa(pref)
            return buf.getvalue()
        assert "SEM PROVA" in roda()
        r_, p_ = sint()
        with open(pref + ".resumo.tsv", "w") as f:
            f.write("\t".join(COLS_RESUMO) + "\n")
            for x in r_:
                f.write("\t".join(x[c] for c in COLS_RESUMO) + "\n")
        with open(pref + ".passos.tsv", "w") as f:
            f.write("\t".join(COLS_PASSOS) + "\n")
            for x in p_:
                f.write("\t".join(x[c] for c in COLS_PASSOS) + "\n")
        assert "SEM PROVA" in roda()   # sem validade-ab.txt
        hs = [hashlib.sha256(open(pref + s, "rb").read()).hexdigest() for s in (".resumo.tsv", ".passos.tsv")]
        with open(os.path.join(dd, "validade-ab.txt"), "w") as f:
            f.write(val(a=hs[0], b=hs[1]))
        assert "DECISAO: SUCESSO" in roda(), roda()
        with open(pref + ".resumo.tsv", "a") as f:
            f.write("0\tgeral\tgeral\t0\tx\t1\n")
        assert "SEM PROVA (as tabelas lidas nao sao as da execucao validada" in roda()
        with open(pref + ".passos.tsv", "w") as f:
            f.write("cabecalho errado\n")
        assert "SEM PROVA" in roda()
    print("autoteste ok")


def executa_interno(pref):
    """CLI: le as duas tabelas (e a validade ao lado), calcula os hashes e imprime a decisao. Tabela ausente ou ilegivel = SEM PROVA, sem traceback."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-ab.txt")) as f:
            val = f.read()
    except (OSError, UnicodeDecodeError):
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
    try:
        relatorio(resumo, passos, val, hs[0], hs[1], erro)
    except Exception as e:
        print("DECISAO: SEM PROVA (erro interno do analisador:", f"{type(e).__name__}: {e})")
    return 0


def executa(pref):
    """Ponto de entrada da CLI com envoltorio: qualquer excecao inesperada de E/S, decodificacao ou analise vira SEM PROVA, sem traceback."""
    try:
        return executa_interno(pref)
    except Exception as e:
        print("DECISAO: SEM PROVA (erro interno do analisador:", f"{type(e).__name__}: {e})")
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
