#!/usr/bin/env python3
"""B (cache de experts, copia do mmap para o staging): aplica a regra CONGELADA (CRITERIO.md, secao 3) as tabelas do teste cache_integra (chave LASTRO_CACHE: via ref e via paralelo,
4 prompts, prefill e decode, mais as contagens de G1 por token do prefill em p2, p4 e p3). Uso:
  analisa-b.py <prefixo>      (le <prefixo>.resumo.tsv e <prefixo>.passos.tsv e, na MESMA pasta, validade-b.txt escrito pelo roteiro no fim da janela;
                               so decide se a validade da mesma execucao for coerente e os hashes das duas tabelas baterem)
  analisa-b.py autoteste
Nenhuma constante da regra vem do dado: os limites do teste (lim_cruzado_*) sao conferidos contra as constantes abaixo. Falha FECHADA: tabela ausente, ilegivel, com celula nao
numerica, NaN ou fora do roteiro e SEM PROVA, nunca SUCESSO."""
import sys, csv, os, re, hashlib, statistics

VIAS = ("ref", "paralelo")
CASOS = [("p2", 16), ("p4", 16), ("p1", 16), ("p3", 4)]          # (prompt, passos de decode), na ordem do roteiro
TOKENS = {"p2": 53, "p4": 37, "p1": 5, "p3": 2217}               # tokens de prompt (dumps do G-1); o teste grava prefill_tokens e o analisador confere
PEQUENOS = ("p2", "p4", "p1")                                    # entram na decisao de decode
PEFILL_PEQ = ("p2", "p4")                                        # entram na decisao de prefill dos pequenos (o p1 tem 4 tokens depois do primeiro: so ruido)
CASOS_CONT = ("p2", "p4", "p3")                                  # prompts com contagem de G1 por token (ref e paralelo)
CAMADAS = 40
FIOS = 3                                                         # fios da copia congelados (a thread que chama e mais dois)
SEQ_PEQUENO = [("ref", 1), ("paralelo", 1), ("ref", 0), ("paralelo", 0), ("paralelo", 0), ("ref", 0)]   # (via, descartado)
SEQ_P3 = [("ref", 1), ("paralelo", 0), ("ref", 0)]
ROTEIRO = []
for _c, _d in CASOS:
    for _v, _x in (SEQ_P3 if _c == "p3" else SEQ_PEQUENO):
        ROTEIRO.append((_c, _v, _x))                              # (caso, via, descartado) do pedido 1 a 21
P_META = 1.10         # SUCESSO: razao de tok/s do prefill (so o prefill_resto) paralelo / ref >= 1,10, nos p2+p4 agregados E no p3 (ver CRITERIO.md 3)
P_PISO = 0.95         # regressao: prefill (p2+p4, p3) ou decode abaixo de 0,95 = NAO MELHORA (REGRIDE)
DEC_MIN = 0.95        # decode: razao ref / paralelo (ms por passo) >= 0,95 nos tres pequenos agregados
G1_RAZAO_MAX = 0.75   # SUCESSO: G1 (cache_pedir, ms por token do prefill) de paralelo <= 75% do de ref em CADA contagem (p2, p4, p3)
DISP = 0.05           # as duas medidas de uma via (pedidos medidos) de um prompt pequeno diferem entre si ate 5% da media; senao NAO DECIDE
EMPATE_MAX = 1.05     # prefill de ambos dentro de [0,95, 1,05] e rotulado EMPATE (e NAO MELHORA)
CRUZ_L2 = 2.0e-6      # limite cruzado paralelo x ref, L2 relativo (o do G12)
CRUZ_ABS = 2.8371810914e-05   # limite cruzado paralelo x ref, abs (o do G12)
FORCADOS = 5
TETO_NOMINAL = 12 * 1024 ** 3
CAMPOS_INTEIROS = ("dispositivo_copias", "dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos", "cache_bytes_transferidos",
                   "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref", "copia_bytes_paralelo", "copia_divididos",
                   "rascunho_chamadas_fixo", "experts_chamadas_ref", "experts_chamadas_grade", "chamadas_esperadas")
CAMPOS_PEDIDO = ("decode_mediana_ms", "decode_passos", "prefill_tokens", "prefill_s", "prefill_resto_s", "ids_gerados", "cruzado_l2_max", "cruzado_abs_max", "falhas", "div_passo", "div_gap", "igual_ref_bit_a_bit") + CAMPOS_INTEIROS
# o que a unidade promete IGUAL entre ref e paralelo: nos pedidos medidos de cada prompt e nas contagens (mesmos bytes, mesmas copias, mesmos acertos e faltas, mesmas operacoes)
CAMPOS_IGUAIS = ("dispositivo_bytes_copiados", "dispositivo_copias", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos")
CAMPOS_CONT = ("tokens", "prefill_parede_s", "pedir_ms_token", "pedir_n", "memcpy_ms_token", "memcpy_n", "h2d_ms_token", "h2d_n", "espera_ms_token", "espera_n", "sync_ms_token", "sync_n",
               "dispositivo_copias", "dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos", "cache_bytes_transferidos", "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref", "copia_bytes_paralelo",
               "copia_divididos", "pico_usado")
CAMPOS_CONT_INT = ("tokens", "pedir_n", "memcpy_n", "h2d_n", "espera_n", "sync_n", "dispositivo_copias", "dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass",
                   "cache_despejos", "cache_bytes_transferidos", "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref", "copia_bytes_paralelo", "copia_divididos", "pico_usado")
CAMPOS_CONT_IGUAIS = ("tokens", "dispositivo_bytes_copiados", "dispositivo_copias", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos", "memcpy_n", "h2d_n", "pedir_n", "sync_n")
CHAVES_FIXAS = (("chave_densa", "v2a"), ("chave_experts", "v2a"), ("chave_agrupamento", "grade"), ("chave_rascunho", "ref"))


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
            if r["campo"] in geral:
                raise ValueError(f"campo geral {r['campo']} repetido")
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
    return None if len(ms) != n or None in ms or any(m < 0 for m in ms) else statistics.median(ms)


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
            return f"pedido {i}: tabela de passos com caso, via ou descartado diferente"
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
    if inteiro(geral.get("contagens")) != len(CASOS_CONT) * len(VIAS):
        return "numero de contagens diferente do congelado"
    for caso in CASOS_CONT:
        for via in VIAS:
            c = contagem(geral, caso, via)
            if c is None:
                return f"contagem de {caso} {via} ausente, ilegivel ou invalida"
            if c["tokens"] != TOKENS[caso] - 1:
                return f"contagem de {caso} {via}: tokens diferentes de {TOKENS[caso] - 1}"
            if c["memcpy_n"] != c["dispositivo_copias"] or c["h2d_n"] != c["dispositivo_copias"]:
                return f"contagem de {caso} {via}: operacoes do perfil (memcpy {c['memcpy_n']}, h2d {c['h2d_n']}) diferentes das copias do dispositivo ({c['dispositivo_copias']})"
            if c["pedir_n"] != CAMADAS * c["tokens"] or c["sync_n"] != CAMADAS * c["tokens"]:
                return f"contagem de {caso} {via}: pedir ({c['pedir_n']}) ou sync ({c['sync_n']}) diferentes de {CAMADAS} por token"
            if c["pedir_ms_token"] <= 0 or c["memcpy_ms_token"] <= 0 or c["prefill_parede_s"] <= 0:
                return f"contagem de {caso} {via}: tempo de G1 nao positivo"
    return None


def inteiro(x):
    """Inteiro decimal nao negativo escrito so com digitos ('5.0', '1e3', '-1', '0.5', 'NaN', 'inf' e texto nao sao inteiros); senao None."""
    return int(x) if isinstance(x, str) and re.fullmatch(r"[0-9]+", x) else None


def finito0(x):
    """Numero finito >= 0, ou None."""
    v = num(x)
    return v if v is not None and v >= 0 else None


def contagem(geral, caso, via):
    """Os campos da contagem de G1 de (caso, via) como numeros, ou None se algum falta ou e invalido (inteiro onde deve ser inteiro)."""
    out = {}
    for k in CAMPOS_CONT:
        t = geral.get(f"g1_{caso}_{via}_{k}")
        v = inteiro(t) if k in CAMPOS_CONT_INT else num(t)
        if v is None or (k not in CAMPOS_CONT_INT and v < 0):
            return None
        out[k] = v
    return out


def pedidos_do_caso(caso):
    return [i for i, (c, _, _) in enumerate(ROTEIRO, start=1) if c == caso]


def corretude(pedidos, ps):
    """(ok, motivos). Falhas contra o dump (C1) em todo pedido de todo prompt; cruzado (C2) e ids (C3) nos pedidos paralelo, contra o primeiro pedido (ref) do MESMO prompt.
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
            if d["_via"] != "paralelo":
                continue
            l2, ab = num(d["cruzado_l2_max"]), num(d["cruzado_abs_max"])
            if l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS:
                motivos.append(f"pedido {i} ({caso} paralelo): diferenca de logits contra o ref fora do limite (L2 {d['cruzado_l2_max']}, abs {d['cruzado_abs_max']})")
            ids = [i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])]
            div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)
            if str(div if div is not None else "-") != d["div_passo"]:
                motivos.append(f"pedido {i} ({caso} paralelo): primeiro desvio de id {div} diferente do registrado pelo teste ({d['div_passo']})")
            elif div is not None:
                gap = num(d["div_gap"])
                if not (div >= FORCADOS and gap is not None and gap <= 2 * CRUZ_ABS):
                    motivos.append(f"pedido {i} ({caso} paralelo): primeiro id diferente do ref no passo {div} (gap {d['div_gap']}): nao e empate de logits")
            elif d["div_gap"] != "-":
                motivos.append(f"pedido {i} ({caso} paralelo): sem desvio mas com div_gap registrado")
    return (not motivos), motivos


def contagens_iguais(pedidos, geral):
    """(motivo_reprova, motivo_nao_decide), cada um None se nao ha o que apontar. (a) nos pedidos MEDIDOS de cada prompt (o cache chega ao estado estacionario no 2o pedido do prompt, G14):
    primeiro os `ref` medidos tem de concordar entre si; se nao concordam, o cache nao esta estacionario e o campo NAO DECIDE (nao e culpa do paralelo); so se os `ref` concordam e algum
    `paralelo` difere o motivo e REPROVA. (b) nas contagens ref x paralelo de cada prompt (mesmos bytes, copias, acertos, faltas e operacoes do perfil): diferenca = REPROVA."""
    nd = None
    for caso, _ in CASOS:
        for k in CAMPOS_IGUAIS:
            ref = {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "ref")}
            par = {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "paralelo")}
            if len(ref) != 1:
                nd = nd or f"{caso}: {k} difere entre os pedidos ref medidos ({sorted(v for v in ref if v is not None)}): o cache nao esta estacionario"
                continue
            if par != ref:
                return f"{caso}: {k} do paralelo ({sorted(v for v in par if v is not None)}) difere do ref ({sorted(v for v in ref if v is not None)})", None
    for caso in CASOS_CONT:
        a, b = contagem(geral, caso, "ref"), contagem(geral, caso, "paralelo")
        for k in CAMPOS_CONT_IGUAIS:
            if a[k] != b[k]:
                return f"contagem de {caso}: {k} difere entre ref ({a[k]}) e paralelo ({b[k]})", None
    return None, nd


def caminho_ok(pedidos, geral):
    """None se, em TODO pedido e em toda contagem, os pedacos do caminho pedido batem com as copias e os bytes do proprio dispositivo, a outra chave e zero, o paralelo dividiu todos os pedacos,
    o rascunho ficou em ref e o agrupamento dos experts rodou; senao o motivo (SEM PROVA)."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        d = pedidos[i]
        esp = (TOKENS[caso] + dict(CASOS)[caso]) * CAMADAS
        if inteiro(d["chamadas_esperadas"]) != esp:
            return f"pedido {i}: chamadas_esperadas {d['chamadas_esperadas']} diferente de {esp}"
        copias, bytes_ = inteiro(d["dispositivo_copias"]), inteiro(d["dispositivo_bytes_copiados"])
        if copias == 0 or bytes_ != inteiro(d["cache_bytes_transferidos"]):
            return f"pedido {i} ({caso} {via}): copias {d['dispositivo_copias']} ou bytes do dispositivo {d['dispositivo_bytes_copiados']} incoerentes com os do cache ({d['cache_bytes_transferidos']})"
        ped = {v: inteiro(d[f"copia_pedacos_{v}"]) for v in VIAS}
        byt = {v: inteiro(d[f"copia_bytes_{v}"]) for v in VIAS}
        outra = "paralelo" if via == "ref" else "ref"
        if (ped[via], byt[via], ped[outra], byt[outra]) != (copias, bytes_, 0, 0):
            return f"pedido {i} ({caso} {via}): a copia nao rodou como esperado (pedacos ref {ped['ref']} e paralelo {ped['paralelo']}, bytes ref {byt['ref']} e paralelo {byt['paralelo']}; esperado {copias} pedacos e {bytes_} bytes em {via}, 0 na outra)"
        div = inteiro(d["copia_divididos"])
        if div != (copias if via == "paralelo" else 0):
            return f"pedido {i} ({caso} {via}): pedacos divididos entre os fios {d['copia_divididos']} (esperado {copias if via == 'paralelo' else 0})"
        if inteiro(d["rascunho_chamadas_fixo"]) != 0:
            return f"pedido {i}: o rascunho rodou em fixo ({d['rascunho_chamadas_fixo']} chamadas); a unidade B deixa o rascunho em ref"
        if inteiro(d["experts_chamadas_grade"]) != esp or inteiro(d["experts_chamadas_ref"]) != 0:
            return f"pedido {i} ({caso} {via}): o agrupamento dos experts nao rodou como esperado (grade {d['experts_chamadas_grade']}, ref {d['experts_chamadas_ref']}, esperado {esp} e 0)"
    for caso in CASOS_CONT:
        for via in VIAS:
            c = contagem(geral, caso, via)
            ped_via, ped_outra = (c["copia_pedacos_ref"], c["copia_pedacos_paralelo"]) if via == "ref" else (c["copia_pedacos_paralelo"], c["copia_pedacos_ref"])
            if (ped_via, ped_outra) != (c["dispositivo_copias"], 0):
                return f"contagem de {caso} {via}: pedacos da chave pedida {ped_via} e da outra {ped_outra} (esperado {c['dispositivo_copias']} e 0)"
            byt_via, byt_outra = (c["copia_bytes_ref"], c["copia_bytes_paralelo"]) if via == "ref" else (c["copia_bytes_paralelo"], c["copia_bytes_ref"])
            if (byt_via, byt_outra) != (c["dispositivo_bytes_copiados"], 0):
                return f"contagem de {caso} {via}: bytes da chave pedida {byt_via} e da outra {byt_outra} (esperado {c['dispositivo_bytes_copiados']} e 0)"
            if c["dispositivo_bytes_copiados"] != c["cache_bytes_transferidos"]:
                return f"contagem de {caso} {via}: bytes do dispositivo {c['dispositivo_bytes_copiados']} incoerentes com os do cache ({c['cache_bytes_transferidos']})"
            if c["copia_divididos"] != (c["dispositivo_copias"] if via == "paralelo" else 0):
                return f"contagem de {caso} {via}: pedacos divididos {c['copia_divididos']} (esperado {c['dispositivo_copias'] if via == 'paralelo' else 0})"
    return None


def medidos(pedidos, caso, via):
    return [i for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == via and pedidos[i]["_desc"] == 0]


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
    erro, nao_decide = contagens_iguais(pedidos, geral)
    if erro:   # REPROVA vem antes de qualquer SEM PROVA de caminho ou de efeito (CRITERIO §3)
        return f"REPROVA (contagens que deviam ser iguais: {erro})", linhas
    erro = caminho_ok(pedidos, geral)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    if nao_decide:   # os ref medidos discordam entre si: cache nao estacionario, nao se atribui ao paralelo
        return f"NAO DECIDE ({nao_decide})", linhas
    # referencia reprodutivel: os pedidos ref de cada prompt dao os mesmos ids entre si (recalculado das tabelas)
    for caso, _ in CASOS:
        refs = [tuple(i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])) for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == "ref"]
        if len(set(refs)) != 1:
            return f"NAO DECIDE (os pedidos ref de {caso} nao deram os mesmos ids entre si: a referencia nao e reprodutivel)", linhas
    if geral.get("ref_ids_iguais") != "true":
        return "NAO DECIDE (o teste registrou ref_ids_iguais diferente de true)", linhas
    # duas medidas por via nos prompts pequenos: decode (p2, p4, p1) e prefill_resto (p2, p4); dispersao <= DISP
    med, pre = {}, {}
    for caso in PEQUENOS:
        for via in VIAS:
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
    if len(medidos(pedidos, "p3", "ref")) != 1 or len(medidos(pedidos, "p3", "paralelo")) != 1:
        return "SEM PROVA (faltam as medidas de prefill do p3)", linhas
    dec_ref, dec_par = sum(med[(c, "ref")] for c in PEQUENOS), sum(med[(c, "paralelo")] for c in PEQUENOS)
    dec_ganho = dec_ref / dec_par
    p_peq = sum(pre[(c, "ref")] for c in PEFILL_PEQ) / sum(pre[(c, "paralelo")] for c in PEFILL_PEQ)
    p3 = {v: num(pedidos[medidos(pedidos, "p3", v)[0]]["prefill_resto_s"]) for v in VIAS}
    p_p3 = p3["ref"] / p3["paralelo"]
    g1 = {}
    for caso in CASOS_CONT:
        a, b = contagem(geral, caso, "ref"), contagem(geral, caso, "paralelo")
        g1[caso] = b["pedir_ms_token"] / a["pedir_ms_token"]
        linhas.append(f"  G1 {caso}: ref {a['pedir_ms_token']:.3f} ms/token, paralelo {b['pedir_ms_token']:.3f} (razao {g1[caso]:.3f}, meta <= {G1_RAZAO_MAX}); memcpy {a['memcpy_ms_token']:.3f} -> {b['memcpy_ms_token']:.3f}; "
                      f"sync {a['sync_ms_token']:.3f} -> {b['sync_ms_token']:.3f}; operacoes por token (ref e paralelo iguais): memcpy {a['memcpy_n'] / a['tokens']:.1f}, h2d {a['h2d_n'] / a['tokens']:.1f}, pedir {a['pedir_n'] / a['tokens']:.1f}; "
                      f"bytes {a['dispositivo_bytes_copiados']} em {a['dispositivo_copias']} copias")
    linhas.append(f"  prefill (razao de tok/s paralelo/ref, so o prefill_resto): p2+p4 {p_peq:.3f} (meta {P_META}, piso {P_PISO}), p3 {p_p3:.3f}")
    linhas.append(f"  decode: ref {dec_ref / 3:.3f} ms/passo, paralelo {dec_par / 3:.3f} ms/passo (medias dos 3 prompts), razao {dec_ganho:.3f}x (minimo {DEC_MIN})")
    bits = [pedidos[i].get("igual_ref_bit_a_bit", "-") for i in sorted(pedidos) if pedidos[i]["_via"] == "paralelo"]
    linhas.append(f"  igualdade bit a bit com o ref (relato, nao exigida) nos pedidos paralelo: {','.join(bits)}")
    regride = [r for r, v, m in (("prefill p2+p4", p_peq, P_PISO), ("prefill p3", p_p3, P_PISO), ("decode", dec_ganho, DEC_MIN)) if v < m]
    if regride:
        return f"NAO MELHORA (REGRIDE: {', '.join(regride)} abaixo de {P_PISO}; corretude ok)", linhas
    g1_acima = [c for c in CASOS_CONT if g1[c] > G1_RAZAO_MAX]
    if p_peq >= P_META and p_p3 >= P_META and not g1_acima:
        return (f"SUCESSO (corretude ok; prefill p2+p4 {p_peq:.3f}x e p3 {p_p3:.3f}x >= {P_META}; G1 <= {G1_RAZAO_MAX} do ref em " + ", ".join(f"{c} {g1[c]:.3f}" for c in CASOS_CONT) +
                f"; decode {dec_ganho:.3f}x sem regressao)"), linhas
    if p_peq >= P_META and p_p3 >= P_META:
        return f"NAO MELHORA (G1 ACIMA DA META: {', '.join(f'{c} {g1[c]:.3f}' for c in g1_acima)} > {G1_RAZAO_MAX}; prefill p2+p4 {p_peq:.3f}x, p3 {p_p3:.3f}x; corretude ok)", linhas
    rot = "EMPATE" if max(p_peq, p_p3) <= EMPATE_MAX else "ABAIXO DA META"
    return f"NAO MELHORA ({rot}: prefill p2+p4 {p_peq:.3f}x, p3 {p_p3:.3f}x, meta {P_META} em ambos; corretude ok)", linhas


def le_validade(texto):
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != "B-VALIDADE v1" or ls[-1] != "FIM-VALIDADE":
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
    """Envoltorio de seguranca da decisao completa (validade, hashes e tabelas): excecao inesperada = SEM PROVA."""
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
    assert rust_e(CRUZ_ABS) == "2.8371810914e-5" and rust_e(CRUZ_L2) == "2e-6" and rust_e(0.5) == "5e-1" and rust_e(123.0) == "1.23e2" and float(rust_e(CRUZ_ABS)) == CRUZ_ABS
    assert len(ROTEIRO) == 21 and ROTEIRO[0] == ("p2", "ref", 1) and ROTEIRO[-1] == ("p3", "ref", 0)
    assert len(set(ROTEIRO[:6])) == 4 and len(CAMPOS_PEDIDO) == len(set(CAMPOS_PEDIDO)) and len(CAMPOS_CONT) == len(set(CAMPOS_CONT))
    gap_ref = {}   # passo -> gap gravado pelo teste (padrao: gap largo)
    COPIAS = {"p2": 9750, "p4": 8000, "p1": 3000, "p3": 686727}                  # copias de um pedido completo (estacionario)
    COP_CONT = {"p2": 9000, "p4": 7500, "p3": 680000}                            # copias de uma contagem (so o prefill)
    FATIA3 = 3342336
    PRE_REF = {"p2": 1.89, "p4": 1.40, "p1": 0.15, "p3": 108.0}                  # prefill_resto_s do ref
    G1_REF = {"p2": 17.86, "p4": 15.0, "p3": 29.8}                               # ms por token do ref

    def sint(ms=None, pre=None, divs=None, cruz=None, falhas=None, ref_ids="true", pico=7 * 1024 ** 3, lims=None, cam=None, sem=(), chaves=None, nan_em=None, ger=None, fios=FIOS, contagens=None, copias=None):
        """ms = {pedido: ms por passo}; pre = {pedido: prefill_resto_s}; divs = {pedido: {passo: id}}; cruz = {pedido: (l2, abs)}; falhas = {pedido: n}; cam = {(pedido, campo): valor}
        (muda qualquer campo do pedido); ger = {chave geral: valor} (contagens e demais); sem = campos gerais omitidos; nan_em = {(pedido, campo): texto}; copias = {pedido: n} (copias do pedido)."""
        res, pas = [], []
        dec = dict(CASOS)
        for i, (caso, via, d) in enumerate(ROTEIRO, start=1):
            n = dec[caso]
            ids = [100 + k for k in range(n + 1)]
            if divs and i in divs:
                for pp, vv in divs[i].items():
                    ids[pp] = vv
            msi = (ms or {}).get(i, 53.0)
            l2, ab = (cruz or {}).get(i, (1e-7, 1e-6) if via == "paralelo" else (0.0, 0.0))
            esp = (TOKENS[caso] + n) * CAMADAS
            cp = (copias or {}).get(i, COPIAS[caso])
            pr = (pre or {}).get(i, PRE_REF[caso] if via == "ref" else PRE_REF[caso] / 1.3)
            campos = {"decode_mediana_ms": f"{msi:.4f}", "decode_passos": str(n), "prefill_tokens": str(TOKENS[caso]), "prefill_s": f"{pr * 1.1:.6f}", "prefill_resto_s": f"{pr:.6f}",
                      "ids_gerados": ",".join(map(str, ids)), "cruzado_l2_max": rust_e(l2), "cruzado_abs_max": rust_e(ab), "falhas": str((falhas or {}).get(i, 0)),
                      "div_passo": "-", "div_gap": "-", "rascunho_chamadas_fixo": "0", "experts_chamadas_ref": "0", "experts_chamadas_grade": str(esp), "chamadas_esperadas": str(esp),
                      "igual_ref_bit_a_bit": "true", "dispositivo_copias": str(cp), "dispositivo_bytes_copiados": str(cp * FATIA3 // 3), "cache_bytes_transferidos": str(cp * FATIA3 // 3),
                      "cache_hits": "18830", "cache_misses": str(cp // 3), "cache_bypass": str(cp // 6), "cache_despejos": "0",
                      "copia_pedacos_ref": str(cp if via == "ref" else 0), "copia_pedacos_paralelo": str(cp if via == "paralelo" else 0),
                      "copia_bytes_ref": str(cp * FATIA3 // 3 if via == "ref" else 0), "copia_bytes_paralelo": str(cp * FATIA3 // 3 if via == "paralelo" else 0),
                      "copia_divididos": str(cp if via == "paralelo" else 0)}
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
                 ("vram_pico_processo", str(pico)), ("ref_ids_iguais", ref_ids), ("fios", str(fios)), ("contagens", str(len(CASOS_CONT) * len(VIAS) if contagens is None else contagens))]
        geral += list((chaves or dict(CHAVES_FIXAS)).items())
        for caso in CASOS_CONT:
            for via in VIAS:
                t = TOKENS[caso] - 1
                cc = COP_CONT[caso]
                g1 = G1_REF[caso] * (1.0 if via == "ref" else 0.5)
                c = {"tokens": t, "prefill_parede_s": 1.0, "pedir_ms_token": g1, "pedir_n": CAMADAS * t, "memcpy_ms_token": g1 * 0.88, "memcpy_n": cc, "h2d_ms_token": 0.01, "h2d_n": cc,
                     "espera_ms_token": 0.01, "espera_n": cc, "sync_ms_token": 1.7, "sync_n": CAMADAS * t, "dispositivo_copias": cc, "dispositivo_bytes_copiados": cc * FATIA3 // 3,
                     "cache_hits": 18000, "cache_misses": cc // 3, "cache_bypass": 3000, "cache_despejos": 0, "copia_pedacos_ref": cc if via == "ref" else 0,
                     "copia_pedacos_paralelo": cc if via == "paralelo" else 0, "cache_bytes_transferidos": cc * FATIA3 // 3,
                     "copia_bytes_ref": cc * FATIA3 // 3 if via == "ref" else 0, "copia_bytes_paralelo": cc * FATIA3 // 3 if via == "paralelo" else 0, "copia_divididos": cc if via == "paralelo" else 0, "pico_usado": 5 * 1024 ** 3}
                for k in CAMPOS_CONT:
                    geral.append((f"g1_{caso}_{via}_{k}", str((ger or {}).get((caso, via, k), c[k]))))
        for k, v in geral:
            res.append({"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": k, "valor": v})
        res = [x for x in res if not (x["pedido"] == "0" and x["campo"] in sem)]
        return res, pas

    def cl(**kw):
        return decide(*sint(**kw))[0]

    def pid(caso, via, k=0):   # numero do k-esimo pedido MEDIDO (descartado=0) da via no prompt
        return [i for i, (c, v, d) in enumerate(ROTEIRO, start=1) if c == caso and v == via and d == 0][k]
    PEQ = {c: [pid(c, "ref", 0), pid(c, "ref", 1), pid(c, "paralelo", 0), pid(c, "paralelo", 1)] for c in PEQUENOS}
    P3R, P3P = pid("p3", "ref"), pid("p3", "paralelo")

    def pre_par(g, casos=("p2", "p4", "p3")):   # prefill do paralelo = ref / g nos casos dados
        return {i: PRE_REF[c] / g for i, (c, v, d) in enumerate(ROTEIRO, start=1) if v == "paralelo" and c in casos}

    def g1_par(r, casos=CASOS_CONT):   # G1 do paralelo = ref * r
        return {(c, "paralelo", "pedir_ms_token"): G1_REF[c] * r for c in casos}
    ok = cl()
    assert ok.startswith("SUCESSO"), ok   # prefill 1,3x e G1 0,5 em todos
    # fronteira do prefill (P_META = 1,10), em p2+p4 e em p3 separados: 1,101 passa, 1,099 nao (ABAIXO DA META)
    assert cl(pre=pre_par(1.101)).startswith("SUCESSO"), cl(pre=pre_par(1.101))
    assert "ABAIXO DA META" in cl(pre=pre_par(1.099)), cl(pre=pre_par(1.099))
    assert "ABAIXO DA META" in cl(pre=pre_par(1.099, ("p2", "p4"))), cl(pre=pre_par(1.099, ("p2", "p4")))
    assert "ABAIXO DA META" in cl(pre=pre_par(1.099, ("p3",))), cl(pre=pre_par(1.099, ("p3",)))
    assert cl(pre=pre_par(1.101) | {i: v for i, v in pre_par(1.5, ("p3",)).items()}).startswith("SUCESSO")
    # p2+p4 agregados (a soma dos tempos): p2 lento e p4 rapido compensam, desde que o agregado passe
    assert cl(pre={pid("p2", "paralelo", 0): 1.89 / 1.0, pid("p2", "paralelo", 1): 1.89 / 1.0, pid("p4", "paralelo", 0): 1.40 / 2.0, pid("p4", "paralelo", 1): 1.40 / 2.0}).startswith("SUCESSO")
    # o p1 nao entra no prefill (so ruido) mesmo se o paralelo for lento nele
    assert cl(pre={PEQ["p1"][2]: 5.0, PEQ["p1"][3]: 5.0}).startswith("SUCESSO")
    # EMPATE e regressao do prefill (piso 0,95: no limite passa como ABAIXO/EMPATE, abaixo vira REGRIDE)
    assert "EMPATE" in cl(pre=pre_par(1.0)), cl(pre=pre_par(1.0))
    assert "EMPATE" in cl(pre=pre_par(0.951)), cl(pre=pre_par(0.951))
    assert "REGRIDE" in cl(pre=pre_par(0.949)), cl(pre=pre_par(0.949))
    assert "REGRIDE" in cl(pre=pre_par(0.949, ("p3",))), cl(pre=pre_par(0.949, ("p3",)))
    assert "REGRIDE" in cl(pre=pre_par(0.949, ("p2", "p4")) | pre_par(2.0, ("p3",)))
    assert "ABAIXO DA META" in cl(pre=pre_par(1.07)), cl(pre=pre_par(1.07))   # entre o empate e a meta
    # decode: razao ref/paralelo >= 0,95 (53 / 55,8 = 0,95); abaixo regride; a melhora de decode nao e exigida
    assert cl(ms={i: 53.0 / 0.951 for c in PEQUENOS for i in PEQ[c][2:]}).startswith("SUCESSO")
    assert "REGRIDE" in cl(ms={i: 53.0 / 0.949 for c in PEQUENOS for i in PEQ[c][2:]})
    assert cl(ms={i: 20.0 for c in PEQUENOS for i in PEQ[c][2:]}).startswith("SUCESSO")
    # G1 (razao paralelo/ref <= 0,75, em cada contagem): no limite passa, 1% acima nao, mesmo com o prefill bom
    assert cl(ger=g1_par(0.7499)).startswith("SUCESSO"), cl(ger=g1_par(0.7499))
    for c in CASOS_CONT:
        assert "G1 ACIMA DA META" in cl(ger=g1_par(0.7501, (c,))), (c, cl(ger=g1_par(0.7501, (c,))))
    assert "G1 ACIMA DA META" in cl(ger=g1_par(1.0))
    # prefill abaixo da meta vence o rotulo do G1 (G1 tambem acima)
    assert "ABAIXO DA META" in cl(pre=pre_par(1.05), ger=g1_par(0.9)), cl(pre=pre_par(1.05), ger=g1_par(0.9))
    # descartados nao entram na decisao (ref e paralelo descartados lentos)
    lentos = {i: 400.0 for i, (c, v, d) in enumerate(ROTEIRO, start=1) if d == 1}
    assert cl(ms=lentos, pre={i: 900.0 for i in lentos}).startswith("SUCESSO")
    # dispersao entre as duas medidas da mesma via no mesmo prompt pequeno: 5,0% passa, 5,7% nao (decode em p2, p4, p1; prefill em p2 e p4; ref e paralelo)
    r1, r2 = PEQ["p2"][0], PEQ["p2"][1]
    assert cl(ms={r1: 51.75, r2: 54.25}).startswith("SUCESSO"), cl(ms={r1: 51.75, r2: 54.25})
    assert cl(ms={r1: 51.0, r2: 54.0}).startswith("NAO DECIDE")
    assert cl(ms={PEQ["p4"][2]: 40.0, PEQ["p4"][3]: 45.0}).startswith("NAO DECIDE")
    assert cl(ms={PEQ["p1"][0]: 60.0}).startswith("NAO DECIDE")
    assert cl(pre={PEQ["p2"][2]: 1.89 / 1.3 * 0.98, PEQ["p2"][3]: 1.89 / 1.3 * 1.02}).startswith("SUCESSO")
    assert cl(pre={PEQ["p2"][2]: 1.89 / 1.3 * 0.94, PEQ["p2"][3]: 1.89 / 1.3 * 1.06}).startswith("NAO DECIDE")
    assert cl(pre={PEQ["p4"][0]: 1.40 * 0.9, PEQ["p4"][1]: 1.40 * 1.1}).startswith("NAO DECIDE")
    assert cl(pre={PEQ["p1"][2]: 0.01, PEQ["p1"][3]: 9.0}).startswith("SUCESSO")   # p1 sem decisao de prefill, sem dispersao exigida
    # ref nao reprodutivel entre si (recalculado das tabelas e pela bandeira)
    assert cl(ref_ids="false").startswith("NAO DECIDE")
    assert cl(divs={PEQ["p2"][1]: {9: 999}}).startswith("NAO DECIDE")
    assert cl(divs={P3R: {2: 999}}).startswith("NAO DECIDE")
    # corretude: cruzado no limite passa, acima reprova, em qualquer prompt (inclusive p3); falha contra o dump reprova em ref tambem
    assert cl(cruz={PEQ["p2"][2]: (CRUZ_L2, CRUZ_ABS)}).startswith("SUCESSO")
    assert cl(cruz={PEQ["p4"][3]: (CRUZ_L2 * 1.01, 1e-6)}).startswith("REPROVA")
    assert cl(cruz={PEQ["p1"][2]: (1e-7, CRUZ_ABS * 1.01)}).startswith("REPROVA")
    assert cl(cruz={P3P: (CRUZ_L2 * 1.01, 1e-6)}).startswith("REPROVA")
    assert cl(falhas={PEQ["p2"][0]: 1}).startswith("REPROVA")
    assert cl(falhas={P3P: 1}).startswith("REPROVA")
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
    gap_ref[2] = 0.0
    assert cl(divs={P3P: {2: 999}}).startswith("REPROVA")   # p3 so tem 4 passos: todos forcados
    gap_ref[10] = 5.0
    assert cl(divs={gq: {9: 999, 10: 998}}).startswith("SUCESSO"), cl(divs={gq: {9: 999, 10: 998}})   # so o primeiro desvio conta
    gap_ref[9], gap_ref[10] = 5.0, 0.0
    assert cl(divs={gq: {9: 999, 10: 998}}).startswith("REPROVA")
    gap_ref.clear()
    r_, p_ = sint(divs={gq: {9: 999}}); [x.update(valor="12") for x in r_ if x["pedido"] == str(gq) and x["campo"] == "div_passo"]
    assert decide(r_, p_)[0].startswith("REPROVA")
    r_, p_ = sint(); [x.update(valor="1e-9") for x in r_ if x["pedido"] == str(gq) and x["campo"] == "div_gap"]
    assert decide(r_, p_)[0].startswith("REPROVA")
    # VRAM acima do teto reprova antes das contagens e do caminho; no limite exato passa
    assert cl(pico=TETO_NOMINAL + 1).startswith("REPROVA")
    assert cl(pico=TETO_NOMINAL).startswith("SUCESSO")
    assert cl(pico=13 * 1024 ** 3, cam={(PEQ["p2"][2], "copia_divididos"): 0}).startswith("REPROVA")
    assert cl(pico=TETO_NOMINAL + 1, ger={("p2", "paralelo", "copia_divididos"): 1}).startswith("REPROVA")
    # REPROVA por contagem que devia ser igual: bytes, copias, hits, misses, bypass, despejos entre os pedidos MEDIDOS de um prompt (uma copia a mais em UM pedido basta)
    for campo in CAMPOS_IGUAIS:
        for i in (PEQ["p2"][3], PEQ["p4"][2], P3P):   # um pedido paralelo medido com um valor a mais, os ref concordando entre si
            r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
            assert decide(r_, p_)[0].startswith("REPROVA (contagens"), (campo, i, decide(r_, p_)[0])
        # um dos dois ref medidos de um prompt pequeno difere do outro: cache nao estacionario = NAO DECIDE (nao REPROVA), em cada campo
        for i in (PEQ["p2"][0], PEQ["p4"][1], PEQ["p1"][0]) if campo in ("cache_hits", "cache_misses", "cache_bypass", "cache_despejos") else ():   # bytes e copias do dispositivo tem a coerencia do caminho (SEM PROVA) antes
            r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
            assert decide(r_, p_)[0].startswith("NAO DECIDE (") and "estacionario" in decide(r_, p_)[0], (campo, i, decide(r_, p_)[0])
    # ref != ref E paralelo diferente dos dois: os ref discordam, mas o paralelo difere do ref de qualquer jeito? so REPROVA se os ref concordam; aqui os ref discordam: NAO DECIDE
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(PEQ["p2"][0]) and x["campo"] == "cache_hits"]
    [x.update(valor=str(int(x["valor"]) + 5)) for x in r_ if x["pedido"] == str(PEQ["p2"][2]) and x["campo"] == "cache_hits"]
    assert decide(r_, p_)[0].startswith("NAO DECIDE ("), decide(r_, p_)[0]
    # ref != ref em um prompt, mas paralelo diferente do ref em OUTRO campo ou prompt com ref concordando: REPROVA vence
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(PEQ["p2"][0]) and x["campo"] == "cache_hits"]
    [x.update(valor=str(int(x["valor"]) + 5)) for x in r_ if x["pedido"] == str(PEQ["p4"][2]) and x["campo"] == "cache_misses"]
    assert decide(r_, p_)[0].startswith("REPROVA (contagens"), decide(r_, p_)[0]
    # o SEM PROVA de caminho vence o NAO DECIDE do cache nao estacionario
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(PEQ["p2"][0]) and x["campo"] == "cache_hits"]
    [x.update(valor="0") for x in r_ if x["pedido"] == str(PEQ["p2"][2]) and x["campo"] == "copia_divididos"]
    assert decide(r_, p_)[0].startswith("SEM PROVA (caminho"), decide(r_, p_)[0]
    # os pedidos descartados NAO entram na igualdade (o primeiro pedido do prompt tem o cache frio)
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 7)) for x in r_ if x["pedido"] == "1" and x["campo"] in CAMPOS_IGUAIS]
    assert decide(r_, p_)[0].startswith("SEM PROVA (caminho"), decide(r_, p_)[0]   # a igualdade nao olha o descartado; so a coerencia do caminho (pedacos x copias) o pega
    # REPROVA por contagem que devia ser igual entre ref e paralelo nas contagens de G1, em cada campo e em cada prompt
    for caso in CASOS_CONT:
        for campo in ("dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos"):
            for via in VIAS:
                r_, p_ = sint(ger={(caso, via, campo): 123456789})
                assert decide(r_, p_)[0].startswith("REPROVA (contagens"), (caso, via, campo, decide(r_, p_)[0])
    # as operacoes do perfil (memcpy, h2d, pedir, sync) e as copias do dispositivo mudam juntas em um lado so: REPROVA (nao SEM PROVA)
    for caso in CASOS_CONT:
        n_ = COP_CONT[caso] + 3
        g = {(caso, "paralelo", "dispositivo_copias"): n_, (caso, "paralelo", "memcpy_n"): n_, (caso, "paralelo", "h2d_n"): n_, (caso, "paralelo", "copia_pedacos_paralelo"): n_, (caso, "paralelo", "copia_divididos"): n_}
        assert cl(ger=g).startswith("REPROVA (contagens"), (caso, cl(ger=g))
        g2 = {(caso, "paralelo", "pedir_n"): CAMADAS * (TOKENS[caso] - 1) + 40, (caso, "paralelo", "sync_n"): CAMADAS * (TOKENS[caso] - 1) + 40}
        assert cl(ger=g2).startswith("SEM PROVA"), cl(ger=g2)   # pedir/sync diferentes de 40 por token: estrutura
    # bytes das contagens: a chave pedida tem de ter os bytes do dispositivo, a outra zero, e o dispositivo os do cache (cada campo, cada via, cada prompt, com os pedacos corretos): SEM PROVA
    for caso in CASOS_CONT:
        bb = COP_CONT[caso] * FATIA3 // 3
        for via in VIAS:
            outra = "paralelo" if via == "ref" else "ref"
            for campo, valor in ((f"copia_bytes_{via}", bb + 1), (f"copia_bytes_{outra}", 1), ("cache_bytes_transferidos", bb + 1)):
                m_ = cl(ger={(caso, via, campo): valor})
                assert m_.startswith("SEM PROVA (caminho") and "contagem de" in m_, (caso, via, campo, m_)
            for campo in ("copia_bytes_ref", "copia_bytes_paralelo", "cache_bytes_transferidos"):
                for ruim in ("NaN", "-1", "2.5"):
                    assert cl(ger={(caso, via, campo): ruim}).startswith("SEM PROVA"), (caso, via, campo, ruim)
                assert cl(sem=(f"g1_{caso}_{via}_{campo}",)).startswith("SEM PROVA"), (caso, via, campo)
    # REPROVA vence o SEM PROVA de caminho e de efeito
    assert cl(cam={(PEQ["p2"][3], "dispositivo_copias"): COPIAS["p2"] + 1}).startswith("REPROVA (contagens")
    r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(PEQ["p2"][3]) and x["campo"] == "cache_misses"]
    [x.update(valor="0") for x in r_ if x["pedido"] == str(PEQ["p2"][3]) and x["campo"] == "copia_divididos"]
    assert decide(r_, p_)[0].startswith("REPROVA (contagens"), decide(r_, p_)[0]
    # evidencia do caminho: contador errado em qualquer pedido = SEM PROVA (nao e corretude)
    g1p = PEQ["p2"][2]
    esp_p2 = (TOKENS["p2"] + 16) * CAMADAS
    cp = COPIAS["p2"]
    assert cl(cam={(g1p, "copia_divididos"): cp - 1}).startswith("SEM PROVA (caminho"), cl(cam={(g1p, "copia_divididos"): cp - 1})   # um pedaco nao foi dividido
    assert cl(cam={(g1p, "copia_divididos"): 0}).startswith("SEM PROVA (caminho")                                                 # o paralelo rodou em uma thread so
    assert cl(cam={(PEQ["p2"][0], "copia_divididos"): 1}).startswith("SEM PROVA (caminho")                                       # o ref dividiu
    assert cl(cam={(g1p, "copia_pedacos_paralelo"): cp - 1}).startswith("SEM PROVA (caminho")
    assert cl(cam={(g1p, "copia_pedacos_ref"): 1}).startswith("SEM PROVA (caminho")                                              # os dois caminhos tocados no mesmo pedido
    assert cl(cam={(PEQ["p4"][0], "copia_pedacos_paralelo"): 1, (PEQ["p4"][0], "copia_pedacos_ref"): COPIAS["p4"] - 1}).startswith("SEM PROVA (caminho")
    assert cl(cam={(g1p, "copia_bytes_paralelo"): 1}).startswith("SEM PROVA (caminho")
    assert cl(cam={(P3P, "copia_pedacos_paralelo"): 0, (P3P, "copia_pedacos_ref"): COPIAS["p3"]}).startswith("SEM PROVA (caminho")   # o pedido paralelo rodou o ref
    assert cl(cam={(g1p, "cache_bytes_transferidos"): 5}).startswith("SEM PROVA (caminho")                                       # bytes do dispositivo incoerentes com os do cache
    assert cl(cam={(g1p, "experts_chamadas_grade"): esp_p2 - 1}).startswith("SEM PROVA (caminho")
    assert cl(cam={(g1p, "experts_chamadas_ref"): 1}).startswith("SEM PROVA (caminho")
    assert cl(cam={(g1p, "rascunho_chamadas_fixo"): 1}).startswith("SEM PROVA (caminho")
    assert cl(cam={(g1p, "chamadas_esperadas"): 1}).startswith("SEM PROVA (caminho")
    # contagem de G1: pedacos e divididos por caminho
    for caso in CASOS_CONT:
        assert cl(ger={(caso, "paralelo", "copia_divididos"): 1}).startswith("SEM PROVA (caminho"), caso
        assert cl(ger={(caso, "paralelo", "copia_pedacos_paralelo"): COP_CONT[caso] - 1}).startswith("SEM PROVA (caminho"), caso
        assert cl(ger={(caso, "ref", "copia_divididos"): 1}).startswith("SEM PROVA (caminho"), caso
        assert cl(ger={(caso, "ref", "copia_pedacos_paralelo"): 1}).startswith("SEM PROVA (caminho"), caso
    # estrutura: contagem ausente, ilegivel, nao numerica, tokens errados, operacoes incoerentes com as copias, tempo nao positivo, fios, numero de contagens, chaves
    for caso in CASOS_CONT:
        for via in VIAS:
            for k in CAMPOS_CONT:
                assert cl(sem=(f"g1_{caso}_{via}_{k}",)).startswith("SEM PROVA"), (caso, via, k)
                assert cl(ger={(caso, via, k): "NaN"}).startswith("SEM PROVA"), (caso, via, k)
            assert cl(ger={(caso, via, "tokens"): TOKENS[caso]}).startswith("SEM PROVA")
            assert cl(ger={(caso, via, "pedir_ms_token"): 0}).startswith("SEM PROVA")
            assert cl(ger={(caso, via, "memcpy_ms_token"): -1}).startswith("SEM PROVA")
            assert cl(ger={(caso, via, "memcpy_n"): COP_CONT[caso] + 1}).startswith("SEM PROVA")
            assert cl(ger={(caso, via, "h2d_n"): COP_CONT[caso] - 1}).startswith("SEM PROVA")
            assert cl(ger={(caso, via, "dispositivo_copias"): 2.5}).startswith("SEM PROVA")
    assert FIOS == 3, "fios congelados em 3"
    assert cl(fios=4).startswith("SEM PROVA") and cl(fios=2).startswith("SEM PROVA") and cl(sem=("fios",)).startswith("SEM PROVA")
    assert cl(contagens=5).startswith("SEM PROVA") and cl(contagens=7).startswith("SEM PROVA") and cl(sem=("contagens",)).startswith("SEM PROVA")
    assert cl(chaves={"chave_densa": "v2a", "chave_experts": "v2a", "chave_agrupamento": "ref", "chave_rascunho": "ref"}).startswith("SEM PROVA")
    assert cl(chaves={"chave_densa": "v2a", "chave_experts": "v2a", "chave_agrupamento": "grade", "chave_rascunho": "fixo"}).startswith("SEM PROVA")
    assert cl(chaves={"chave_densa": "v1", "chave_experts": "v2a", "chave_agrupamento": "grade", "chave_rascunho": "ref"}).startswith("SEM PROVA")
    for k in ("chave_densa", "chave_experts", "chave_agrupamento", "chave_rascunho"):
        assert cl(sem=(k,)).startswith("SEM PROVA"), k
    # campos inteiros do pedido: ausente, NaN, negativo, fracionario = SEM PROVA
    for campo in CAMPOS_INTEIROS:
        for ruim in ("NaN", "-1", "1.5", "abc", ""):
            assert cl(nan_em={(g1p, campo): ruim}).startswith("SEM PROVA"), (campo, ruim)
    r_, p_ = sint(); r_ = [x for x in r_ if not (x["pedido"] == "5" and x["campo"] == "copia_divididos")]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    # celulas numericas: NaN, texto ou negativo em campo exigido = SEM PROVA (fecha, nunca vira SUCESSO nem REPROVA)
    for campo, ruim in (("cruzado_l2_max", "NaN"), ("cruzado_abs_max", "nan"), ("cruzado_abs_max", "inf"), ("cruzado_l2_max", "abc"), ("cruzado_l2_max", "-1e-7"), ("falhas", "NaN"), ("prefill_s", "NaN"),
                        ("prefill_resto_s", "NaN"), ("prefill_resto_s", "0"), ("prefill_resto_s", "-1"), ("decode_mediana_ms", "NaN")):
        assert cl(nan_em={(g1p, campo): ruim}).startswith("SEM PROVA"), (campo, ruim, cl(nan_em={(g1p, campo): ruim}))
    r_, p_ = sint(); [x.update(margem="NaN") for x in p_ if x["pedido"] == "5" and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    # limites do teste, roteiro, passos, mediana, ids: SEM PROVA
    assert cl(lims=("2e-6", "2.8371810914e-5")).startswith("SUCESSO")
    assert cl(lims=("2e-6", "2.837181e-5")).startswith("SEM PROVA")
    assert cl(lims=("2.000000e-6", "2.8371810914e-5")).startswith("SUCESSO")
    assert cl(lims=(CRUZ_L2 * 2, CRUZ_ABS)).startswith("SEM PROVA")
    r, p = sint(); p = [x for x in p if not (x["pedido"] == "3" and x["passo"] == "7")]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); r = [x for x in r if x["pedido"] != "21"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(via="paralelo") for x in r if x["pedido"] == "1"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(ms="99.0") for x in p if x["pedido"] == "3" and x["passo"] != "0"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(id="1") for x in p if x["pedido"] == "3" and x["passo"] == "4"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(caso="p4") for x in r if x["pedido"] == "1"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); r.append(dict(r[0])); assert decide(r, p)[0].startswith("SEM PROVA")   # campo repetido
    # dominio e unicidade (rodada 3): cada reproducao tem de dar SEM PROVA em decide E em decide_com_validade (VALIDA, rc 0, VALIDO, hashes coerentes), e a amostra valida segue SUCESSO
    VAL = "B-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=hr\npassos_sha256=hp\nFIM-VALIDADE\n"

    def sem_prova_dos_dois(r, p, rotulo, antes_c1=False):
        a = decide(r, p)[0]
        b = decide_com_validade(r, p, VAL, "hr", "hp")[0]
        assert a.startswith("SEM PROVA") and b.startswith("SEM PROVA"), (rotulo, a, b)
    r, p = sint(); assert decide_com_validade(r, p, VAL, "hr", "hp")[0].startswith("SUCESSO")
    r, p = sint(); [x.update(ms="-1") for x in p if x["pedido"] == "3" and x["passo"] == "1"]; sem_prova_dos_dois(r, p, "ms negativo num passo (mediana intacta)")
    r, p = sint(); [x.update(ms="NaN") for x in p if x["pedido"] == "3" and x["passo"] == "1"]; sem_prova_dos_dois(r, p, "ms NaN")
    r, p = sint(); [x.update(margem="-1") for x in p if x["pedido"] == "3" and x["passo"] == "1"]; sem_prova_dos_dois(r, p, "margem negativa")
    for ruim in ("-1", "1.5", "NaN", "abc"):
        r, p = sint(); [x.update(valor=ruim) for x in r if x["pedido"] == "0" and x["campo"] == "vram_pico_processo"]; sem_prova_dos_dois(r, p, f"vram_pico_processo {ruim}")
    # ---- AUDITORIA DE DOMINIO: TODA celula numerica das tabelas, campo a campo, com o dominio exigido; cada valor fora do dominio => SEM PROVA de estrutura em decide e em
    # decide_com_validade, sozinho e combinado com C1 falhando em outro pedido (a estrutura vence a corretude). Valores invalidos injetados: -1, 0.5, NaN, inf, texto, vazio, 1e3, 5.0.
    RUINS_INT = ("-1", "0.5", "NaN", "inf", "x", "", "1e3", "5.0", "+1")        # dominio: inteiro >= 0 escrito so com digitos
    RUINS_FIN0 = ("-1", "NaN", "inf", "-inf", "x", "")                          # dominio: finito >= 0
    RUINS_POS = ("-1", "0", "NaN", "inf", "x", "")                              # dominio: finito > 0
    RUINS_EXATO = ("-1", "0.5", "NaN", "inf", "x", "", "1e3")                   # dominio: igual a um valor congelado
    DOMINIO_PEDIDO = {   # campo do resumo por pedido -> valores fora do dominio
        "falhas": RUINS_INT, "decode_passos": RUINS_EXATO, "prefill_tokens": RUINS_EXATO, "decode_mediana_ms": RUINS_POS, "prefill_s": RUINS_POS, "prefill_resto_s": RUINS_POS,
        "cruzado_l2_max": RUINS_FIN0, "cruzado_abs_max": RUINS_FIN0, "div_passo": ("-1", "0.5", "NaN", "inf", "x", "", "5.0"), "div_gap": RUINS_FIN0,
        "ids_gerados": ("-1,2", "x", "1.5", "", "1e1"), "igual_ref_bit_a_bit": ("1", "True", "NaN", "x", ""),
    }
    for c_ in CAMPOS_INTEIROS:
        DOMINIO_PEDIDO[c_] = RUINS_INT
    DOMINIO_PASSOS = {"ms": RUINS_FIN0, "margem": RUINS_FIN0, "id": ("-1", "0.5", "NaN", "inf", "x", "", "1e1"), "passo": ("-1", "0.5", "NaN", "x", "")}
    DOMINIO_GERAL = {"vram_pico_processo": RUINS_INT, "vram_teto_nominal": RUINS_EXATO, "fios": RUINS_EXATO, "contagens": RUINS_EXATO}
    for caso_ in CASOS_CONT:
        for via_ in VIAS:
            for k_ in CAMPOS_CONT:
                DOMINIO_GERAL[f"g1_{caso_}_{via_}_{k_}"] = RUINS_INT if k_ in CAMPOS_CONT_INT else (RUINS_POS if k_ in ("prefill_parede_s", "pedir_ms_token", "memcpy_ms_token") else RUINS_FIN0)
    n_auditadas = 0
    ALVOS = (PEQ["p2"][0], PEQ["p2"][3], PEQ["p4"][2], P3R, P3P)       # ref e paralelo de prompts diferentes (inclui o ref de referencia e o p3)

    def exige_sem_prova(r_, p_, rotulo):
        a = decide(r_, p_)[0]
        b = decide_com_validade(r_, p_, VAL, "hr", "hp")[0]
        assert a.startswith("SEM PROVA") and b.startswith("SEM PROVA"), (rotulo, a, b)
    for campo, ruins in DOMINIO_PEDIDO.items():
        for i in ALVOS:
            for ruim in ruins:
                r_, p_ = sint(); [x.update(valor=ruim) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
                exige_sem_prova(r_, p_, f"pedido {i} {campo}={ruim!r}")
                # combinado com C1 falhando em outro pedido: a estrutura vem primeiro
                outro = PEQ["p2"][1] if i != PEQ["p2"][1] else PEQ["p2"][0]
                r_, p_ = sint(falhas={outro: 1}); [x.update(valor=ruim) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
                exige_sem_prova(r_, p_, f"pedido {i} {campo}={ruim!r} com C1 falhando")
                n_auditadas += 1
    for campo, ruins in DOMINIO_PASSOS.items():
        for i in ALVOS:
            for passo in ("0", "1", "2"):
                if campo == "passo" and passo != "1":
                    continue
                for ruim in ruins:
                    if campo == "ms" and passo == "0" and ruim in ("n/d",):
                        continue
                    r_, p_ = sint(); [x.update(**{campo: ruim}) for x in p_ if x["pedido"] == str(i) and x["passo"] == passo]
                    exige_sem_prova(r_, p_, f"passos pedido {i} passo {passo} {campo}={ruim!r}")
                    n_auditadas += 1
    for campo, ruins in DOMINIO_GERAL.items():
        for ruim in ruins:
            r_, p_ = sint(); [x.update(valor=ruim) for x in r_ if x["pedido"] == "0" and x["campo"] == campo]
            exige_sem_prova(r_, p_, f"geral {campo}={ruim!r}")
            n_auditadas += 1
    # os casos pedidos pela revisao 277, sozinhos e com C1 falhando: gap negativo (passo livre, desvio que C3 aceitaria) e falhas fracionarias
    gq_ = PEQ["p2"][3]
    r_, p_ = sint(divs={gq_: {9: 999}}); [x.update(valor="-1e-9") for x in r_ if x["pedido"] == str(gq_) and x["campo"] == "div_gap"]; exige_sem_prova(r_, p_, "div_gap negativo")
    r_, p_ = sint(divs={gq_: {9: 999}}, falhas={PEQ["p2"][0]: 3}); [x.update(valor="-5") for x in r_ if x["pedido"] == str(gq_) and x["campo"] == "div_gap"]; exige_sem_prova(r_, p_, "div_gap negativo com C1")
    r_, p_ = sint(); [x.update(valor="0.5") for x in r_ if x["pedido"] == str(PEQ["p2"][0]) and x["campo"] == "falhas"]; exige_sem_prova(r_, p_, "falhas 0.5")
    r_, p_ = sint(falhas={PEQ["p4"][0]: 2}); [x.update(valor="0.5") for x in r_ if x["pedido"] == str(PEQ["p2"][0]) and x["campo"] == "falhas"]; exige_sem_prova(r_, p_, "falhas 0.5 com C1 em outro")
    # falhas inteiras validas: 0 passa (SUCESSO) e positivo e REPROVA
    assert cl().startswith("SUCESSO") and cl(falhas={PEQ["p2"][0]: 1}).startswith("REPROVA") and cl(falhas={PEQ["p3"][0] if "p3" in PEQ else P3P: 12}).startswith("REPROVA")
    # campos continuos validos (cruzado, gap) nao viram SEM PROVA: 0 e 0.5 sao numeros validos (acima do limite = REPROVA de corretude)
    assert cl(cruz={gq_: (0.0, 0.0)}).startswith("SUCESSO") and cl(cruz={gq_: (0.5, 0.5)}).startswith("REPROVA")
    assert n_auditadas > 2000, n_auditadas
    # ---- VARREDURA CONTRA TODA EXCECAO: remover CADA campo (de um pedido e de todos), CADA campo geral/contagem e CADA coluna de passos e do resumo => SEM PROVA, sem excecao nem
    # nos nucleos sem envoltorio (decide_interno, decide_com_validade_interno), tambem com C1 falhando em outro pedido; mais tabelas vazias.
    n_sem_excecao = [0]

    def exige_sem_excecao(r_, p_, rotulo):
        try:
            a = decide_interno(r_, p_)[0]
            b = decide_com_validade_interno(r_, p_, VAL, "hr", "hp")[0]
        except Exception as e:
            raise AssertionError(f"{rotulo}: excecao no nucleo: {type(e).__name__}: {e}")
        assert a.startswith("SEM PROVA") and b.startswith("SEM PROVA"), (rotulo, a, b)
        assert decide(r_, p_)[0].startswith("SEM PROVA") and decide_com_validade(r_, p_, VAL, "hr", "hp")[0].startswith("SEM PROVA"), rotulo
        n_sem_excecao[0] += 1
    r0_, p0_ = sint()
    campos_ped_ = sorted({x["campo"] for x in r0_ if x["pedido"] != "0"})
    campos_ger_ = sorted({x["campo"] for x in r0_ if x["pedido"] == "0"})
    GERAL_INFORMATIVO = {c_ for c_ in campos_ger_ if c_ not in ("ref_ids_iguais", "vram_pico_processo", "vram_teto_nominal", "fios", "contagens", "lim_cruzado_l2", "lim_cruzado_abs") and not c_.startswith(("g1_", "chave_"))}
    assert "igual_ref_bit_a_bit" in campos_ped_ and "igual_ref_bit_a_bit" in CAMPOS_PEDIDO and len(campos_ger_) > 40
    for falhando in (None, PEQ["p2"][1]):
        kw_ = {} if falhando is None else {"falhas": {falhando: 1}}
        for campo in campos_ped_:
            for i in ALVOS + (None,):         # None = removido de todos os pedidos
                if falhando is not None and i == falhando:
                    continue
                r_, p_ = sint(**kw_); r_ = [x for x in r_ if not (x["campo"] == campo and x["pedido"] != "0" and (i is None or x["pedido"] == str(i)))]
                exige_sem_excecao(r_, p_, f"sem {campo} em {i}")
        for campo in campos_ger_:
            r_, p_ = sint(**kw_); r_ = [x for x in r_ if not (x["pedido"] == "0" and x["campo"] == campo)]
            if campo in GERAL_INFORMATIVO:     # relatados pelo teste mas sem papel na decisao: a falta nao pode gerar excecao, e a decisao nao muda
                decide_interno(r_, p_); decide_com_validade_interno(r_, p_, VAL, "hr", "hp")
                assert decide(r_, p_)[0] == decide(*sint(**kw_))[0], campo
                n_sem_excecao[0] += 1
            else:
                exige_sem_excecao(r_, p_, f"geral sem {campo}")
        for col in COLS_PASSOS:
            for i in ALVOS + (None,):
                for uma in (True, False):
                    if falhando is not None and i == falhando:
                        continue
                    r_, p_ = sint(**kw_); alvo_ = [x for x in p_ if i is None or x["pedido"] == str(i)]
                    for x in (alvo_[:1] if uma else alvo_):
                        del x[col]
                    exige_sem_excecao(r_, p_, f"passos sem a coluna {col} (pedido {i}, uma={uma})")
        for col in COLS_RESUMO:
            for i in (None, "0", "3"):
                r_, p_ = sint(**kw_); alvo_ = [x for x in r_ if i is None or x["pedido"] == i]
                for x in alvo_[:1] if i is not None else alvo_:
                    del x[col]
                exige_sem_excecao(r_, p_, f"resumo sem a coluna {col} (pedido {i})")
        r_, p_ = sint(**kw_); exige_sem_excecao(r_, [], "passos vazios")
        r_, p_ = sint(**kw_); exige_sem_excecao([], p_, "resumo vazio")
        r_, p_ = sint(**kw_); exige_sem_excecao([], [], "tudo vazio")
    assert n_sem_excecao[0] > 800, n_sem_excecao[0]
    # campos desconhecidos a mais (geral e por pedido) sao ignorados sem excecao
    r_, p_ = sint(); r_ = r_ + [{"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": "campo_novo", "valor": "7"}, {"pedido": "3", "caso": r_[0]["caso"] if False else [x for x in r_ if x["pedido"] == "3"][0]["caso"], "via": [x for x in r_ if x["pedido"] == "3"][0]["via"], "descartado": [x for x in r_ if x["pedido"] == "3"][0]["descartado"], "campo": "campo_novo", "valor": "7"}]
    assert decide(r_, p_)[0].startswith("SUCESSO")
    # envoltorio de seguranca: uma excecao interna INESPERADA (forcada trocando funcoes do modulo) vira SEM PROVA 'erro interno do analisador', nunca excecao nem decisao
    _gl = globals()
    for nome_ in ("valida_estrutura", "corretude", "contagens_iguais", "caminho_ok"):
        orig_ = _gl[nome_]
        def explode(*a, **kw):
            raise RuntimeError("falha forcada pelo autoteste")
        _gl[nome_] = explode
        try:
            r_, p_ = sint()
            a_ = decide(r_, p_)[0]
            b_ = decide_com_validade(r_, p_, VAL, "hr", "hp")[0]
        finally:
            _gl[nome_] = orig_
        assert a_.startswith("SEM PROVA (erro interno do analisador") and b_.startswith("SEM PROVA (erro interno do analisador"), (nome_, a_, b_)
    orig_ = _gl["le_validade"]
    def explode_v(*a, **kw):
        raise RuntimeError("falha forcada na leitura da validade")
    _gl["le_validade"] = explode_v
    try:
        r_, p_ = sint(); b_ = decide_com_validade(r_, p_, VAL, "hr", "hp")[0]
    finally:
        _gl["le_validade"] = orig_
    assert b_.startswith("SEM PROVA (erro interno do analisador"), b_
    r_, p_ = sint(); assert decide(r_, p_)[0].startswith("SUCESSO")   # restaurado
    # o n/d intencional do passo 0 segue valendo
    r, p = sint(); assert any(x["passo"] == "0" for x in p); [x.update(ms="n/d") for x in p if x["passo"] == "0"]; assert decide(r, p)[0].startswith("SUCESSO"), decide(r, p)[0]
    # campo geral repetido (valores iguais ou diferentes, nas duas ordens)
    for campo, outro in (("vram_pico_processo", str(TETO_NOMINAL + 1)), ("vram_pico_processo", None), ("fios", "9"), ("chave_densa", "v2a")):
        r, p = sint(); orig = [x for x in r if x["pedido"] == "0" and x["campo"] == campo][0]
        dup = dict(orig); dup["valor"] = outro if outro is not None else orig["valor"]
        i0 = r.index(orig)
        r1 = r[:i0] + [dup] + r[i0:]; sem_prova_dos_dois(r1, p, f"{campo} duplicado antes")
        r2 = r[:i0 + 1] + [dup] + r[i0 + 1:]; sem_prova_dos_dois(r2, p, f"{campo} duplicado depois")
    # estrutura vem antes de C1 e de VRAM: pico duplicado com C1 falhando continua SEM PROVA, nao REPROVA
    r, p = sint(falhas={PEQ["p2"][0]: 1}); orig = [x for x in r if x["pedido"] == "0" and x["campo"] == "vram_pico_processo"][0]
    r1 = r + [dict(orig, valor=str(TETO_NOMINAL + 1))]; sem_prova_dos_dois(r1, p, "pico duplicado com C1 falhando")
    r, p = sint(falhas={PEQ["p2"][0]: 1}); [x.update(ms="-1") for x in p if x["pedido"] == "3" and x["passo"] == "1"]; sem_prova_dos_dois(r, p, "ms negativo com C1 falhando")
    # pedidos a mais, ausentes ou zero na tabela de passos
    for extra in (0, 999, 22):
        r, p = sint(); novo = dict([x for x in p if x["pedido"] == "1"][0]); novo["pedido"] = str(extra); sem_prova_dos_dois(r, p + [novo], f"passos com pedido extra {extra}")
    r, p = sint(falhas={PEQ["p2"][0]: 1}); novo = dict([x for x in p if x["pedido"] == "1"][0]); novo["pedido"] = "999"; sem_prova_dos_dois(r, p + [novo], "pedido extra com C1 falhando")
    r, p = sint(); r = [x for x in r if not (x["pedido"] == "3" and x["campo"] == "decode_mediana_ms")]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(valor="n/d") for x in r if x["pedido"] == "3" and x["campo"] == "decode_mediana_ms"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(valor=f"{float(x['valor']) * 1.02:.4f}") for x in r if x["pedido"] == "5" and x["campo"] == "decode_mediana_ms"]; assert "mediana" in decide(r, p)[0], decide(r, p)[0]   # mediana do resumo 2% acima da dos passos
    r, p = sint(); [x.update(valor="40") for x in r if x["pedido"] == "1" and x["campo"] == "prefill_tokens"]; assert decide(r, p)[0].startswith("SEM PROVA")
    # CLI: tabelas ausentes ou ilegiveis = SEM PROVA, sem traceback
    import tempfile, io, contextlib
    # pastas temporarias SEMPRE em <repositorio>/tmp (derivado do caminho deste script), nunca no /tmp (RAM), qualquer que seja o TMPDIR herdado
    dir_tmp = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tmp")
    os.makedirs(dir_tmp, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dir_tmp) as td:
        assert os.path.realpath(td).startswith(os.path.realpath(dir_tmp) + os.sep), td   # nunca no /tmp do sistema
        def cli(pref):
            b = io.StringIO()
            with contextlib.redirect_stdout(b):
                rc = executa(pref)
            return rc, b.getvalue()
        pref = os.path.join(td, "b")
        rc, o = cli(pref); assert rc == 0 and o.startswith("DECISAO: SEM PROVA"), o
        open(pref + ".resumo.tsv", "w").write("pedido\tcaso\tvia\tdescartado\tcampo\tvalor\n")
        rc, o = cli(pref); assert rc == 0 and o.startswith("DECISAO: SEM PROVA"), o
        open(pref + ".passos.tsv", "w").write("lixo\n")
        rc, o = cli(pref); assert o.startswith("DECISAO: SEM PROVA"), o
        os.remove(pref + ".passos.tsv"); os.mkdir(pref + ".passos.tsv")
        rc, o = cli(pref); assert o.startswith("DECISAO: SEM PROVA"), o
    # linhas TSV curtas ou com colunas a mais: ValueError na leitura; direto em decide() = SEM PROVA (nunca excecao)
    with tempfile.TemporaryDirectory(dir=dir_tmp) as td:
        assert os.path.realpath(td).startswith(os.path.realpath(dir_tmp) + os.sep), td   # nunca no /tmp do sistema
        def cli2(pref, f=None):
            b = io.StringIO()
            with contextlib.redirect_stdout(b):
                (f or executa)(pref)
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
            open(os.path.join(td, "validade-b.txt"), "w").write(f"B-VALIDADE v1\nestado={est}\nrc={rc}\nveredito={ver}\nresumo_sha256={hs[0]}\npassos_sha256={hs[1]}\nFIM-VALIDADE\n")
        pref, hs = tsv(rs, ps_); validade(hs, "VALIDA", 0, "VALIDO")
        assert "DECISAO: SUCESSO" in cli2(pref), cli2(pref)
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
        pref, hs = tsv([x for x in rs if not (x["pedido"] == "3" and x["campo"] == "ids_gerados")], ps_, extra_r=[["3", "p2", "ref", "0", "ids_gerados"]])
        validade(hs, "VALIDA", 0, "VALIDO")
        assert cli2(pref).startswith("DECISAO: SEM PROVA (tabela ilegivel"), cli2(pref)
        # CLI com tabelas e hashes correspondentes: campo ausente de um pedido (o do relato `igual_ref_bit_a_bit` e os demais) = SEM PROVA, nunca traceback
        for campo in ("igual_ref_bit_a_bit", "falhas", "div_gap", "ids_gerados", "cache_hits", "vram_pico_processo", "g1_p2_ref_copia_bytes_ref"):
            for pedido_ in ("3", "0"):
                if (campo.startswith("g1_") or campo.startswith("vram")) != (pedido_ == "0"):
                    continue
                pref, hs = tsv([x for x in rs if not (x["campo"] == campo and x["pedido"] == pedido_)], ps_); validade(hs, "VALIDA", 0, "VALIDO")
                o = cli2(pref)
                assert o.startswith("DECISAO: SEM PROVA") and "Traceback" not in o and "SUCESSO" not in o, (campo, o)
        # E/S e decodificacao do ponto de entrada: validade com byte invalido, validade/tabelas como diretorio, tabelas com byte invalido ou NUL, sem permissao, arquivos vazios
        pref, hs = tsv(rs, ps_); validade(hs, "VALIDA", 0, "VALIDO")
        vpath = os.path.join(td, "validade-b.txt")
        open(vpath, "wb").write(b"B-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\n\xff\xfe\nFIM-VALIDADE\n")
        for fn in (executa, executa_interno):    # a camada interna tambem tem de sobreviver sozinha (o envoltorio externo nao pode mascarar um tratamento removido)
            o = cli2(pref, fn); assert o.startswith("DECISAO: SEM PROVA (evidencia de validade") and "Traceback" not in o, o
        os.remove(vpath); os.mkdir(vpath)
        for fn in (executa, executa_interno):
            o = cli2(pref, fn); assert o.startswith("DECISAO: SEM PROVA (evidencia de validade") and "Traceback" not in o, o
        os.rmdir(vpath); validade(hs, "VALIDA", 0, "VALIDO")
        for suf in (".resumo.tsv", ".passos.tsv"):
            orig_b = open(pref + suf, "rb").read()
            for nome_, conteudo in (("byte invalido", orig_b + b"\xff\xfe\n"), ("NUL", orig_b + b"\x00\n"), ("vazio", b"")):
                open(pref + suf, "wb").write(conteudo)
                hs2 = [hashlib.sha256(open(pref + s_, "rb").read()).hexdigest() for s_ in (".resumo.tsv", ".passos.tsv")]
                validade(hs2, "VALIDA", 0, "VALIDO")
                validade(hs2, "INVALIDA", 3, "REPROVA")
                for fn in (executa, executa_interno):
                    o = cli2(pref, fn); assert o.startswith("DECISAO: REPROVA (veredito do teste na janela") and "Traceback" not in o, (suf, nome_, o)
                validade(hs2, "VALIDA", 0, "VALIDO")
                for fn in (executa, executa_interno):
                    o = cli2(pref, fn); assert o.startswith("DECISAO: SEM PROVA") and "Traceback" not in o and "SUCESSO" not in o, (suf, nome_, o)
            os.remove(pref + suf); os.mkdir(pref + suf)
            for fn in (executa, executa_interno):
                o = cli2(pref, fn); assert o.startswith("DECISAO: SEM PROVA") and "Traceback" not in o, (suf, "diretorio", o)
            os.rmdir(pref + suf); open(pref + suf, "wb").write(orig_b)
            os.chmod(pref + suf, 0)
            if not os.access(pref + suf, os.R_OK):      # sem permissao de leitura (nao vale se o autoteste roda como root)
                o = cli2(pref); assert o.startswith("DECISAO: SEM PROVA") and "Traceback" not in o, (suf, "sem permissao", o)
            os.chmod(pref + suf, 0o644)
        pref, hs = tsv(rs, ps_); validade(hs, "VALIDA", 0, "VALIDO")
        assert "DECISAO: SUCESSO" in cli2(pref), cli2(pref)     # restaurado
        # excecao de E/S inesperada dentro do nucleo da CLI (open trocado): SEM PROVA, sem traceback
        import builtins
        _open_ = builtins.open
        def open_quebrado(f, *a, **kw):
            if str(f).endswith("validade-b.txt"):
                raise RuntimeError("E/S forcada")
            return _open_(f, *a, **kw)
        builtins.open = open_quebrado
        try:
            o = cli2(pref)
        finally:
            builtins.open = _open_
        assert o.startswith("DECISAO: SEM PROVA (erro interno do analisador") and "Traceback" not in o, o
        # excecao dentro de relatorio, pela camada interna (sem o envoltorio externo)
        _rel_ = globals()["relatorio"]
        def rel_quebrado(*a, **kw):
            raise RuntimeError("relatorio forcado")
        globals()["relatorio"] = rel_quebrado
        try:
            o = cli2(pref, executa_interno)
        finally:
            globals()["relatorio"] = _rel_
        assert o.startswith("DECISAO: SEM PROVA (erro interno do analisador") and "Traceback" not in o, o
        # excecao interna no CLI (funcao do modulo trocada): saida SEM PROVA, sem traceback
        pref, hs = tsv(rs, ps_); validade(hs, "VALIDA", 0, "VALIDO")
        _orig_ = globals()["valida_estrutura"]
        globals()["valida_estrutura"] = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("forcada"))
        try:
            o = cli2(pref)
        finally:
            globals()["valida_estrutura"] = _orig_
        assert o.startswith("DECISAO: SEM PROVA (erro interno do analisador") and "Traceback" not in o, o
        _orig2_ = globals()["relatorio"]
        globals()["relatorio"] = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("forcada no relatorio"))
        try:
            o = cli2(pref)
        finally:
            globals()["relatorio"] = _orig2_
        assert o.startswith("DECISAO: SEM PROVA (erro interno do analisador") and "Traceback" not in o, o
        pref, hs = tsv(rs, ps_, extra_r=[["1"]]); validade(["0", "0"], "INVALIDA", 3, "REPROVA")
        assert cli2(pref).startswith("DECISAO: SEM PROVA (as tabelas lidas nao sao as da execucao validada"), cli2(pref)
        os.remove(os.path.join(td, "validade-b.txt"))
        assert cli2(pref).startswith("DECISAO: SEM PROVA"), cli2(pref)
    # entradas diretas de decide(): valores ausentes (None) ou colunas a mais = SEM PROVA, sem excecao
    r_, p_ = sint(); [x.update(valor=None) for x in r_ if x["pedido"] == "3" and x["campo"] == "ids_gerados"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(passo=None) for x in p_ if x["pedido"] == "1" and x["passo"] == "0"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); r_[0][None] = ["sobra"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); del r_[0]["valor"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); p_[0][None] = ["sobra"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); r_[0]["extra"] = "x"; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); p_[0]["extra"] = "x"; assert decide(r_, p_)[0].startswith("SEM PROVA")
    # validade da janela: so a valida e coerente decide; REPROVA do teste vira REPROVA; o resto e SEM PROVA
    r, p = sint()
    okv = "B-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nextra=FALHOU\nFIM-VALIDADE\n"
    assert decide_com_validade(r, p, okv, "a", "b")[0].startswith("SUCESSO")
    assert decide_com_validade(r, p, okv, "x", "b")[0].startswith("SEM PROVA")
    assert decide_com_validade(r, p, okv, "a", "x")[0].startswith("SEM PROVA")
    rep = "B-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=REPROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n"
    assert decide_com_validade(r, p, rep, "a", "b")[0].startswith("REPROVA")
    ruins = ["B-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=SEM PROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "B-VALIDADE v1\nestado=INVALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "B-VALIDADE v1\nestado=VALIDA\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "B-VALIDADE v1\nestado=VALIDA\nrc=0\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "B-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "B-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=SEM PROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "B-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\nFIM-VALIDADE\n",
             "B-VALIDADE v1\nestado=VALIDA\nrc=0\n", "", None, "A-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n"]
    for t in ruins:
        assert decide_com_validade(r, p, t, "a", "b")[0].startswith("SEM PROVA"), t
    print("autoteste ok")


def executa_interno(pref):
    """CLI: le as duas tabelas (e a validade ao lado), calcula os hashes e imprime a decisao. Tabela ausente ou ilegivel = SEM PROVA, sem traceback."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-b.txt")) as f:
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
