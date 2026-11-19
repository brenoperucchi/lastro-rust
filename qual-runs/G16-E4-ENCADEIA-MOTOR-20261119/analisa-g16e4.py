#!/usr/bin/env python3
"""G16 etapa 4 (H1 no motor, chave LASTRO_ENCADEIA): aplica a regra CONGELADA (CRITERIO.md, secao 3) as tabelas do teste g16e4_integra (dois bracos na mesma execucao: ref e encadeia;
4 prompts; prefill e decode; mais a contagem de operacoes de GPU por token de decode do p2 do braco ref, o CONTROLE). Derivado de analisa-ab.py (AB-JUNTAS-20261118). Uso:
  analisa-g16e4.py <prefixo>      (le <prefixo>.resumo.tsv e <prefixo>.passos.tsv e, na MESMA pasta, validade-g16e4.txt escrito pelo roteiro no fim da janela;
                                   so decide se a validade da mesma execucao for coerente e os hashes das duas tabelas baterem)
  analisa-g16e4.py validade <arquivo>   (confere que o arquivo tem o formato do produtor real: usado por test-janela-g16e4.sh contra a validade que a janela de verdade escreve)
  analisa-g16e4.py autoteste
Nenhuma constante da regra vem do dado: os limites do teste (lim_cruzado_*) sao conferidos contra as constantes abaixo. Falha FECHADA: tabela ausente, ilegivel, com celula nao
numerica, NaN ou fora do roteiro e SEM PROVA, nunca SUCESSO. Qualquer excecao inesperada vira SEM PROVA."""
import sys, csv, os, re, hashlib, statistics

BRACOS = ("ref", "encadeia")
CASOS = [("p2", 16), ("p4", 16), ("p1", 16), ("p3", 4)]          # (prompt, passos de decode), na ordem do roteiro
TOKENS = {"p2": 53, "p4": 37, "p1": 5, "p3": 2217}               # tokens de prompt (dumps do G-1); o teste grava prefill_tokens e o analisador confere
PEQUENOS = ("p2", "p4", "p1")                                    # entram na decisao de decode (piso por prompt)
GANHO_PROMPTS = ("p2", "p4")                                     # o ganho de 1,15 vale em CADA um destes
PREFILL_PEQ = ("p2", "p4")                                       # entram na decisao de prefill dos pequenos (o p1 tem 4 tokens depois do primeiro: so ruido)
CAMADAS = 40
ATENCAO = 10
FIOS = 3
SEQ_PEQUENO = [("ref", 1), ("encadeia", 1), ("ref", 0), ("encadeia", 0), ("encadeia", 0), ("ref", 0)]   # (braco, descartado)
SEQ_P3 = [("ref", 1), ("encadeia", 0), ("ref", 0)]
ROTEIRO = []
for _c, _d in CASOS:
    for _v, _x in (SEQ_P3 if _c == "p3" else SEQ_PEQUENO):
        ROTEIRO.append((_c, _v, _x))                              # (caso, braco, descartado) do pedido 1 a 21
OPS = ("kernel", "aloca", "sobe", "baixa", "sync")
OPS_TOKENS = 16
# --- limites da decisao (CRITERIO.md 3, congelados antes dos dados) ---
GANHO_MIN = 1.15          # decode ref/encadeia (media das duas medidas) >= 1,15 em CADA UM de p2 e p4 (meta do plano, secao 6)
PISO_PROMPT = 1.05        # decode por prompt (p2, p4, p1), ref/encadeia < 1,05 em qualquer um = REPROVA
PREFILL_MIN = 0.95        # prefill_resto ref/encadeia (p2+p4 somados; p3 sozinho) < 0,95 = REPROVA
DISP = 0.05               # as duas medidas de um braco em um mesmo prompt pequeno diferem entre si ate 5% da media (5,0% passa); senao SEM PROVA (janela invalida)
TETO_NOMINAL = 12 * 1024 ** 3     # 12.884.901.888 B = 12,885 GB, o teto do PLANO.md da G16 (secao 5): reprova se o pico passar
CRUZ_L2 = 2.0e-6          # limite cruzado do harness (so relato; a regra e bit a bit)
CRUZ_ABS = 2.8371810914e-05
ESPERAS_REF_MODELO, ESPERAS_ON_MODELO = 1447, 363                # encadeia::esperas_decode(40 camadas, 10 de atencao) (relato; conferido contra o teste)
CAMPOS_INTEIROS = ("dispositivo_copias", "dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos", "cache_bytes_transferidos",
                   "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref", "copia_bytes_paralelo", "copia_divididos",
                   "rascunho_chamadas_ref", "rascunho_chamadas_fixo", "experts_chamadas_ref", "experts_chamadas_grade", "chamadas_esperadas",
                   "encadeia_passos_ref", "encadeia_passos_on", "encadeia_passos_esperados")
CAMPOS_PEDIDO = ("decode_mediana_ms", "decode_passos", "prefill_tokens", "prefill_s", "prefill_resto_s", "ids_gerados", "logits_hash", "cruzado_l2_max", "cruzado_abs_max", "falhas",
                 "div_passo", "div_gap", "igual_ref_bit_a_bit") + CAMPOS_INTEIROS
# o que a unidade promete IGUAL entre os dois bracos, nos pedidos MEDIDOS de cada prompt (mesmos bytes copiados, mesmas copias, mesmos acertos e faltas)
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


def hash16(x):
    return x if isinstance(x, str) and re.fullmatch(r"[0-9a-f]{16}", x) else None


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


def ops_ref(geral):
    """As cinco contagens de operacoes de GPU do controle ref (p2, 16 passos de decode) como inteiros, ou None se alguma falta ou e invalida."""
    out = {}
    for op in OPS:
        v = inteiro(geral.get(f"ops_ref_{op}"))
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
        if hash16(d["logits_hash"]) is None:
            return f"pedido {i}: logits_hash nao e 16 digitos hexadecimais minusculos ({d['logits_hash']!r})"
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
    if geral.get("ref_ids_iguais") not in ("true", "false") or geral.get("ref_hashes_iguais") not in ("true", "false"):
        return "ref_ids_iguais ou ref_hashes_iguais ausente ou fora de true e false"
    if inteiro(geral.get("fios")) != FIOS:
        return "fios do teste diferentes do congelado"
    if inteiro(geral.get("pedidos")) != len(ROTEIRO):
        return "numero de pedidos do teste diferente do congelado"
    if inteiro(geral.get("ops_tokens")) != OPS_TOKENS:
        return "ops_tokens diferente do congelado"
    if (inteiro(geral.get("encadeia_esperas_ref_modelo")), inteiro(geral.get("encadeia_esperas_on_modelo"))) != (ESPERAS_REF_MODELO, ESPERAS_ON_MODELO):
        return "o modelo de esperas por token do teste (encadeia_esperas_*_modelo) difere do congelado"
    o = ops_ref(geral)
    if o is None:
        return "contagem de operacoes do controle ref ausente, ilegivel ou invalida"
    if o["kernel"] <= 0:
        return "contagem de operacoes do controle ref sem kernels"
    return None


def pedidos_do_caso(caso):
    return [i for i, (c, _, _) in enumerate(ROTEIRO, start=1) if c == caso]


def medidos(pedidos, caso, via):
    return [i for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == via and pedidos[i]["_desc"] == 0]


def ids_de(ps, i):
    return [i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])]


def corretude(pedidos, ps):
    """(ok, motivos). C1: falhas contra o dump (limite D da G4d2, sem ampliacao) em TODO pedido de TODO braco e prompt. C2 (bit a bit): em TODO pedido do braco encadeia, os ids e o hash de TODOS os
    logits sao IGUAIS aos do primeiro pedido (ref descartado) do MESMO prompt, recalculado das tabelas (nao so o campo igual_ref_bit_a_bit); o campo do teste tem de concordar."""
    motivos = []
    for caso, _ in CASOS:
        ids_pedidos = pedidos_do_caso(caso)
        ref_ids, ref_hash = ids_de(ps, ids_pedidos[0]), pedidos[ids_pedidos[0]]["logits_hash"]
        for i in ids_pedidos:
            d = pedidos[i]
            if num(d["falhas"]) != 0:
                motivos.append(f"pedido {i} ({caso} {d['_via']}): falhas={d['falhas']} no teste (limite D contra o dump ou saida diferente do ref)")
            if d["_via"] == "ref":
                continue
            ids = ids_de(ps, i)
            if ids != ref_ids:
                motivos.append(f"pedido {i} ({caso} {d['_via']}): ids gerados diferentes dos do ref do mesmo prompt (saida diferente)")
            if d["logits_hash"] != ref_hash:
                motivos.append(f"pedido {i} ({caso} {d['_via']}): hash dos logits diferente do ref do mesmo prompt (saida diferente: {d['logits_hash']} contra {ref_hash})")
            if d["igual_ref_bit_a_bit"] != ("true" if (ids == ref_ids and d["logits_hash"] == ref_hash) else "false"):
                motivos.append(f"pedido {i} ({caso} {d['_via']}): igual_ref_bit_a_bit do teste ({d['igual_ref_bit_a_bit']}) discorda da recalculada das tabelas")
    return (not motivos), motivos


def contagens_iguais(pedidos):
    """(motivo_reprova, motivo_nao_decide). Nos pedidos MEDIDOS de cada prompt (o cache chega ao estado estacionario no 2o pedido do prompt, G14): primeiro os `ref` medidos tem de concordar
    entre si; se nao concordam, o cache nao esta estacionario e o campo NAO DECIDE (nao e culpa da chave); so se os `ref` concordam e o encadeia difere o motivo e REPROVA."""
    nd = None
    for caso, _ in CASOS:
        refs = {k: {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "ref")} for k in CAMPOS_IGUAIS}
        instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]
        if instavel:   # PRIMEIRO todos os contadores ref do prompt: se algum diverge, NAO DECIDE para este prompt; os demais seguem
            k = instavel[0]
            nd = nd or f"{caso}: {k} difere entre os pedidos ref medidos ({sorted(v for v in refs[k] if v is not None)}): o cache nao esta estacionario"
            continue
        for k in CAMPOS_IGUAIS:
            outro = {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "encadeia")}
            if outro and outro != refs[k]:
                return f"{caso}: {k} de encadeia ({sorted(v for v in outro if v is not None)}) difere do ref ({sorted(v for v in refs[k] if v is not None)})", None
    return None, nd


def caminho_ok(pedidos, geral):
    """None se, em TODO pedido, os caminhos pedidos rodaram (rascunho fixo, copia paralela com todos os pedacos divididos entre os fios, bytes do dispositivo = bytes do cache, agrupamento em
    grade, e os passos de encadeia so na chave certa e na contagem exata) e se o controle ref mostra o rascunho fixo (aloca 0); senao o motivo (SEM PROVA)."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        d = pedidos[i]
        n = dict(CASOS)[caso]
        esp = (TOKENS[caso] + n) * CAMADAS
        if inteiro(d["chamadas_esperadas"]) != esp:
            return f"pedido {i}: chamadas_esperadas {d['chamadas_esperadas']} diferente de {esp}"
        copias, bytes_ = inteiro(d["dispositivo_copias"]), inteiro(d["dispositivo_bytes_copiados"])
        if copias == 0 or bytes_ != inteiro(d["cache_bytes_transferidos"]):
            return f"pedido {i} ({caso} {via}): copias {d['dispositivo_copias']} ou bytes do dispositivo {d['dispositivo_bytes_copiados']} incoerentes com os do cache ({d['cache_bytes_transferidos']})"
        ped = {v: inteiro(d[f"copia_pedacos_{v}"]) for v in ("ref", "paralelo")}
        byt = {v: inteiro(d[f"copia_bytes_{v}"]) for v in ("ref", "paralelo")}
        if (ped["paralelo"], byt["paralelo"], ped["ref"], byt["ref"]) != (copias, bytes_, 0, 0):
            return f"pedido {i} ({caso} {via}): a copia nao rodou em paralelo como esperado (pedacos ref {ped['ref']} e paralelo {ped['paralelo']}, bytes ref {byt['ref']} e paralelo {byt['paralelo']}; esperado {copias} pedacos e {bytes_} bytes em paralelo, 0 em ref)"
        if inteiro(d["copia_divididos"]) != copias:
            return f"pedido {i} ({caso} {via}): pedacos divididos entre os fios {d['copia_divididos']} (esperado {copias})"
        rf, rx = inteiro(d["rascunho_chamadas_ref"]), inteiro(d["rascunho_chamadas_fixo"])
        if (rf, rx) != (0, esp):
            return f"pedido {i} ({caso} {via}): o rascunho nao rodou em fixo como esperado (ref {rf}, fixo {rx}; esperado 0 e {esp})"
        if inteiro(d["experts_chamadas_grade"]) != esp or inteiro(d["experts_chamadas_ref"]) != 0:
            return f"pedido {i} ({caso} {via}): o agrupamento dos experts nao rodou como esperado (grade {d['experts_chamadas_grade']}, ref {d['experts_chamadas_ref']}, esperado {esp} e 0)"
        passos = (n + TOKENS[caso]) * CAMADAS + (2 if TOKENS[caso] > 1 else 1) + n   # um passo por camada e token, mais uma cauda por chamada de prefill e por decode
        if inteiro(d["encadeia_passos_esperados"]) != passos:
            return f"pedido {i}: encadeia_passos_esperados {d['encadeia_passos_esperados']} diferente do recalculado {passos}"
        er, eo = inteiro(d["encadeia_passos_ref"]), inteiro(d["encadeia_passos_on"])
        if (er, eo) != ((passos, 0) if via == "ref" else (0, passos)):
            return f"pedido {i} ({caso} {via}): LASTRO_ENCADEIA nao rodou como esperado (passos em ref {er}, em on {eo}; esperado {(passos, 0) if via == 'ref' else (0, passos)})"
    o = ops_ref(geral)
    if o["aloca"] != 0:
        return f"o controle ref mostra alocacao por token ({o['aloca']} em {OPS_TOKENS} passos): o rascunho fixo nao estava ligado"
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
        return "REPROVA (VRAM acima do teto nominal de 12 GiB = 12,885 GB)", linhas
    erro, nao_decide = contagens_iguais(pedidos)
    if erro:   # REPROVA vem antes de qualquer SEM PROVA de caminho (CRITERIO §3)
        return f"REPROVA (contagens que deviam ser iguais: {erro})", linhas
    erro = caminho_ok(pedidos, geral)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    if nao_decide:   # os ref medidos discordam entre si: cache nao estacionario, nao se atribui a chave
        return f"NAO DECIDE ({nao_decide})", linhas
    for caso, _ in CASOS:   # referencia reprodutivel: os pedidos ref de cada prompt dao os mesmos ids e hashes entre si (recalculado das tabelas)
        refs = {(tuple(ids_de(ps, i)), pedidos[i]["logits_hash"]) for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == "ref"}
        if len(refs) != 1:
            return f"NAO DECIDE (os pedidos ref de {caso} nao deram os mesmos ids e hashes entre si: a referencia nao e reprodutivel)", linhas
    if geral.get("ref_ids_iguais") != "true" or geral.get("ref_hashes_iguais") != "true":
        return "NAO DECIDE (o teste registrou ref_ids_iguais ou ref_hashes_iguais diferente de true)", linhas
    # duas medidas por braco nos prompts pequenos: decode (p2, p4, p1) e prefill_resto (p2, p4); dispersao <= DISP (acima = janela invalida)
    med, pre = {}, {}
    for caso in PEQUENOS:
        for via in BRACOS:
            ids_m = medidos(pedidos, caso, via)
            if len(ids_m) != 2:
                return f"SEM PROVA (faltam as duas medidas de {via} em {caso})", linhas
            for rot, campo, dic, usa in (("decode", "decode_mediana_ms", med, True), ("prefill", "prefill_resto_s", pre, caso in PREFILL_PEQ)):
                if not usa:
                    continue
                ms = [num(pedidos[i][campo]) for i in ids_m]
                media = sum(ms) / 2
                if abs(ms[0] - ms[1]) / media > DISP:
                    return f"SEM PROVA (janela invalida: as duas medidas de {rot} de {via} em {caso} diferem {abs(ms[0] - ms[1]) / media:.3f} da media; limite {DISP})", linhas + [f"  {caso} {via} {rot}: {ms[0]:.4f} e {ms[1]:.4f}"]
                dic[(caso, via)] = media
    if any(len(medidos(pedidos, "p3", v)) != 1 for v in BRACOS):
        return "SEM PROVA (falta a medida de prefill do p3 de um braco)", linhas
    p3 = {v: num(pedidos[medidos(pedidos, "p3", v)[0]]["prefill_resto_s"]) for v in BRACOS}
    dprompt = {c: med[(c, "ref")] / med[(c, "encadeia")] for c in PEQUENOS}
    prp = {v: sum(pre[(c, v)] for c in PREFILL_PEQ) for v in BRACOS}
    pp, p3r = prp["ref"] / prp["encadeia"], p3["ref"] / p3["encadeia"]
    o = ops_ref(geral)
    linhas.append("  controle ref (p2, operacoes de GPU por token de decode): " + f"{sum(o.values()) / OPS_TOKENS:.1f} (kernel {o['kernel'] / OPS_TOKENS:.1f}, aloca {o['aloca'] / OPS_TOKENS:.1f}, sobe {o['sobe'] / OPS_TOKENS:.1f}, baixa {o['baixa'] / OPS_TOKENS:.1f}, sync {o['sync'] / OPS_TOKENS:.1f})"
                  + f"; esperas por token (modelo): ref {ESPERAS_REF_MODELO}, encadeia {ESPERAS_ON_MODELO} (o perfil esta desligado em encadeia: a contagem real de esperas nao e medida na janela)")
    linhas.append("  decode ref/encadeia (media das duas medidas): " + ", ".join(f"{c} {dprompt[c]:.3f}" for c in PEQUENOS) + f" (meta {GANHO_MIN} em {' e '.join(GANHO_PROMPTS)}, piso {PISO_PROMPT} em cada); ms/passo ref " + ", ".join(f"{c} {med[(c, 'ref')]:.3f}" for c in PEQUENOS)
                  + ", encadeia " + ", ".join(f"{c} {med[(c, 'encadeia')]:.3f}" for c in PEQUENOS))
    linhas.append(f"  prefill_resto ref/encadeia: p2+p4 {pp:.3f}, p3 {p3r:.3f} (minimo {PREFILL_MIN})")
    reprova = [f"decode {c} ref/encadeia {dprompt[c]:.3f} < {PISO_PROMPT}" for c in PEQUENOS if dprompt[c] < PISO_PROMPT]
    reprova += [f"prefill {r} ref/encadeia {v:.3f} < {PREFILL_MIN}" for r, v in (("p2+p4", pp), ("p3", p3r)) if v < PREFILL_MIN]
    if reprova:
        return f"REPROVA (ganho abaixo do piso: {'; '.join(reprova)})", linhas
    abaixo = [f"decode {c} ref/encadeia {dprompt[c]:.3f} < {GANHO_MIN}" for c in GANHO_PROMPTS if dprompt[c] < GANHO_MIN]
    if abaixo:
        return f"NAO CONFIRMA (ganho entre o piso e a meta: {'; '.join(abaixo)}; corretude ok)", linhas
    return (f"SUCESSO (saida bit a bit igual ao ref em todos os pedidos; decode " + ", ".join(f"{c} {dprompt[c]:.3f}x" for c in PEQUENOS) + f" (p2 e p4 >= {GANHO_MIN}, piso {PISO_PROMPT}); prefill p2+p4 {pp:.3f}x e p3 {p3r:.3f}x >= {PREFILL_MIN}; "
            f"pico de VRAM dentro de 12 GiB)"), linhas


VALIDADE_CAB = "G16E4-VALIDADE v1"
VALIDADE_CAMPOS = ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256")


def le_validade(texto):
    """Formato do produtor REAL (janela-g16e4.sh, escreve_validade): primeira linha G16E4-VALIDADE v1, estado=, rc=, veredito=, seguranca=, resumo_sha256=, passos_sha256=, ultima FIM-VALIDADE."""
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != VALIDADE_CAB or ls[-1] != "FIM-VALIDADE":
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
    for campo in VALIDADE_CAMPOS:
        if campo not in v:
            return f"SEM PROVA (registro de validade sem o campo {campo}: nenhuma decisao)", []
    if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos:
        return "SEM PROVA (as tabelas lidas nao sao as da execucao validada: hash diferente)", []
    if v["estado"] == "VALIDA":
        if v["rc"] != "0" or v["veredito"] != "VALIDO" or v["seguranca"] != "OK":
            return f"SEM PROVA (registro contraditorio: estado=VALIDA com rc={v['rc']}, veredito={v['veredito']} e seguranca={v['seguranca']})", []
        return analisa()
    if v["seguranca"] != "OK":
        return f"SEM PROVA (etapa de seguranca da janela nao passou: seguranca={v['seguranca']}, janela {v['estado']}, rc={v['rc']}, veredito={v['veredito']}: nenhuma decisao)", []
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
    assert len(ROTEIRO) == 21 and ROTEIRO[0] == ("p2", "ref", 1) and ROTEIRO[-1] == ("p3", "ref", 0) and len(CAMPOS_PEDIDO) == len(set(CAMPOS_PEDIDO))
    assert ROTEIRO[:6] == [("p2", "ref", 1), ("p2", "encadeia", 1), ("p2", "ref", 0), ("p2", "encadeia", 0), ("p2", "encadeia", 0), ("p2", "ref", 0)]
    # as constantes congeladas conferem com o texto do CRITERIO.md (secao 3), literal a literal
    crit = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CRITERIO.md"), encoding="utf-8").read()
    for const, lit, txt in ((GANHO_MIN, 1.15, "1,15"), (PISO_PROMPT, 1.05, "1,05"), (PREFILL_MIN, 0.95, "0,95"), (DISP, 0.05, "5,0%"), (FIOS, 3, "3 fios"), (OPS_TOKENS, 16, "16 passos"),
                            (len(ROTEIRO), 21, "21 pedidos"), (ESPERAS_REF_MODELO, 1447, "1447"), (ESPERAS_ON_MODELO, 363, "363")):
        assert const == lit and txt in crit, (const, lit, txt)
    assert CRUZ_L2 == 2.0e-6 and CRUZ_ABS == 2.8371810914e-05 and TETO_NOMINAL == 12884901888 and "12.884.901.888" in crit and "12,885" in crit and "G16E4-VALIDADE v1" in crit
    assert VALIDADE_CAB == "G16E4-VALIDADE v1" and VALIDADE_CAMPOS == ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256")   # o formato que a janela REAL escreve (janela-g16e4.sh)
    COPIAS = {"p2": 9750, "p4": 8000, "p1": 3000, "p3": 686727}
    FATIA3 = 3342336
    PRE_REF = {"p2": 1.4, "p4": 1.0, "p1": 0.12, "p3": 96.0}
    DEC_REF = 14.7
    GANHO = 1.30      # ganho de decode sintetico (encadeia)
    OPS_REF = {"kernel": 972, "aloca": 0, "sobe": 182, "baixa": 253, "sync": 40}

    def passos_de(caso):
        n = dict(CASOS)[caso]
        return (TOKENS[caso] + n) * CAMADAS + (2 if TOKENS[caso] > 1 else 1) + n

    def sint(ms=None, pre=None, falhas=None, ref_ids="true", ref_hashes="true", pico=7 * 1024 ** 3, lims=None, sem=(), chaves=None, ger=None, fios=FIOS, cam=None, nan_em=None, ops=None, hashes=None, idsd=None):
        """Imita o produtor REAL (g16e4_integra.rs): ms = {pedido: ms por passo}; pre = {pedido: prefill_resto_s}; falhas = {pedido: n}; cam = {(pedido, campo): valor}; ger = {chave geral: valor};
        ops = {op: n}; sem = campos gerais omitidos; nan_em = {(pedido, campo): texto}; hashes = {pedido: hash}; idsd = {pedido: {passo: id}}."""
        res, pas = [], []
        dec = dict(CASOS)
        for i, (caso, via, d) in enumerate(ROTEIRO, start=1):
            n = dec[caso]
            ids = [100 + k for k in range(n + 1)]
            for pp, vv in (idsd or {}).get(i, {}).items():
                ids[pp] = vv
            msi = (ms or {}).get(i, DEC_REF / (GANHO if via == "encadeia" and caso in PEQUENOS else 1.0))
            esp = (TOKENS[caso] + n) * CAMADAS
            cp = COPIAS[caso]
            pr = (pre or {}).get(i, PRE_REF[caso] / (1.1 if via == "encadeia" else 1.0))
            ps_ = passos_de(caso)
            h = (hashes or {}).get(i, f"{0x1234abcd5678ef00 + ord(caso[1]):016x}")
            igual = "-" if i == 1 else ("true" if (ids == [100 + k for k in range(n + 1)] and h == f"{0x1234abcd5678ef00 + ord(caso[1]):016x}") else "false")
            campos = {"prefill_tokens": str(TOKENS[caso]), "prefill_s": f"{pr * 1.1:.6f}", "prefill_primeiro_s": "0.100000", "prefill_resto_s": f"{pr:.6f}", "prefill_tok_s": "100.0000",
                      "decode_passos": str(n), "decode_s": f"{msi * n / 1000:.6f}", "decode_tok_s": "50.0000", "decode_mediana_ms": f"{msi:.4f}", "fora_do_motor_s": "0.010000",
                      "logits_hash": h, "igual_ref_bit_a_bit": igual, "rascunho_chamadas_ref": "0", "rascunho_chamadas_fixo": str(esp),
                      "encadeia_passos_ref": str(ps_) if via == "ref" else "0", "encadeia_passos_on": "0" if via == "ref" else str(ps_), "encadeia_passos_esperados": str(ps_),
                      "dispositivo_copias": str(cp), "dispositivo_bytes_copiados": str(cp * FATIA3 // 3), "cache_hits": "18830", "cache_misses": str(cp // 3), "cache_bypass": str(cp // 6),
                      "cache_despejos": "0", "cache_bytes_transferidos": str(cp * FATIA3 // 3), "copia_pedacos_ref": "0", "copia_pedacos_paralelo": str(cp), "copia_bytes_ref": "0",
                      "copia_bytes_paralelo": str(cp * FATIA3 // 3), "copia_divididos": str(cp), "experts_chamadas_ref": "0", "experts_chamadas_grade": str(esp), "chamadas_esperadas": str(esp),
                      "dump_l2_max": rust_e(1e-7), "cruzado_l2_max": rust_e(0.0), "cruzado_abs_max": rust_e(0.0), "div_gap": "-", "div_passo": "-", "div_aceita": "true",
                      "ids_gerados": ",".join(map(str, ids)), "falhas": str((falhas or {}).get(i, 0))}
            for (pp, kk), tt in (nan_em or {}).items():
                if pp == i:
                    campos[kk] = tt
            for (pp, kk), tt in (cam or {}).items():
                if pp == i:
                    campos[kk] = str(tt)
            for k, v in campos.items():
                res.append({"pedido": str(i), "caso": caso, "via": via, "descartado": str(d), "campo": k, "valor": v})
            for p in range(n + 1):
                pas.append({"pedido": str(i), "caso": caso, "via": via, "descartado": str(d), "passo": str(p), "ms": "n/d" if p == 0 else f"{msi:.4f}", "id": str(ids[p]), "margem": rust_e(5.0)})
        l = lims or (CRUZ_L2, CRUZ_ABS)
        geral = [("vram_pico_processo", str(pico)), ("vram_teto_nominal", str(TETO_NOMINAL)), ("vram_pico", str(pico + 100)), ("lim_dump_l2", rust_e(7.6e-2)), ("lim_dump_abs", rust_e(1.0)),
                 ("lim_cruzado_l2", l[0] if isinstance(l[0], str) else rust_e(l[0])), ("lim_cruzado_abs", l[1] if isinstance(l[1], str) else rust_e(l[1])),
                 ("ref_hashes_iguais", ref_hashes), ("ref_ids_iguais", ref_ids), ("pedidos", str(len(ROTEIRO))), ("fios", str(fios)), ("ops_tokens", str(OPS_TOKENS)),
                 ("encadeia_esperas_ref_modelo", str(ESPERAS_REF_MODELO)), ("encadeia_esperas_on_modelo", str(ESPERAS_ON_MODELO))]
        geral += list((chaves or dict(CHAVES_FIXAS)).items())
        for op in OPS:
            geral.append((f"ops_ref_{op}", str((ops or {}).get(op, OPS_REF[op] * OPS_TOKENS))))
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

    def dec_enc(razao, casos=PEQUENOS):   # decode de TODOS os pedidos medidos do encadeia nos prompts dados = ref / razao
        return {i: DEC_REF / razao for i, (c, v, d_) in enumerate(ROTEIRO, start=1) if v == "encadeia" and d_ == 0 and c in casos}

    def pre_enc(razao, casos):
        return {i: PRE_REF[c] / razao for i, (c, v, d_) in enumerate(ROTEIRO, start=1) if v == "encadeia" and d_ == 0 and c in casos}
    ok = cl()
    assert ok.startswith("SUCESSO"), ok
    # meta 1,15 em p2 e p4: fronteira (1,1501 passa, 1,1499 e NAO CONFIRMA); p1 so tem o piso
    assert cl(ms=dec_enc(1.1501)).startswith("SUCESSO"), cl(ms=dec_enc(1.1501))
    r = cl(ms=dec_enc(1.1499)); assert r.startswith("NAO CONFIRMA") and "p2" in r and "p4" in r, r
    assert cl(ms={**dec_enc(1.30), **dec_enc(1.10, ("p4",))}).startswith("NAO CONFIRMA")
    assert cl(ms={**dec_enc(1.30), **dec_enc(1.10, ("p2",))}).startswith("NAO CONFIRMA")
    assert cl(ms={**dec_enc(1.30), **dec_enc(1.06, ("p1",))}).startswith("SUCESSO")   # p1 entre o piso e a meta passa
    # piso 1,05 por prompt (p2, p4, p1): REPROVA; fronteira
    for c in PEQUENOS:
        r = cl(ms={**dec_enc(1.30), **dec_enc(1.0499, (c,))}); assert r.startswith("REPROVA (ganho") and f"decode {c}" in r, (c, r)
        assert not cl(ms={**dec_enc(1.30), **dec_enc(1.0501, (c,))}).startswith("REPROVA"), c
    assert cl(ms=dec_enc(1.0)).startswith("REPROVA (ganho")   # sem ganho nenhum
    # prefill: p2+p4 somados e p3, fronteira 0,95
    assert cl(pre=pre_enc(0.9501, ("p2", "p4"))).startswith("SUCESSO"), cl(pre=pre_enc(0.9501, ("p2", "p4")))
    r = cl(pre=pre_enc(0.9499, ("p2", "p4"))); assert r.startswith("REPROVA (ganho") and "prefill p2+p4" in r, r
    assert cl(pre=pre_enc(0.9501, ("p3",))).startswith("SUCESSO")
    r = cl(pre=pre_enc(0.9499, ("p3",))); assert r.startswith("REPROVA (ganho") and "prefill p3" in r, r
    # o p1 nao entra no prefill (so ruido)
    assert cl(pre={pid("p1", "encadeia", 0): 5.0, pid("p1", "encadeia", 1): 5.0}).startswith("SUCESSO")
    # descartados nao entram na decisao (todos lentos)
    lentos = {i: 400.0 for i, (c, v, d) in enumerate(ROTEIRO, start=1) if d == 1}
    assert cl(ms=lentos, pre={i: 900.0 for i in lentos}).startswith("SUCESSO")
    # dispersao (acima de 5,0% da media = SEM PROVA, janela invalida): decode em p2, p4, p1 e prefill em p2 e p4, nos dois bracos
    for via in BRACOS:
        a, b = pid("p2", via, 0), pid("p2", via, 1)
        m0 = DEC_REF / (GANHO if via == "encadeia" else 1.0)
        assert cl(ms={a: m0 * 0.9755, b: m0 * 1.0245}).startswith("SUCESSO"), (via, cl(ms={a: m0 * 0.9755, b: m0 * 1.0245}))
        r = cl(ms={a: m0 * 0.97, b: m0 * 1.03}); assert r.startswith("SEM PROVA (janela invalida") and "decode" in r, (via, r)
        for c in ("p4", "p1"):
            a4, b4 = pid(c, via, 0), pid(c, via, 1)
            assert cl(ms={a4: m0 * 0.9, b4: m0 * 1.1}).startswith("SEM PROVA (janela invalida"), (via, c)
        a4, b4 = pid("p4", via, 0), pid("p4", via, 1)
        p0 = PRE_REF["p4"] / (1.1 if via == "encadeia" else 1.0)
        assert cl(pre={a4: p0 * 0.9, b4: p0 * 1.1}).startswith("SEM PROVA (janela invalida"), via
    assert cl(pre={pid("p1", "encadeia", 0): 0.01, pid("p1", "encadeia", 1): 9.0}).startswith("SUCESSO")   # prefill do p1 nao conta
    # corretude: saida diferente do ref (hash ou id) em QUALQUER pedido do encadeia e REPROVA (bit a bit), mesmo com ganho de sobra
    for caso in ("p2", "p4", "p1", "p3"):
        i = pid(caso, "encadeia", 0)
        r = cl(hashes={i: "ffffffffffffffff"}); assert r.startswith("REPROVA (corretude") and "hash dos logits" in r, (caso, r)
        r = cl(idsd={i: {9: 999}}) if caso != "p3" else cl(idsd={i: {2: 999}}); assert r.startswith("REPROVA (corretude") and "ids gerados" in r, (caso, r)
        assert cl(falhas={i: 1}).startswith("REPROVA (corretude"), caso
    r_, p_ = sint(); [x.update(valor="true") for x in r_ if x["pedido"] == str(pid("p2", "encadeia", 0)) and x["campo"] == "igual_ref_bit_a_bit"]
    r_ = [x for x in r_]; r2, p2x = sint(hashes={pid("p2", "encadeia", 0): "ffffffffffffffff"}); [x.update(valor="true") for x in r2 if x["pedido"] == str(pid("p2", "encadeia", 0)) and x["campo"] == "igual_ref_bit_a_bit"]
    assert decide(r2, p2x)[0].startswith("REPROVA (corretude")   # o campo do teste mentindo nao esconde o hash diferente
    r2, p2x = sint(); [x.update(valor="false") for x in r2 if x["pedido"] == str(pid("p2", "encadeia", 0)) and x["campo"] == "igual_ref_bit_a_bit"]
    assert decide(r2, p2x)[0].startswith("REPROVA (corretude")   # e o campo dizendo false com tabelas iguais e inconsistente
    assert cl(falhas={1: 1}).startswith("REPROVA")                 # o ref descartado (referencia) tambem
    assert cl(falhas={pid("p2", "ref", 0): 1}).startswith("REPROVA")
    # VRAM: acima do teto reprova antes das contagens e do caminho; no limite exato passa
    assert cl(pico=TETO_NOMINAL + 1).startswith("REPROVA (VRAM")
    assert cl(pico=TETO_NOMINAL).startswith("SUCESSO")
    assert cl(pico=13 * 1024 ** 3, cam={(pid("p2", "encadeia"), "copia_divididos"): 0}).startswith("REPROVA")
    # contagens de cache que deviam ser iguais: REPROVA se os ref medidos concordam; NAO DECIDE se os ref discordam (cache nao estacionario)
    def mexe(i, campo, delta=1):
        r_, p_ = sint(); [x.update(valor=str(int(x["valor"]) + delta)) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
        return r_, p_
    for campo in CAMPOS_IGUAIS:
        for caso in ("p2", "p4", "p1", "p3"):
            i = pid(caso, "encadeia", 0)
            r_, p_ = mexe(i, campo)
            assert decide(r_, p_)[0].startswith("REPROVA (contagens") or campo in ("dispositivo_bytes_copiados", "dispositivo_copias"), (campo, caso, decide(r_, p_)[0])
        if campo in ("cache_hits", "cache_misses", "cache_bypass", "cache_despejos"):
            for i in (pid("p2", "ref", 0), pid("p4", "ref", 1), pid("p1", "ref", 0)):
                r_, p_ = mexe(i, campo)
                assert decide(r_, p_)[0].startswith("NAO DECIDE (") and "estacionario" in decide(r_, p_)[0], (campo, i, decide(r_, p_)[0])
    # ref instavel em um prompt e encadeia diferente em OUTRO prompt estavel: REPROVA vence; no mesmo prompt: NAO DECIDE
    r_, p_ = mexe(pid("p2", "ref", 0), "cache_hits"); [x.update(valor=str(int(x["valor"]) + 5)) for x in r_ if x["pedido"] == str(pid("p4", "encadeia", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_)[0].startswith("REPROVA (contagens"), decide(r_, p_)[0]
    r_, p_ = mexe(pid("p2", "ref", 0), "cache_hits"); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "encadeia", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_)[0].startswith("NAO DECIDE ("), decide(r_, p_)[0]
    # o SEM PROVA de caminho vence o NAO DECIDE do cache nao estacionario; os ref com hashes diferentes: NAO DECIDE
    r_, p_ = mexe(pid("p2", "ref", 0), "cache_hits"); [x.update(valor="0") for x in r_ if x["pedido"] == str(pid("p2", "encadeia", 0)) and x["campo"] == "copia_divididos"]
    assert decide(r_, p_)[0].startswith("SEM PROVA (caminho"), decide(r_, p_)[0]
    assert cl(hashes={pid("p2", "ref", 0): "0000000000000001"}).startswith("NAO DECIDE (os pedidos ref"), cl(hashes={pid("p2", "ref", 0): "0000000000000001"})
    assert cl(idsd={pid("p4", "ref", 1): {9: 999}}).startswith("NAO DECIDE (os pedidos ref")
    assert cl(idsd={pid("p3", "ref", 0): {2: 999}}).startswith("NAO DECIDE (os pedidos ref")
    assert cl(ref_ids="false").startswith("NAO DECIDE") and cl(ref_hashes="false").startswith("NAO DECIDE")
    # prova de caminho: cada contador errado em cada braco e SEM PROVA (caminho)
    p2 = {b: pid("p2", b, 0) for b in BRACOS}
    esp2 = (TOKENS["p2"] + 16) * CAMADAS
    casos_caminho = [
        ("encadeia", "copia_divididos", 0), ("ref", "copia_divididos", 1), ("encadeia", "copia_pedacos_paralelo", 0), ("encadeia", "copia_pedacos_ref", 1), ("ref", "copia_pedacos_paralelo", 5),
        ("encadeia", "copia_bytes_paralelo", 0), ("ref", "copia_bytes_ref", 9), ("encadeia", "rascunho_chamadas_fixo", 0), ("ref", "rascunho_chamadas_fixo", 7), ("encadeia", "rascunho_chamadas_ref", 7),
        ("ref", "rascunho_chamadas_ref", 1), ("encadeia", "experts_chamadas_grade", 0), ("ref", "experts_chamadas_ref", 3), ("encadeia", "chamadas_esperadas", 1), ("encadeia", "cache_bytes_transferidos", 1),
        ("encadeia", "encadeia_passos_on", 0), ("encadeia", "encadeia_passos_on", passos_de("p2") + 1), ("encadeia", "encadeia_passos_ref", 5), ("ref", "encadeia_passos_on", 1), ("ref", "encadeia_passos_ref", 0),
        ("ref", "encadeia_passos_ref", passos_de("p2") - 1), ("encadeia", "encadeia_passos_esperados", esp2),
    ]
    for via, campo, valor in casos_caminho:
        r = cl(cam={(p2[via], campo): valor})
        assert r.startswith("SEM PROVA (caminho") or r.startswith("REPROVA (contagens"), (via, campo, valor, r)
    for via, campo, valor in casos_caminho[:2] + casos_caminho[7:9] + casos_caminho[15:]:
        assert cl(cam={(p2[via], campo): valor}).startswith("SEM PROVA (caminho"), (via, campo, valor)
    # a cauda de prefill do prompt de 1 token e uma so; a do p1 e duas (5 tokens): o analisador recalcula
    assert passos_de("p1") == (5 + 16) * CAMADAS + 2 + 16
    assert cl(cam={(pid("p3", "encadeia"), "encadeia_passos_on"): 0}).startswith("SEM PROVA (caminho")
    # o controle ref: aloca por token > 0 = o rascunho fixo nao estava ligado
    assert cl(ops={"aloca": 1}).startswith("SEM PROVA (caminho nao mostrou efeito: o controle ref")
    # estrutura: SEM PROVA, com cada campo ausente, nao numerico, NaN, negativo ou nao inteiro em qualquer pedido
    ped_e = pid("p2", "encadeia", 0)
    for campo in CAMPOS_PEDIDO:
        r_, p_ = sint(); r_ = [x for x in r_ if not (x["pedido"] == str(ped_e) and x["campo"] == campo)]
        assert decide(r_, p_)[0].startswith("SEM PROVA"), campo
    for campo in CAMPOS_INTEIROS:
        for ruim in ("1.5", "-1", "nan", "1e3", "abc", ""):
            assert cl(nan_em={(ped_e, campo): ruim}).startswith("SEM PROVA"), (campo, ruim)
    for ruim in ("", "ABCDEF0123456789", "123", "zzzzzzzzzzzzzzzz", "0123456789abcdef0"):
        assert cl(nan_em={(ped_e, "logits_hash"): ruim}).startswith("SEM PROVA"), ruim
    for campo in ("cruzado_l2_max", "cruzado_abs_max"):
        for ruim in ("nan", "inf", "-1e-7", "abc"):
            assert cl(nan_em={(ped_e, campo): ruim}).startswith("SEM PROVA"), (campo, ruim)
    for ruim in ("nan", "0", "-1", "abc"):
        assert cl(nan_em={(ped_e, "prefill_resto_s"): ruim}).startswith("SEM PROVA"), ruim
    for ruim in ("talvez", "True", ""):
        assert cl(nan_em={(ped_e, "igual_ref_bit_a_bit"): ruim}).startswith("SEM PROVA"), ruim
    # geral: chaves, fios, limites, contagens de operacoes do controle e modelo de esperas
    for op in OPS:
        assert cl(sem=(f"ops_ref_{op}",)).startswith("SEM PROVA"), op
        for ruim in ("nan", "-1", "1.5", "x"):
            assert cl(ger={f"ops_ref_{op}": ruim}).startswith("SEM PROVA"), (op, ruim)
    assert cl(ger={"ops_tokens": "15"}).startswith("SEM PROVA") and cl(sem=("ops_tokens",)).startswith("SEM PROVA")
    assert cl(ger={"pedidos": "40"}).startswith("SEM PROVA")
    assert cl(fios=2).startswith("SEM PROVA") and cl(fios=4).startswith("SEM PROVA")
    assert cl(ger={"encadeia_esperas_on_modelo": "364"}).startswith("SEM PROVA") and cl(ger={"encadeia_esperas_ref_modelo": "1446"}).startswith("SEM PROVA")
    for k, v in CHAVES_FIXAS:
        assert cl(chaves={kk: ("outra" if kk == k else vv) for kk, vv in CHAVES_FIXAS}).startswith("SEM PROVA"), k
    assert cl(chaves={"chave_densa": "v2a", "chave_experts": "v2a", "chave_agrupamento": "grade", "chave_encadeia": "x"}).startswith("SUCESSO")   # chave extra e ignorada
    for lim in (("1e-6", None), (None, "1e-5")):
        l = (lim[0] or rust_e(CRUZ_L2), lim[1] or rust_e(CRUZ_ABS))
        assert cl(lims=l).startswith("SEM PROVA"), lim
    for k in ("vram_pico_processo", "vram_teto_nominal", "lim_cruzado_l2", "lim_cruzado_abs", "ref_ids_iguais", "ref_hashes_iguais", "fios", "chave_densa", "encadeia_esperas_ref_modelo"):
        assert cl(sem=(k,)).startswith("SEM PROVA"), k
    assert cl(ger={"vram_teto_nominal": str(TETO_NOMINAL + 1)}).startswith("SEM PROVA")
    # roteiro: pedido a menos, a mais, fora de ordem, descartado trocado, braco trocado
    n_ult = str(len(ROTEIRO))
    r_, p_ = sint(); r2 = [x for x in r_ if x["pedido"] != n_ult]; assert decide(r2, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); p2_ = [x for x in p_ if x["pedido"] != n_ult]; assert decide(r_, p2_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(via="encadeia") for x in r_ if x["pedido"] == "1"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(descartado="0") for x in r_ if x["pedido"] == "2"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); r_.append(dict(r_[0])); assert decide(r_, p_)[0].startswith("SEM PROVA")        # campo repetido
    r_, p_ = sint(); r_.append({"pedido": "22", "caso": "p2", "via": "ref", "descartado": "0", "campo": "x", "valor": "1"}); assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); del r_[5]["valor"]; assert decide(r_, p_)[0].startswith("SEM PROVA")             # coluna ausente
    r_, p_ = sint(); r_[5][None] = ["extra"]; assert decide(r_, p_)[0].startswith("SEM PROVA")        # coluna excedente
    r_, p_ = sint(); r_[5]["pedido"] = "x"; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); p_ = [x for x in p_ if not (x["pedido"] == str(ped_e) and x["passo"] == "3")]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(ms="abc") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(id="1") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")   # ids do resumo != passos
    r_, p_ = sint(); [x.update(margem="nan") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(valor="999") for x in r_ if x["pedido"] == str(ped_e) and x["campo"] == "decode_mediana_ms"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    r_, p_ = sint(); [x.update(valor="54") for x in r_ if x["pedido"] == str(ped_e) and x["campo"] == "prefill_tokens"]; assert decide(r_, p_)[0].startswith("SEM PROVA")
    # falha fechada: qualquer excecao interna vira SEM PROVA
    assert decide(None, None)[0].startswith("SEM PROVA")
    assert decide([{"x": 1}], [])[0].startswith("SEM PROVA")
    assert decide(*sint(ger={"vram_pico_processo": "x"}))[0].startswith("SEM PROVA")
    # a ordem das classes: estrutura > REPROVA (corretude, VRAM, contagens) > SEM PROVA de caminho > NAO DECIDE > SEM PROVA de dispersao > REPROVA de ganho > NAO CONFIRMA > SUCESSO
    assert cl(falhas={ped_e: 1}, nan_em={(ped_e, "prefill_resto_s"): "nan"}).startswith("SEM PROVA")
    assert cl(falhas={ped_e: 1}, cam={(ped_e, "copia_divididos"): 0}).startswith("REPROVA (corretude")
    m_ref = {pid("p2", "ref", 0): DEC_REF * 1.2}   # dispersao do ref em p2
    assert cl(cam={(ped_e, "copia_divididos"): 0}, ms=m_ref).startswith("SEM PROVA (caminho")
    assert cl(ms=m_ref, hashes={pid("p4", "ref", 0): "0000000000000002"}).startswith("NAO DECIDE")
    assert cl(ms={**m_ref, **dec_enc(1.0)}).startswith("SEM PROVA (janela invalida")   # dispersao vence o ganho baixo
    assert cl(ms=dec_enc(1.0)).startswith("REPROVA (ganho")
    assert cl(ms=dec_enc(1.10)).startswith("NAO CONFIRMA")
    assert cl(ms={**dec_enc(1.0, ("p1",)), **dec_enc(1.10, ("p2",))}).startswith("REPROVA (ganho")   # piso vence a meta
    # validade da mesma execucao, no formato do produtor REAL (janela-g16e4.sh)
    r_, p_ = sint()

    def val(estado="VALIDA", rc="0", ver="VALIDO", a="a", b="b", extra="", seg="OK"):
        return f"{VALIDADE_CAB}\nestado={estado}\nrc={rc}\nveredito={ver}\nseguranca={seg}\nresumo_sha256={a}\npassos_sha256={b}\n{extra}FIM-VALIDADE\n"
    assert decide_com_validade(r_, p_, val(), "a", "b")[0].startswith("SUCESSO")
    for t in (None, "", "lixo", val().replace(VALIDADE_CAB, "AB-VALIDADE v1"), val().replace("FIM-VALIDADE\n", ""), val(estado="INVALIDA", ver="SEM PROVA", rc="3"),
              val(rc="3"), val(ver="SEM PROVA"), val(estado="INVALIDA", rc="0", ver="VALIDO"), val(a="x"), val(b="x"), val().replace("estado=VALIDA\n", ""), val().replace("resumo_sha256=a\n", ""),
              val(seg="FALHA"), val(seg="ausente"), val(seg="ok"), val().replace("seguranca=OK\n", "")):
        assert decide_com_validade(r_, p_, t, "a", "b")[0].startswith("SEM PROVA"), t
    assert decide_com_validade(r_, p_, val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade(r_, p_, val(estado="INVALIDA", rc="3", ver="REPROVA", seg="FALHA"), "a", "b")[0].startswith("SEM PROVA (etapa de seguranca")   # REPROVA sem a seguranca OK nao conta
    assert decide_com_validade(r_, p_, val(estado="VALIDA", seg="FALHA"), "a", "b")[0].startswith("SEM PROVA (registro contraditorio")
    assert decide_com_validade(r_, p_, val().replace("FIM-VALIDADE", "OUTRA-COISA"), "a", "b")[0].startswith("SEM PROVA")   # sem o rodape, mesmo com os cinco campos
    assert decide_com_validade(r_, p_, 12345, "a", "b")[0].startswith("SEM PROVA (erro interno")                          # excecao dentro da validade vira SEM PROVA
    assert decide_com_validade([], [], val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b", erro_leitura="tabela ilegivel")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade([], [], val(), "a", "b", erro_leitura="x")[0].startswith("SEM PROVA")
    assert decide_com_validade(None, None, val(), "a", "b")[0].startswith("SEM PROVA")
    # CLI: tabela ausente ou ilegivel e SEM PROVA sem traceback; tabela valida com validade coerente decide
    import tempfile, io, contextlib
    raiz = os.environ.get("TMPDIR") or ""
    assert raiz and not raiz.startswith("/tmp"), "o autoteste so roda com TMPDIR fora do /tmp (RAM): use TMPDIR em ~/Devs/lastro-rust/tmp"
    buf0 = io.StringIO()
    with contextlib.redirect_stdout(buf0):
        executa(None)
    assert "SEM PROVA (erro interno" in buf0.getvalue()   # excecao fora dos try da CLI vira SEM PROVA, sem traceback
    with tempfile.TemporaryDirectory(dir=raiz) as dd:
        pref = os.path.join(dd, "g16e4")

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
        assert "SEM PROVA" in roda()   # sem validade-g16e4.txt
        hs = [hashlib.sha256(open(pref + s, "rb").read()).hexdigest() for s in (".resumo.tsv", ".passos.tsv")]
        with open(os.path.join(dd, "validade-g16e4.txt"), "w") as f:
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
        with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-g16e4.txt")) as f:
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


def confere_validade(caminho):
    """Para o test-janela: 0 se o arquivo tem o formato que o analisador le (cabecalho, rodape, os cinco campos); 1 senao. Imprime o estado lido."""
    try:
        with open(caminho) as f:
            v = le_validade(f.read())
    except (OSError, UnicodeDecodeError):
        v = None
    if v is None or any(c not in v for c in VALIDADE_CAMPOS):
        print("validade ilegivel para o analisador")
        return 1
    print("validade ok estado=" + v["estado"] + " veredito=" + v["veredito"])
    return 0


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        autoteste()
    elif len(sys.argv) == 3 and sys.argv[1] == "validade":
        sys.exit(confere_validade(sys.argv[2]))
    elif len(sys.argv) == 2:
        sys.exit(executa(sys.argv[1]))
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
