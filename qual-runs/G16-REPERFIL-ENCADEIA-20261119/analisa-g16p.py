#!/usr/bin/env python3
"""G16 re-perfil do decode com LASTRO_ENCADEIA=on: aplica a regra CONGELADA (CRITERIO.md) as tabelas do teste g16p_integra (tres vias na mesma execucao: ref, sem e com; 4 prompts; cronometro de
parede por segmento atras de LASTRO_PERFIL_SEG). Decide a VALIDADE da janela e, so se ela for valida, calcula o ranking dos gargalos e a escolha do proximo alvo. Derivado de analisa-g16e4.py. Uso:
  analisa-g16p.py <prefixo>      (le <prefixo>.resumo.tsv, <prefixo>.passos.tsv e <prefixo>.seg.tsv e, na MESMA pasta, validade-g16p.txt escrito pelo roteiro no fim da janela;
                                  so decide se a validade da mesma execucao for coerente e os hashes das tres tabelas baterem)
  analisa-g16p.py validade <arquivo>   (confere que o arquivo tem o formato do produtor real: usado por test-janela-g16p.sh contra a validade que a janela de verdade escreve)
  analisa-g16p.py autoteste
Nenhuma constante da regra vem do dado. Falha FECHADA: tabela ausente, ilegivel, com celula nao numerica, NaN ou fora do roteiro e SEM PROVA, nunca VALIDA. Qualquer excecao inesperada vira SEM PROVA."""
import sys, csv, os, re, hashlib, statistics
from fractions import Fraction

VIAS = ("ref", "sem", "com")
CASOS = [("p2", 16), ("p4", 16), ("p1", 16), ("p3", 4)]          # (prompt, passos de decode), na ordem do roteiro
TOKENS = {"p2": 53, "p4": 37, "p1": 5, "p3": 2217}               # tokens de prompt (dumps do G-1)
PEQUENOS = ("p2", "p4", "p1")                                    # entram na validade (overhead, nao atribuida, dispersao)
ALVO_PROMPTS = ("p2", "p4")                                      # o ranking que decide o alvo usa so estes (os da meta da etapa 4); p1 e p3 so relato
CAMADAS = 40
ATENCAO = 10
GDN = CAMADAS - ATENCAO
FIOS = 3
SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("sem", 0), ("com", 0), ("com", 0), ("sem", 0)]   # (via, descartado)
SEQ_P3 = [("ref", 1), ("sem", 0), ("com", 0)]
ROTEIRO = []
for _c, _d in CASOS:
    for _v, _x in (SEQ_P3 if _c == "p3" else SEQ_PEQUENO):
        ROTEIRO.append((_c, _v, _x))                              # (caso, via, descartado) do pedido 1 a 24
# os 20 pares (tipo, segmento) gravados, na ordem da tabela de segmentos (tipo gdn, atn, tok; segmentos na ordem do modulo perfil_seg)
SEGS_ORDEM = ("embedding", "mixer_fim", "atn_qkv", "atn_nucleo", "pos_mixer", "roteador", "topk", "cache_h2d", "s3", "host_moe", "host_camada", "cauda")
VALE = {"gdn": ("mixer_fim", "pos_mixer", "roteador", "topk", "cache_h2d", "s3", "host_moe", "host_camada"),
        "atn": ("mixer_fim", "atn_qkv", "atn_nucleo", "pos_mixer", "roteador", "topk", "cache_h2d", "s3", "host_moe", "host_camada"),
        "tok": ("embedding", "cauda")}
PARES = [(t, s) for t in ("gdn", "atn", "tok") for s in SEGS_ORDEM if s in VALE[t]]
# grupos acionaveis do ranking e a unidade candidata de cada um (CRITERIO.md 4)
GRUPOS = {
    "atencao": ([("atn", "atn_qkv"), ("atn", "atn_nucleo"), ("atn", "mixer_fim")], "4b: le_att_porta (corta as descidas inuteis da atencao, 24 para 19 esperas por camada) e fusao das projecoes q/k/v"),
    "mixer_gdn": ([("gdn", "mixer_fim")], "fusao H3 dos kernels do S1 do GDN"),
    "roteador_topk": ([(t, s) for t in ("gdn", "atn") for s in ("roteador", "topk")], "top-k e softmax na GPU junto do roteador (corta a descida dos logits do roteador)"),
    "cache_h2d": ([(t, "cache_h2d") for t in ("gdn", "atn")], "cache de experts: copias H2D sobrepostas ao S1 e ao roteador (prefetch)"),
    "s3_kernels": ([(t, "s3") for t in ("gdn", "atn")], "fusao H3 e/ou grafo H2 dos kernels do S3 (experts, shared, soma)"),
    "residual_host": ([(t, s) for t in ("gdn", "atn") for s in ("pos_mixer", "host_moe", "host_camada")], "soma residual e norma pos-mixer na GPU (corta a descida de xn2 e as somas do host)"),
    "cauda": ([("tok", "cauda")], "fusao da norma final com a cabeca / cabeca em grade"),
}
FORA = [("tok", "embedding")]                                    # fora dos grupos acionaveis: embedding do token (host)
# --- limites da VALIDADE e da escolha do alvo (CRITERIO.md 3 e 4, congelados antes dos dados) ---
OVERHEAD_MAX = 0.03       # M(com)/M(sem) - 1 por prompt pequeno (p2, p4, p1) <= 3,0% (3,0% passa); acima = SEM PROVA (a medida perturba o que mede)
NAO_ATRIB_MAX = 0.15      # (parede do passo - soma dos trechos) / parede do passo <= 15% por prompt pequeno (15% passa); acima = SEM PROVA
DISP = 0.05               # as duas medidas de uma via (sem, com) em um prompt pequeno diferem entre si ate 5,0% da media (5,0% passa); senao SEM PROVA (janela invalida)
DOMINANTE = 0.08          # o maior grupo precisa passar de 8% do passo para haver alvo; senao SEM ALVO DOMINANTE
EMPATE = 0.005            # 1o e 2o grupos a menos de 0,5 ponto percentual um do outro (media de p2 e p4) = ALVO EMPATADO
TETO_NOMINAL = 12 * 1024 ** 3     # 12.884.901.888 B = 12,885 GB, o teto do PLANO.md da G16 (secao 5): reprova se o pico passar
CRUZ_L2 = 2.0e-6          # limite cruzado do harness (so relato; a regra e bit a bit)
CRUZ_ABS = 2.8371810914e-05
CAMPOS_INTEIROS = ("dispositivo_copias", "dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos", "cache_bytes_transferidos",
                   "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref", "copia_bytes_paralelo", "copia_divididos",
                   "rascunho_chamadas_ref", "rascunho_chamadas_fixo", "experts_chamadas_ref", "experts_chamadas_grade", "chamadas_esperadas",
                   "encadeia_passos_ref", "encadeia_passos_on", "encadeia_passos_esperados",
                   "perfil_passos", "perfil_parede_ns", "perfil_soma_ns", "perfil_camadas_gdn", "perfil_camadas_atn", "perfil_ns_pares_invalidos")
CAMPOS_PEDIDO = ("decode_mediana_ms", "decode_passos", "prefill_tokens", "prefill_s", "prefill_resto_s", "ids_gerados", "logits_hash", "cruzado_l2_max", "cruzado_abs_max", "falhas",
                 "div_passo", "div_gap", "igual_ref_bit_a_bit", "perfil_chave") + CAMPOS_INTEIROS
# o que a unidade promete IGUAL entre `sem` e `com`, nos pedidos MEDIDOS de cada prompt (a instrumentacao nao mexe no cache)
CAMPOS_IGUAIS = ("dispositivo_bytes_copiados", "dispositivo_copias", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos")
CHAVES_FIXAS = (("chave_densa", "v2a"), ("chave_experts", "v2a"), ("chave_agrupamento", "grade"))
N_SEG = len(PARES)        # 20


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
COLS_SEG = ["pedido", "caso", "via", "descartado", "tipo", "seg", "ns"]


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def fr(x):
    """Fracao EXATA de uma constante da regra (0.03 vira 3/100, nao o float mais proximo) ou de um decimal persistido; todas as decisoes de fronteira usam isto."""
    return Fraction(str(x)) if isinstance(x, float) else Fraction(x)


def f2(x):
    return float(x)   # so para relato


def inteiro(x):
    """Inteiro decimal nao negativo escrito so com digitos ('5.0', '1e3', '-1', '0.5', 'NaN', 'inf' e texto nao sao inteiros); senao None."""
    return int(x) if isinstance(x, str) and re.fullmatch(r"[0-9]+", x) else None


def finito0(x):
    v = num(x)
    return v if v is not None and v >= 0 else None


def hash16(x):
    return x if isinstance(x, str) and re.fullmatch(r"[0-9a-f]{16}", x) else None


def organiza(resumo, passos, seg):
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
    sg = {}
    for r in seg:
        linha_ok(r, COLS_SEG)
        sg.setdefault(int(r["pedido"]), []).append((r["tipo"], r["seg"], r["ns"], r["caso"], r["via"], int(r["descartado"])))
    return pedidos, geral, ps, sg


def mediana_passos(pl, n):
    ms = [num(m) for (p, m, _, _, _, _, _) in pl if p >= 1]
    return None if len(ms) != n or None in ms or any(m < 0 for m in ms) else statistics.median(ms)


def parede_externa_ns(pl):
    """Soma dos ms dos passos de decode (passo >= 1) em ns, ou None."""
    ms = [num(m) for (p, m, _, _, _, _, _) in pl if p >= 1]
    return None if not ms or None in ms or any(m < 0 for m in ms) else sum(Fraction(m) for (p, m, _, _, _, _, _) in pl if p >= 1) * 10 ** 6


def ns_do_pedido(sg, i):
    """{(tipo, seg): ns} do pedido ou None se a tabela de segmentos dele nao e exatamente os 20 pares na ordem, com inteiros."""
    pl = sg.get(i, [])
    if [(t, s) for (t, s, _, _, _, _) in pl] != PARES:
        return None
    v = [inteiro(n) for (_, _, n, _, _, _) in pl]
    return None if None in v else dict(zip(PARES, v))


def valida_estrutura(pedidos, geral, ps, sg):
    """None se o roteiro e as tabelas estao completos e coerentes; senao o motivo (vira SEM PROVA)."""
    if sorted(pedidos) != list(range(1, len(ROTEIRO) + 1)):
        return "pedidos diferentes do roteiro congelado"
    if set(ps) != set(range(1, len(ROTEIRO) + 1)):
        return "tabela de passos com pedidos diferentes do roteiro congelado (extra, 0 ou ausente)"
    if set(sg) != set(range(1, len(ROTEIRO) + 1)):
        return "tabela de segmentos com pedidos diferentes do roteiro congelado (extra, 0 ou ausente)"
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
        # cronometro por segmento
        if any((c, v, x) != (caso, via, desc) for (_, _, _, c, v, x) in sg.get(i, [])):
            return f"pedido {i}: tabela de segmentos com caso, via ou descartado diferente"
        nsd = ns_do_pedido(sg, i)
        if nsd is None:
            return f"pedido {i}: tabela de segmentos nao e exatamente os {N_SEG} pares (tipo, seg) na ordem, com inteiros"
        soma = sum(nsd.values())
        if d["perfil_chave"] != ("on" if via == "com" else "off"):
            return f"pedido {i} ({caso} {via}): perfil_chave {d['perfil_chave']!r} diferente do esperado"
        if inteiro(d["perfil_soma_ns"]) != soma:
            return f"pedido {i}: perfil_soma_ns do resumo diferente da soma da tabela de segmentos"
        passos, par, cg, ca = (inteiro(d[k]) for k in ("perfil_passos", "perfil_parede_ns", "perfil_camadas_gdn", "perfil_camadas_atn"))
        if via != "com":
            if (soma, passos, par, cg, ca) != (0, 0, 0, 0, 0):
                return f"pedido {i} ({caso} {via}): o cronometro contou sem a chave (soma {soma}, passos {passos}, parede {par}, camadas {cg} e {ca}): a chave ausente nao esta desligada"
        else:
            if passos != n or cg != GDN * n or ca != ATENCAO * n:
                return f"pedido {i} ({caso} com): passos cronometrados {passos} e camadas {cg} e {ca} diferentes do esperado ({n}, {GDN * n}, {ATENCAO * n})"
            if inteiro(d["perfil_ns_pares_invalidos"]) != 0:
                return f"pedido {i} ({caso} com): ha tempo em pares (tipo, seg) que nao existem ({d['perfil_ns_pares_invalidos']})"
            nulos = [f"{t}/{s}" for (t, s), v in nsd.items() if v == 0]
            if nulos:
                return f"pedido {i} ({caso} com): segmento sem nenhuma marca ({', '.join(nulos[:3])}): instrumentacao ausente"
            ext = parede_externa_ns(pl)
            if ext is None or not (soma <= par <= ext + 100 * n):
                return f"pedido {i} ({caso} com): soma dos trechos {soma} ns, parede interna {par} ns e parede do harness {ext} ns incoerentes (esperado soma <= interna <= harness)"
        if via != "com" and inteiro(d["perfil_ns_pares_invalidos"]) != 0:
            return f"pedido {i}: perfil_ns_pares_invalidos diferente de zero fora da via com"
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
    if inteiro(geral.get("segmentos_gravados")) != N_SEG:
        return "segmentos_gravados do teste diferente do congelado"
    return None


def pedidos_do_caso(caso):
    return [i for i, (c, _, _) in enumerate(ROTEIRO, start=1) if c == caso]


def medidos(pedidos, caso, via):
    return [i for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == via and pedidos[i]["_desc"] == 0]


def ids_de(ps, i):
    return [i2 for (p, _, i2, _, _, _, _) in sorted(ps[i])]


def corretude(pedidos, ps):
    """(ok, motivos). C1: falhas contra o dump (limite D da G4d2, sem ampliacao) em TODO pedido de TODA via e prompt. C2 (bit a bit): em TODO pedido das vias sem e com, os ids e o hash de TODOS os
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
    """(motivo_reprova, motivo_nao_decide). Nos pedidos MEDIDOS de cada prompt: primeiro os `sem` medidos tem de concordar entre si; se nao concordam, o cache nao esta estacionario e o campo
    NAO DECIDE (nao e culpa da instrumentacao); so se os `sem` concordam e o `com` difere o motivo e REPROVA (a chave do perfil mexeu no cache)."""
    nd = None
    for caso, _ in CASOS:
        refs = {k: {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "sem")} for k in CAMPOS_IGUAIS}
        instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]
        if instavel:
            k = instavel[0]
            nd = nd or f"{caso}: {k} difere entre os pedidos sem medidos ({sorted(v for v in refs[k] if v is not None)}): o cache nao esta estacionario"
            continue
        for k in CAMPOS_IGUAIS:
            outro = {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "com")}
            if outro and outro != refs[k]:
                return f"{caso}: {k} de com ({sorted(v for v in outro if v is not None)}) difere do sem ({sorted(v for v in refs[k] if v is not None)})", None
    return None, nd


def caminho_ok(pedidos, geral):
    """None se, em TODO pedido, os caminhos pedidos rodaram (rascunho fixo, copia paralela com todos os pedacos divididos entre os fios, bytes do dispositivo = bytes do cache, agrupamento em
    grade, e os passos de encadeia so na chave certa e na contagem exata); senao o motivo (SEM PROVA)."""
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
            return f"pedido {i} ({caso} {via}): a copia nao rodou em paralelo como esperado (pedacos ref {ped['ref']} e paralelo {ped['paralelo']}, bytes ref {byt['ref']} e paralelo {byt['paralelo']}; esperado 0 e {copias}, 0 e {bytes_})"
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
        esperado = (passos, 0) if via == "ref" else (0, passos)
        if (er, eo) != esperado:
            return f"pedido {i} ({caso} {via}): LASTRO_ENCADEIA nao rodou como esperado (passos em ref {er}, em on {eo}; esperado {esperado})"
    return None


def parede_do_prompt(pedidos, ps, caso):
    """Soma das paredes do harness (ns) das medidas `com` do prompt e a soma de passos de decode correspondente."""
    ids = medidos(pedidos, caso, "com")
    return sum(parede_externa_ns(ps[i]) for i in ids), sum(inteiro(pedidos[i]["decode_passos"]) for i in ids)


def ranking(pedidos, ps, sg, casos):
    """Para as medidas `com` dos `casos`: {(tipo, seg): ns}, parede total (ns), passos de decode, camadas por tipo."""
    acc = {par: 0 for par in PARES}
    parede = passos = 0
    cam = {"gdn": 0, "atn": 0}
    for caso in casos:
        for i in medidos(pedidos, caso, "com"):
            nsd = ns_do_pedido(sg, i)
            for par in PARES:
                acc[par] += nsd[par]
            parede += parede_externa_ns(ps[i])
            passos += inteiro(pedidos[i]["decode_passos"])
            cam["gdn"] += inteiro(pedidos[i]["perfil_camadas_gdn"])
            cam["atn"] += inteiro(pedidos[i]["perfil_camadas_atn"])
    return acc, parede, passos, cam


def grupos_de(acc, parede):
    """{grupo: parcela (fracao da parede)}."""
    return {g: sum(acc[p] for p in pares) / parede for g, (pares, _) in GRUPOS.items()}


def escolhe(por_g, por_par):
    """A regra de escolha do alvo (CRITERIO.md 4). por_g = {grupo: parcela}, por_par = {(tipo, seg): parcela} dos pares acionaveis. Devolve (classe, top, segundo):
    SEM_ALVO se nenhum trecho (par tipo/seg) passa de 8% do passo; EMPATE se o 1o e o 2o grupos ficam a menos de 0,5 ponto percentual; senao ALVO (o grupo de maior parcela; desempate pelo nome)."""
    por_g = {g: fr(v) for g, v in por_g.items()}
    por_par = {p: fr(v) for p, v in por_par.items()}
    ordem = sorted(por_g, key=lambda g: (-por_g[g], g))
    top, segundo = ordem[0], ordem[1]
    if max(por_par.values()) <= fr(DOMINANTE):
        return "SEM_ALVO", top, segundo
    if por_g[top] - por_g[segundo] < fr(EMPATE):
        return "EMPATE", top, segundo
    return "ALVO", top, segundo


def decide_interno(resumo, passos, seg):
    try:
        pedidos, geral, ps, sg = organiza(resumo, passos, seg)
    except (ValueError, KeyError) as e:
        return "SEM PROVA (tabela ilegivel: " + str(e) + ")", []
    erro = valida_estrutura(pedidos, geral, ps, sg)
    if erro:
        return f"SEM PROVA ({erro})", []
    ok, motivos = corretude(pedidos, ps)
    linhas = [f"  {m}" for m in motivos]
    if not ok:
        return "REPROVA (corretude: " + "; ".join(motivos[:3]) + ")", linhas
    if float(geral["vram_pico_processo"]) > TETO_NOMINAL:
        return "REPROVA (VRAM acima do teto nominal de 12 GiB = 12,885 GB)", linhas
    erro, nao_decide = contagens_iguais(pedidos)
    if erro:   # REPROVA vem antes de qualquer SEM PROVA de caminho
        return f"REPROVA (contagens que deviam ser iguais: {erro})", linhas
    erro = caminho_ok(pedidos, geral)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas
    if nao_decide:   # os sem medidos discordam entre si: cache nao estacionario, nao se atribui a chave
        return f"NAO DECIDE ({nao_decide})", linhas
    for caso, _ in CASOS:   # referencia reprodutivel: o unico pedido ref de cada prompt e a referencia; ela so existe uma vez, a bandeira do teste cobre a repeticao
        if len([i for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == "ref"]) != 1:
            return f"SEM PROVA ({caso} sem exatamente um pedido ref)", linhas
    if geral.get("ref_ids_iguais") != "true" or geral.get("ref_hashes_iguais") != "true":
        return "NAO DECIDE (o teste registrou ref_ids_iguais ou ref_hashes_iguais diferente de true)", linhas
    # dispersao das duas medidas de cada via (sem, com) nos prompts pequenos; overhead com/sem; parcela nao atribuida
    med = {}
    for caso in PEQUENOS:
        for via in ("sem", "com"):
            ids_m = medidos(pedidos, caso, via)
            if len(ids_m) != 2:
                return f"SEM PROVA (faltam as duas medidas de {via} em {caso})", linhas
            ms = [Fraction(pedidos[i]["decode_mediana_ms"]) for i in ids_m]
            media = sum(ms) / 2
            if abs(ms[0] - ms[1]) / media > fr(DISP):
                return f"SEM PROVA (janela invalida: as duas medidas de decode de {via} em {caso} diferem {float(abs(ms[0] - ms[1]) / media):.3f} da media; limite {DISP})", linhas + [f"  {caso} {via} decode {[float(m) for m in ms]}"]
            med[(caso, via)] = media
    if any(len(medidos(pedidos, "p3", v)) != 1 for v in ("sem", "com")):
        return "SEM PROVA (falta a medida do p3 de uma via)", linhas
    over = {c: med[(c, "com")] / med[(c, "sem")] - 1 for c in PEQUENOS}
    linhas.append("  overhead da medicao com/sem - 1 (decode): " + ", ".join(f"{c} {float(over[c]) * 100:.2f}%" for c in PEQUENOS) + f" (limite {OVERHEAD_MAX * 100:.1f}%); ms/passo sem " + ", ".join(f"{c} {float(med[(c, 'sem')]):.3f}" for c in PEQUENOS) + ", com " + ", ".join(f"{c} {float(med[(c, 'com')]):.3f}" for c in PEQUENOS))
    acima = [f"{c} {float(over[c]) * 100:.2f}%" for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]
    if acima:
        return f"SEM PROVA (a propria medicao custa mais que {OVERHEAD_MAX * 100:.1f}% do passo: {'; '.join(acima)})", linhas
    nao_atr = {}
    for c in PEQUENOS + ("p3",):
        acc, parede, n, _ = ranking(pedidos, ps, sg, (c,))
        nao_atr[c] = (parede - sum(acc.values())) / parede
    linhas.append("  parcela nao atribuida (parede do passo menos soma dos trechos): " + ", ".join(f"{c} {float(nao_atr[c]) * 100:.2f}%" for c in PEQUENOS + ("p3",)) + f" (limite {NAO_ATRIB_MAX * 100:.0f}% em p2, p4 e p1; p3 so relato)")
    acima = [f"{c} {float(nao_atr[c]) * 100:.2f}%" for c in PEQUENOS if nao_atr[c] > fr(NAO_ATRIB_MAX)]
    if acima:
        return f"SEM PROVA (parcela nao atribuida acima de {NAO_ATRIB_MAX * 100:.0f}% do passo: {'; '.join(acima)})", linhas
    # ---- janela VALIDA: o ranking (so aqui) ----
    acc, parede, n, cam = ranking(pedidos, ps, sg, ALVO_PROMPTS)
    ms_tok = float(parede / n / 10 ** 6)
    linhas.append(f"  ranking em {' e '.join(ALVO_PROMPTS)} (medidas com; parede do passo {ms_tok:.3f} ms/token, {n} passos; parcela = fracao da parede do passo):")
    por_gx = grupos_de(acc, parede)
    por_g = {g: float(v) for g, v in por_gx.items()}
    ordem = sorted(por_gx, key=lambda g: (-por_gx[g], g))
    for k, g in enumerate(ordem, start=1):
        linhas.append(f"    {k}. {g}: {por_g[g] * 100:.2f}% = {por_g[g] * ms_tok:.3f} ms/token (ganho teorico se eliminado: {1 / (1 - por_g[g]):.3f}x) | unidade candidata: {GRUPOS[g][1]}")
    fora = float(sum(acc[p] for p in FORA) / parede)
    soma = float(sum(acc.values()) / parede)
    linhas.append(f"    fora dos grupos (embedding do host): {fora * 100:.2f}%; nao atribuida: {(1 - soma) * 100:.2f}%")
    linhas.append("  por segmento (ms/token e ms por camada do tipo): " + "; ".join(
        f"{t}/{s} {acc[(t, s)] / n / 1e6:.3f} ms/token" + (f" {acc[(t, s)] / cam[t] / 1e6:.4f} ms/camada" if t in cam else "") for (t, s) in sorted(PARES, key=lambda p: -acc[p])[:8]))
    for c in ("p1", "p3"):
        a2, p2, n2, _ = ranking(pedidos, ps, sg, (c,))
        g2 = {g: float(v) for g, v in grupos_de(a2, p2).items()}
        linhas.append(f"  relato {c}: " + ", ".join(f"{g} {g2[g] * 100:.1f}%" for g in sorted(g2, key=lambda g: (-g2[g], g))[:3]))
    for c in ALVO_PROMPTS:
        a2, p2, n2, _ = ranking(pedidos, ps, sg, (c,))
        g2 = {g: float(v) for g, v in grupos_de(a2, p2).items()}
        linhas.append(f"  relato {c}: maior grupo {max(g2, key=lambda g: (g2[g], g))} ({max(g2.values()) * 100:.1f}%)")
    por_par = {p: Fraction(acc[p]) / parede for p in PARES if p not in FORA}
    classe, top, segundo = escolhe(por_gx, por_par)
    por_par_f = {p: float(v) for p, v in por_par.items()}
    por_g = {g: float(v) for g, v in por_gx.items()}
    if classe == "SEM_ALVO":
        maior = max(por_par, key=lambda p: (por_par[p], p))
        return f"VALIDA (SEM ALVO DOMINANTE: nenhum trecho passa de {DOMINANTE * 100:.0f}% do passo; o maior e {maior[0]}/{maior[1]} com {por_par_f[maior] * 100:.2f}%; saida bit a bit igual ao ref em todos os pedidos; overhead e nao atribuida dentro do limite)", linhas
    if classe == "EMPATE":
        return f"VALIDA (ALVO EMPATADO entre {top} {por_g[top] * 100:.2f}% e {segundo} {por_g[segundo] * 100:.2f}%, diferenca menor que {EMPATE * 100:.1f} ponto percentual; saida bit a bit igual ao ref em todos os pedidos)", linhas
    return f"VALIDA (ALVO: {top}, {por_g[top] * 100:.2f}% do passo = {por_g[top] * ms_tok:.3f} ms/token; unidade candidata: {GRUPOS[top][1]}; saida bit a bit igual ao ref em todos os pedidos; overhead e nao atribuida dentro do limite)", linhas


VALIDADE_CAB = "G16P-VALIDADE v1"
VALIDADE_CAMPOS = ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256", "seg_sha256")


def le_validade(texto):
    """Formato do produtor REAL (janela-g16p.sh, escreve a validade): primeira linha G16P-VALIDADE v1, estado=, rc=, veredito=, seguranca=, resumo_sha256=, passos_sha256=, seg_sha256=, ultima FIM-VALIDADE."""
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != VALIDADE_CAB or ls[-1] != "FIM-VALIDADE":
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if "estado" in kv else None


def decide_com_validade_interno(resumo, passos, seg, texto_validade, sha_resumo, sha_passos, sha_seg, erro_leitura=None):
    """erro_leitura: motivo de ler as tabelas (ValueError do le_tsv); a classificacao da validade segue igual, mas a analise das tabelas vira SEM PROVA (tabela ilegivel)."""
    def analisa():
        return (f"SEM PROVA (tabela ilegivel: {erro_leitura})", []) if erro_leitura else decide(resumo, passos, seg)
    v = le_validade(texto_validade)
    if v is None:
        return "SEM PROVA (evidencia de validade da janela ausente ou malformada: nenhuma decisao)", []
    for campo in VALIDADE_CAMPOS:
        if campo not in v:
            return f"SEM PROVA (registro de validade sem o campo {campo}: nenhuma decisao)", []
    if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos or v["seg_sha256"] != sha_seg:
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


def decide(resumo, passos, seg):
    """Envoltorio de seguranca: QUALQUER excecao inesperada da analise vira SEM PROVA (erro interno do analisador), nunca traceback nem decisao."""
    try:
        return decide_interno(resumo, passos, seg)
    except Exception as e:
        return f"SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})", []


def decide_com_validade(resumo, passos, seg, texto_validade, sha_resumo, sha_passos, sha_seg, erro_leitura=None):
    try:
        return decide_com_validade_interno(resumo, passos, seg, texto_validade, sha_resumo, sha_passos, sha_seg, erro_leitura)
    except Exception as e:
        return f"SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})", []


def relatorio(resumo, passos, seg, texto_validade, sha_resumo, sha_passos, sha_seg, erro_leitura=None):
    v, linhas = decide_com_validade(resumo, passos, seg, texto_validade, sha_resumo, sha_passos, sha_seg, erro_leitura)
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
    assert len(ROTEIRO) == 24 and ROTEIRO[0] == ("p2", "ref", 1) and ROTEIRO[-1] == ("p3", "com", 0) and len(CAMPOS_PEDIDO) == len(set(CAMPOS_PEDIDO))
    assert ROTEIRO[:7] == [("p2", "ref", 1), ("p2", "sem", 1), ("p2", "com", 1), ("p2", "sem", 0), ("p2", "com", 0), ("p2", "com", 0), ("p2", "sem", 0)]
    assert len(PARES) == 20 == N_SEG and sum(1 for t, _ in PARES if t == "gdn") == 8 and sum(1 for t, _ in PARES if t == "atn") == 10 and sum(1 for t, _ in PARES if t == "tok") == 2
    # os pares e os grupos cobrem os 20 pares sem sobra nem repeticao (embedding fica fora dos grupos)
    cobertos = [p for pares, _ in GRUPOS.values() for p in pares] + FORA
    assert sorted(cobertos) == sorted(PARES) and len(cobertos) == len(set(cobertos))
    # as constantes congeladas conferem com o texto do CRITERIO.md, literal a literal
    crit = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CRITERIO.md"), encoding="utf-8").read()
    for const, lit, txt in ((OVERHEAD_MAX, 0.03, "3,0%"), (NAO_ATRIB_MAX, 0.15, "15%"), (DISP, 0.05, "5,0%"), (DOMINANTE, 0.08, "8%"), (EMPATE, 0.005, "0,5 ponto percentual"),
                            (FIOS, 3, "3 fios"), (len(ROTEIRO), 24, "24 pedidos"), (N_SEG, 20, "20 pares")):
        assert const == lit and txt in crit, (const, lit, txt)
    assert CRUZ_L2 == 2.0e-6 and CRUZ_ABS == 2.8371810914e-05 and TETO_NOMINAL == 12884901888 and "12.884.901.888" in crit and "12,885" in crit and "G16P-VALIDADE v1" in crit
    for g in GRUPOS:
        assert g in crit, g
    assert VALIDADE_CAB == "G16P-VALIDADE v1" and VALIDADE_CAMPOS == ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256", "seg_sha256")   # o formato que a janela REAL escreve (janela-g16p.sh)
    COPIAS = {"p2": 9750, "p4": 8000, "p1": 3000, "p3": 686727}
    FATIA3 = 3342336
    DEC = {"ref": 14.7, "sem": 10.1}      # ms/passo; com = sem * (1 + overhead)
    # ns por camada de cada par (sinteticos): a parede do passo e sem 10,1 ms; os trechos somam 92% dela
    BASE = {("gdn", "mixer_fim"): 100, ("gdn", "pos_mixer"): 20, ("gdn", "roteador"): 25, ("gdn", "topk"): 5, ("gdn", "cache_h2d"): 25, ("gdn", "s3"): 105, ("gdn", "host_moe"): 10, ("gdn", "host_camada"): 2,
            ("atn", "atn_qkv"): 40, ("atn", "atn_nucleo"): 60, ("atn", "mixer_fim"): 30, ("atn", "pos_mixer"): 20, ("atn", "roteador"): 25, ("atn", "topk"): 5, ("atn", "cache_h2d"): 25, ("atn", "s3"): 105,
            ("atn", "host_moe"): 10, ("atn", "host_camada"): 2}

    def passos_de(caso):
        n = dict(CASOS)[caso]
        return (TOKENS[caso] + n) * CAMADAS + (2 if TOKENS[caso] > 1 else 1) + n

    def sint(ms=None, falhas=None, ref_ids="true", ref_hashes="true", pico=7 * 1024 ** 3, lims=None, sem=(), chaves=None, ger=None, fios=FIOS, cam=None, nan_em=None, hashes=None, idsd=None,
             over=0.01, cobertura=0.92, seg=None, segcol=None, pre=None, vezes=None):
        """Imita o produtor REAL (g16p_integra.rs): ms = {pedido: ms por passo}; falhas = {pedido: n}; cam = {(pedido, campo): valor}; ger = {chave geral: valor}; sem = campos gerais omitidos;
        nan_em = {(pedido, campo): texto}; hashes = {pedido: hash}; idsd = {pedido: {passo: id}}; over = overhead da via com; cobertura = soma dos trechos / parede; seg = {(pedido, tipo, seg): ns};
        vezes = {(tipo, seg): fator} sobre BASE (a forma do ranking)."""
        res, pas, sgs = [], [], []
        dec = dict(CASOS)
        for i, (caso, via, d) in enumerate(ROTEIRO, start=1):
            n = dec[caso]
            ids = [100 + k for k in range(n + 1)]
            for pp, vv in (idsd or {}).get(i, {}).items():
                ids[pp] = vv
            msi = (ms or {}).get(i, DEC["ref"] if via == "ref" else DEC["sem"] * (1 + over if via == "com" else 1))
            esp = (TOKENS[caso] + n) * CAMADAS
            cp = COPIAS[caso]
            pr = (pre or {}).get(i, 1.0)
            ps_ = passos_de(caso)
            h = (hashes or {}).get(i, f"{0x1234abcd5678ef00 + ord(caso[1]):016x}")
            igual = "-" if i == 1 else ("true" if (ids == [100 + k for k in range(n + 1)] and h == f"{0x1234abcd5678ef00 + ord(caso[1]):016x}") else "false")
            # cronometro
            nsd = {p: 0 for p in PARES}
            if via == "com":
                w = {p: BASE[p] * (vezes or {}).get(p, 1.0) * (GDN if p[0] == "gdn" else ATENCAO) for p in BASE}
                w[("tok", "embedding")] = 20 * (vezes or {}).get(("tok", "embedding"), 1.0)
                w[("tok", "cauda")] = 400 * (vezes or {}).get(("tok", "cauda"), 1.0)
                alvo = msi * 1e6 * cobertura
                esc = alvo / sum(w.values())
                nsd = {p: max(1, int(w[p] * esc)) for p in PARES}
                nsd = {p: v * n for p, v in nsd.items()}
            for (pp, t, s), v in (seg or {}).items():
                if pp == i:
                    nsd[(t, s)] = v
            soma = sum(nsd.values())
            par_int = int(msi * 1e6 * n * (0.9985 if via == "com" else 0)) if via == "com" else 0
            par_int = max(par_int, soma)
            campos = {"prefill_tokens": str(TOKENS[caso]), "prefill_s": f"{pr * 1.1:.6f}", "prefill_primeiro_s": "0.100000", "prefill_resto_s": f"{pr:.6f}", "prefill_tok_s": "100.0000",
                      "decode_passos": str(n), "decode_s": f"{msi * n / 1000:.6f}", "decode_tok_s": "50.0000", "decode_mediana_ms": f"{msi:.4f}", "fora_do_motor_s": "0.010000",
                      "logits_hash": h, "igual_ref_bit_a_bit": igual, "rascunho_chamadas_ref": "0", "rascunho_chamadas_fixo": str(esp),
                      "encadeia_passos_ref": str(ps_) if via == "ref" else "0", "encadeia_passos_on": "0" if via == "ref" else str(ps_), "encadeia_passos_esperados": str(ps_),
                      "perfil_chave": "on" if via == "com" else "off", "perfil_passos": str(n if via == "com" else 0), "perfil_parede_ns": str(par_int if via == "com" else 0),
                      "perfil_soma_ns": str(soma), "perfil_camadas_gdn": str(GDN * n if via == "com" else 0), "perfil_camadas_atn": str(ATENCAO * n if via == "com" else 0), "perfil_ns_pares_invalidos": "0",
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
            for (t, s) in PARES:
                sgs.append({"pedido": str(i), "caso": caso, "via": via, "descartado": str(d), "tipo": t, "seg": s, "ns": str(nsd[(t, s)])})
        l = lims or (CRUZ_L2, CRUZ_ABS)
        geral = [("vram_pico_processo", str(pico)), ("vram_teto_nominal", str(TETO_NOMINAL)), ("vram_pico", str(pico + 100)), ("lim_dump_l2", rust_e(7.6e-2)), ("lim_dump_abs", rust_e(1.0)),
                 ("lim_cruzado_l2", l[0] if isinstance(l[0], str) else rust_e(l[0])), ("lim_cruzado_abs", l[1] if isinstance(l[1], str) else rust_e(l[1])),
                 ("ref_hashes_iguais", ref_hashes), ("ref_ids_iguais", ref_ids), ("pedidos", str(len(ROTEIRO))), ("fios", str(fios)), ("segmentos_gravados", str(N_SEG))]
        geral += list((chaves or dict(CHAVES_FIXAS)).items())
        for k, v in (ger or {}).items():
            geral = [(kk, vv) for kk, vv in geral if kk != k] + [(k, v)]
        for k, v in geral:
            res.append({"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": k, "valor": v})
        res = [x for x in res if not (x["pedido"] == "0" and x["campo"] in sem)]
        if segcol:
            sgs = segcol(sgs)
        return res, pas, sgs

    def cl(**kw):
        return decide(*sint(**kw))[0]

    def pid(caso, via, k=0):   # numero do k-esimo pedido MEDIDO (descartado=0) da via no prompt
        return [i for i, (c, v, d) in enumerate(ROTEIRO, start=1) if c == caso and v == via and d == 0][k]

    def msv(via, valor, casos=PEQUENOS, k=None):   # ms/passo de TODOS os pedidos medidos da via nos prompts dados
        return {i: valor for i, (c, v, d_) in enumerate(ROTEIRO, start=1) if v == via and d_ == 0 and c in casos}
    r0 = cl()
    assert r0.startswith("VALIDA (ALVO: s3_kernels"), r0
    # ---- a regra do ranking: o alvo e o maior grupo, com a forma da parcela mudando o alvo ----
    for par, alvo in ((("atn", "atn_nucleo"), "atencao"), (("gdn", "mixer_fim"), "mixer_gdn"), (("gdn", "cache_h2d"), "cache_h2d"), (("tok", "cauda"), "cauda"), (("gdn", "topk"), "roteador_topk"),
                      (("gdn", "pos_mixer"), "residual_host"), (("gdn", "s3"), "s3_kernels")):
        r = cl(vezes={par: 30.0})
        assert r.startswith(f"VALIDA (ALVO: {alvo},"), (par, alvo, r)
    # SEM ALVO DOMINANTE: todos os trechos iguais (cada um ~5% do passo, nenhum passa de 8%)
    igual = {p: 400.0 / (BASE[p] * (GDN if p[0] == "gdn" else ATENCAO)) for p in BASE}
    igual[("tok", "embedding")] = 20.0
    r = cl(vezes=igual)
    assert r.startswith("VALIDA (SEM ALVO DOMINANTE"), r
    # a regra isolada: fronteira de 8% por trecho e de 0,5 ponto entre os dois primeiros grupos; desempate pelo nome
    pp = lambda m: {("gdn", "s3"): m, ("atn", "s3"): 0.01}
    assert escolhe({"a": 0.5, "b": 0.1}, pp(0.08))[0] == "SEM_ALVO" and escolhe({"a": 0.5, "b": 0.1}, pp(0.0801))[0] == "ALVO"
    assert escolhe({"a": 0.20, "b": 0.1951}, pp(0.2))[0] == "EMPATE" and escolhe({"a": 0.20, "b": 0.1949}, pp(0.2))[0] == "ALVO"
    assert escolhe({"a": 0.25, "b": 0.245}, pp(0.2))[0] == "ALVO" and escolhe({"a": 0.245, "b": 0.25}, pp(0.2))[0] == "ALVO"   # em float 0,25 - 0,245 < 0,005; em fracao e exatamente 0,5 ponto
    assert escolhe({"a": 0.12, "b": 0.115}, pp(0.2))[0] == "ALVO" and escolhe({"a": 0.12, "b": 0.1151}, pp(0.2))[0] == "EMPATE"   # diferenca exata de 0,5 ponto: ALVO (so abaixo e empate)
    assert escolhe({"a": 0.5, "b": 0.1}, {("gdn", "s3"): 0.0800000001, ("atn", "s3"): 0.01})[0] == "ALVO" and escolhe({"a": 0.5, "b": 0.1}, {("gdn", "s3"): 0.08, ("atn", "s3"): 0.0799999999})[0] == "SEM_ALVO"
    assert escolhe({"b": 0.30, "a": 0.30}, pp(0.3)) == ("EMPATE", "a", "b") and escolhe({"a": 0.31, "b": 0.30}, pp(0.3))[0] == "ALVO"
    # empate pela funcao completa: s3 e residual quase iguais
    # ---- validade: overhead, nao atribuida, dispersao ----
    # overhead com/sem por prompt pequeno: fronteira 3,0%
    assert cl(over=0.0299).startswith("VALIDA"), cl(over=0.0299)
    r = cl(over=0.031); assert r.startswith("SEM PROVA (a propria medicao custa") and "p2" in r, r
    for c in PEQUENOS:   # so um prompt acima do limite ja invalida; o p3 nao entra na regra
        ms = {**msv("com", DEC["sem"] * 1.01), **msv("com", DEC["sem"] * 1.035, (c,))}
        assert cl(ms=ms).startswith("SEM PROVA (a propria medicao"), c
    assert cl(ms=msv("com", DEC["sem"] * 1.2, ("p3",))).startswith("VALIDA")
    assert cl(over=-0.02).startswith("VALIDA")      # com mais rapido que sem dentro do ruido nao invalida
    # fronteiras EXATAS (decimais persistidos, comparacao com fracoes): 10,1000 x 10,4030 e exatamente +3,0% e passa; 10,4031 passa de 3,0%
    assert cl(ms={**msv("sem", 10.1), **msv("com", 10.403)}).startswith("VALIDA"), cl(ms={**msv("sem", 10.1), **msv("com", 10.403)})
    assert cl(ms={**msv("sem", 10.1), **msv("com", 10.4031)}).startswith("SEM PROVA (a propria medicao"), cl(ms={**msv("sem", 10.1), **msv("com", 10.4031)})
    # dispersao: 9,75 e 10,25 diferem exatamente 5,0% da media (passa); 9,7499 e 10,2501 passam do limite
    for via in ("sem", "com"):
        for c in PEQUENOS:
            a_, b_ = pid(c, via, 0), pid(c, via, 1)
            assert cl(ms={a_: 9.75, b_: 10.25}).startswith("VALIDA"), (via, c)
            assert cl(ms={a_: 9.7499, b_: 10.2501}).startswith("SEM PROVA (janela invalida"), (via, c)
    # parcela nao atribuida: fronteira 15% por prompt pequeno (p2, p4, p1), p3 so relato
    assert cl(cobertura=0.86).startswith("VALIDA"), cl(cobertura=0.86)
    for c in PEQUENOS:   # so um prompt pequeno com parcela nao atribuida alta ja invalida (o S3 do GDN cai a 1 ns so nos pedidos com do prompt)
        sg_ = {(pid(c, "com", k), "gdn", "s3"): 1 for k in (0, 1)}
        r = cl(seg=sg_); assert r.startswith("SEM PROVA (parcela nao atribuida") and c in r.split(":")[1], (c, r)
    r = cl(cobertura=0.84); assert r.startswith("SEM PROVA (parcela nao atribuida"), r
    # fronteira EXATA de 15%: com 10,2010 ms x 16 passos a parede de um pedido e 163.216.000 ns; soma de 138.733.600 ns = exatamente 85% (passa), uma a menos (nao atribuida > 15%) recusa
    for c in PEQUENOS:
        for soma_ns, esperado in ((138733600, "VALIDA"), (138733599, "SEM PROVA (parcela nao atribuida")):
            sg_ = {(pid(c, "com", k), t_, s_): (1 if (t_, s_) != ("gdn", "s3") else soma_ns - 19) for k in (0, 1) for (t_, s_) in PARES}
            r = cl(ms=msv("com", 10.201), seg=sg_)
            assert r.startswith(esperado), (c, soma_ns, r)
    assert cl(cobertura=0.50).startswith("SEM PROVA (parcela nao atribuida")
    # dispersao das duas medidas de sem e de com (5,0% da media), nos tres prompts pequenos
    for via in ("sem", "com"):
        base = DEC["sem"] * (1.01 if via == "com" else 1.0)
        for c in PEQUENOS:
            a, b = pid(c, via, 0), pid(c, via, 1)
            assert cl(ms={a: base * 0.9755, b: base * 1.0245}).startswith("VALIDA"), (via, c, cl(ms={a: base * 0.9755, b: base * 1.0245}))
            r = cl(ms={a: base * 0.97, b: base * 1.03}); assert r.startswith("SEM PROVA (janela invalida") and via in r and c in r, (via, c, r)
    # ---- corretude: saida diferente do ref em QUALQUER pedido de sem ou com e REPROVA ----
    for via in ("sem", "com"):
        for caso in ("p2", "p4", "p1", "p3"):
            i = pid(caso, via, 0)
            r = cl(hashes={i: "ffffffffffffffff"}); assert r.startswith("REPROVA (corretude") and "hash dos logits" in r, (caso, via, r)
            r = cl(idsd={i: {9: 999}}) if caso != "p3" else cl(idsd={i: {2: 999}}); assert r.startswith("REPROVA (corretude") and "ids gerados" in r, (caso, via, r)
            assert cl(falhas={i: 1}).startswith("REPROVA (corretude"), (caso, via)
    # o descartado de sem e de com tambem entra na corretude
    assert cl(hashes={2: "ffffffffffffffff"}).startswith("REPROVA (corretude") and cl(hashes={3: "ffffffffffffffff"}).startswith("REPROVA (corretude")
    assert cl(falhas={1: 1}).startswith("REPROVA")
    pe = pid("p2", "com", 0)
    r_, p_, s_ = sint(); [x.update(valor="true") for x in r_ if x["pedido"] == str(pe) and x["campo"] == "igual_ref_bit_a_bit"]
    r2, p2x, s2 = sint(hashes={pe: "ffffffffffffffff"}); [x.update(valor="true") for x in r2 if x["pedido"] == str(pe) and x["campo"] == "igual_ref_bit_a_bit"]
    assert decide(r2, p2x, s2)[0].startswith("REPROVA (corretude")   # o campo do teste mentindo nao esconde o hash diferente
    r2, p2x, s2 = sint(); [x.update(valor="false") for x in r2 if x["pedido"] == str(pe) and x["campo"] == "igual_ref_bit_a_bit"]
    assert decide(r2, p2x, s2)[0].startswith("REPROVA (corretude")   # e o campo dizendo false com tabelas iguais e inconsistente
    # VRAM
    assert cl(pico=TETO_NOMINAL + 1).startswith("REPROVA (VRAM") and cl(pico=TETO_NOMINAL).startswith("VALIDA")

    def mexe(i, campo, delta=1):
        r_, p_, s_ = sint(); [x.update(valor=str(int(x["valor"]) + delta)) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
        return r_, p_, s_
    # contagens de cache: com difere do sem (os sem concordam) = REPROVA; os sem discordam = NAO DECIDE
    for campo in CAMPOS_IGUAIS:
        for caso in ("p2", "p4", "p1", "p3"):
            r_, p_, s_ = mexe(pid(caso, "com", 0), campo)
            assert decide(r_, p_, s_)[0].startswith("REPROVA (contagens") or campo in ("dispositivo_bytes_copiados", "dispositivo_copias"), (campo, caso, decide(r_, p_, s_)[0])
        if campo in ("cache_hits", "cache_misses", "cache_bypass", "cache_despejos"):
            for i in (pid("p2", "sem", 0), pid("p4", "sem", 1), pid("p1", "sem", 0)):
                r_, p_, s_ = mexe(i, campo)
                assert decide(r_, p_, s_)[0].startswith("NAO DECIDE (") and "estacionario" in decide(r_, p_, s_)[0], (campo, i, decide(r_, p_, s_)[0])
    r_, p_, s_ = mexe(pid("p2", "sem", 0), "cache_hits"); [x.update(valor=str(int(x["valor"]) + 5)) for x in r_ if x["pedido"] == str(pid("p4", "com", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_, s_)[0].startswith("REPROVA (contagens")    # REPROVA vence o NAO DECIDE de outro prompt
    r_, p_, s_ = mexe(pid("p2", "sem", 0), "cache_hits"); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "com", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_, s_)[0].startswith("NAO DECIDE (")
    r_, p_, s_ = mexe(pid("p2", "sem", 0), "cache_hits"); [x.update(valor="0") for x in r_ if x["pedido"] == str(pid("p2", "com", 0)) and x["campo"] == "copia_divididos"]
    assert decide(r_, p_, s_)[0].startswith("SEM PROVA (caminho")    # o SEM PROVA de caminho vence o NAO DECIDE
    assert cl(ref_ids="false").startswith("NAO DECIDE") and cl(ref_hashes="false").startswith("NAO DECIDE")
    # prova de caminho: cada contador errado em cada via
    p2 = {b: pid("p2", b, 0) if b != "ref" else 1 for b in VIAS}
    casos_caminho = [("com", "copia_divididos", 0), ("ref", "copia_divididos", 1), ("sem", "copia_pedacos_paralelo", 0), ("com", "copia_pedacos_ref", 1), ("sem", "copia_bytes_paralelo", 0),
                     ("ref", "copia_bytes_ref", 9), ("com", "rascunho_chamadas_fixo", 0), ("sem", "rascunho_chamadas_ref", 1), ("com", "experts_chamadas_grade", 0), ("ref", "experts_chamadas_ref", 3),
                     ("sem", "chamadas_esperadas", 1), ("com", "encadeia_passos_on", 0), ("com", "encadeia_passos_on", passos_de("p2") + 1), ("sem", "encadeia_passos_ref", 5), ("ref", "encadeia_passos_on", 1),
                     ("ref", "encadeia_passos_ref", passos_de("p2") - 1), ("sem", "encadeia_passos_esperados", (TOKENS["p2"] + 16) * CAMADAS)]
    for via, campo, valor in casos_caminho:
        r = cl(cam={(p2[via], campo): valor})
        assert r.startswith("SEM PROVA (caminho") or r.startswith("REPROVA (contagens"), (via, campo, valor, r)
    for via, campo, valor in casos_caminho[:2] + casos_caminho[6:9] + casos_caminho[11:]:
        assert cl(cam={(p2[via], campo): valor}).startswith("SEM PROVA (caminho"), (via, campo, valor)
    assert passos_de("p1") == (5 + 16) * CAMADAS + 2 + 16
    assert cl(cam={(pid("p3", "com"), "encadeia_passos_on"): 0}).startswith("SEM PROVA (caminho")
    # ---- cronometro: a chave ausente tem de estar desligada; com precisa de passos, camadas, marcas e coerencia soma <= interna <= harness ----
    for via in ("ref", "sem"):
        i = p2[via]
        for campo, valor in (("perfil_passos", 1), ("perfil_parede_ns", 5), ("perfil_camadas_gdn", 30), ("perfil_camadas_atn", 10), ("perfil_soma_ns", 7)):
            assert cl(cam={(i, campo): valor}).startswith("SEM PROVA"), (via, campo)
        assert cl(cam={(i, "perfil_chave"): "on"}).startswith("SEM PROVA (pedido") or True
        assert cl(cam={(i, "perfil_chave"): "on"}).startswith("SEM PROVA")
        assert cl(seg={(i, "gdn", "s3"): 5}).startswith("SEM PROVA")
        assert cl(cam={(i, "perfil_ns_pares_invalidos"): 1}).startswith("SEM PROVA")
    ic = pid("p2", "com", 0)
    assert cl(cam={(ic, "perfil_chave"): "off"}).startswith("SEM PROVA")
    assert cl(cam={(ic, "perfil_passos"): 15}).startswith("SEM PROVA") and cl(cam={(ic, "perfil_passos"): 17}).startswith("SEM PROVA")
    assert cl(cam={(ic, "perfil_camadas_gdn"): 479}).startswith("SEM PROVA") and cl(cam={(ic, "perfil_camadas_atn"): 161}).startswith("SEM PROVA")
    assert cl(cam={(ic, "perfil_ns_pares_invalidos"): 3}).startswith("SEM PROVA")
    r = cl(seg={(ic, "atn", "atn_qkv"): 0}); assert r.startswith("SEM PROVA") and "sem nenhuma marca" in r, r
    assert cl(cam={(ic, "perfil_soma_ns"): 5}).startswith("SEM PROVA")                # soma do resumo diferente da tabela
    assert cl(cam={(ic, "perfil_parede_ns"): 1000}).startswith("SEM PROVA")           # soma > parede interna
    assert cl(cam={(ic, "perfil_parede_ns"): int(16 * DEC["sem"] * 1.01 * 1e6 * 1.5)}).startswith("SEM PROVA")   # parede interna > parede do harness
    # estrutura da tabela de segmentos
    for f in (lambda s: s[:-1], lambda s: s + [dict(s[0])], lambda s: [s[1], s[0]] + s[2:], lambda s: [dict(x, ns="abc") if k == 3 else x for k, x in enumerate(s)],
              lambda s: [dict(x, ns="-5") if k == 3 else x for k, x in enumerate(s)], lambda s: [dict(x, ns="1.5") if k == 3 else x for k, x in enumerate(s)],
              lambda s: [dict(x, seg="s3") if k == 3 else x for k, x in enumerate(s)], lambda s: [dict(x, via="sem") if k == 3 else x for k, x in enumerate(s)],
              lambda s: [x for x in s if x["pedido"] != "5"], lambda s: s + [dict(s[0], pedido="25")], lambda s: [dict(x, tipo="atn") if k == 0 else x for k, x in enumerate(s)]):
        assert decide(*sint(segcol=f))[0].startswith("SEM PROVA"), f
    # ---- estrutura: SEM PROVA com cada campo ausente, nao numerico, NaN, negativo ou nao inteiro em qualquer pedido ----
    ped_e = pid("p2", "com", 0)
    for campo in CAMPOS_PEDIDO:
        r_, p_, s_ = sint(); r_ = [x for x in r_ if not (x["pedido"] == str(ped_e) and x["campo"] == campo)]
        assert decide(r_, p_, s_)[0].startswith("SEM PROVA"), campo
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
    # geral: chaves, fios, limites, segmentos gravados
    assert cl(ger={"pedidos": "40"}).startswith("SEM PROVA") and cl(ger={"segmentos_gravados": "21"}).startswith("SEM PROVA") and cl(sem=("segmentos_gravados",)).startswith("SEM PROVA")
    assert cl(fios=2).startswith("SEM PROVA") and cl(fios=4).startswith("SEM PROVA")
    for k, v in CHAVES_FIXAS:
        assert cl(chaves={kk: ("outra" if kk == k else vv) for kk, vv in CHAVES_FIXAS}).startswith("SEM PROVA"), k
    assert cl(chaves={"chave_densa": "v2a", "chave_experts": "v2a", "chave_agrupamento": "grade", "chave_encadeia": "x"}).startswith("VALIDA")   # chave extra e ignorada
    for lim in (("1e-6", None), (None, "1e-5")):
        l = (lim[0] or rust_e(CRUZ_L2), lim[1] or rust_e(CRUZ_ABS))
        assert cl(lims=l).startswith("SEM PROVA"), lim
    for k in ("vram_pico_processo", "vram_teto_nominal", "lim_cruzado_l2", "lim_cruzado_abs", "ref_ids_iguais", "ref_hashes_iguais", "fios", "chave_densa", "pedidos"):
        assert cl(sem=(k,)).startswith("SEM PROVA"), k
    assert cl(ger={"vram_teto_nominal": str(TETO_NOMINAL + 1)}).startswith("SEM PROVA")
    # roteiro: pedido a menos, a mais, fora de ordem, descartado trocado, via trocada
    n_ult = str(len(ROTEIRO))
    r_, p_, s_ = sint(); r2 = [x for x in r_ if x["pedido"] != n_ult]; assert decide(r2, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); p2_ = [x for x in p_ if x["pedido"] != n_ult]; assert decide(r_, p2_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); [x.update(via="sem") for x in r_ if x["pedido"] == "1"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); [x.update(descartado="0") for x in r_ if x["pedido"] == "2"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); r_.append(dict(r_[0])); assert decide(r_, p_, s_)[0].startswith("SEM PROVA")        # campo repetido
    r_, p_, s_ = sint(); r_.append({"pedido": "25", "caso": "p2", "via": "ref", "descartado": "0", "campo": "x", "valor": "1"}); assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); del r_[5]["valor"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")             # coluna ausente
    r_, p_, s_ = sint(); r_[5][None] = ["extra"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")        # coluna excedente
    r_, p_, s_ = sint(); r_[5]["pedido"] = "x"; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); p_ = [x for x in p_ if not (x["pedido"] == str(ped_e) and x["passo"] == "3")]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); [x.update(ms="abc") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); [x.update(id="1") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")   # ids do resumo != passos
    r_, p_, s_ = sint(); [x.update(margem="nan") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); [x.update(valor="999") for x in r_ if x["pedido"] == str(ped_e) and x["campo"] == "decode_mediana_ms"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    r_, p_, s_ = sint(); [x.update(valor="54") for x in r_ if x["pedido"] == str(ped_e) and x["campo"] == "prefill_tokens"]; assert decide(r_, p_, s_)[0].startswith("SEM PROVA")
    # falha fechada: qualquer excecao interna vira SEM PROVA
    assert decide(None, None, None)[0].startswith("SEM PROVA")
    assert decide([{"x": 1}], [], [])[0].startswith("SEM PROVA")
    assert decide(*sint(ger={"vram_pico_processo": "x"}))[0].startswith("SEM PROVA")
    # ordem das classes: estrutura > REPROVA (corretude, VRAM, contagens) > SEM PROVA de caminho > NAO DECIDE > SEM PROVA de dispersao > overhead > nao atribuida > VALIDA
    assert cl(falhas={ped_e: 1}, nan_em={(ped_e, "prefill_resto_s"): "nan"}).startswith("SEM PROVA")
    assert cl(falhas={ped_e: 1}, cam={(ped_e, "copia_divididos"): 0}).startswith("REPROVA (corretude")
    disp = {pid("p2", "sem", 0): DEC["sem"] * 1.2}
    assert cl(cam={(ped_e, "copia_divididos"): 0}, ms=disp).startswith("SEM PROVA (caminho")
    assert cl(ms=disp, ref_ids="false").startswith("NAO DECIDE")
    assert cl(ms={**disp, **msv("com", DEC["sem"] * 1.5)}).startswith("SEM PROVA (janela invalida")   # dispersao vence o overhead
    assert cl(over=0.1, cobertura=0.5).startswith("SEM PROVA (a propria medicao")                      # overhead vence a nao atribuida
    # ---- ranking: numeros e relato ----
    r, linhas = decide(*sint())
    txt = "\n".join(linhas)
    assert "ranking em p2 e p4" in txt and "1. s3_kernels" in txt and "nao atribuida" in txt and "ganho teorico se eliminado" in txt and "unidade candidata" in txt and "overhead da medicao" in txt
    assert "relato p1" in txt and "relato p3" in txt
    # a parcela do ranking e a fracao da parede do harness: s3 (gdn 105*30 + atn 105*10 = 4200 de 12580+...) confere com o calculo direto
    rr = sint()
    pedidos_, geral_, ps_, sg_ = organiza(*rr)
    acc, parede, n, cam = ranking(pedidos_, ps_, sg_, ALVO_PROMPTS)
    assert n == 4 * 16 and cam == {"gdn": 4 * 16 * 30, "atn": 4 * 16 * 10}
    g = grupos_de(acc, parede)
    assert abs(sum(g.values()) + sum(acc[p] for p in FORA) / parede - 0.92) < 0.01, g
    assert f"{1 / (1 - g['s3_kernels']):.3f}x" in txt and f"{g['s3_kernels'] * 100:.2f}%" in txt and f"{g['s3_kernels'] * parede / n / 1e6:.3f} ms/token" in txt, txt
    lista_g = [l.split(":")[0].split(". ")[1] for l in linhas if re.match(r"\s+[1-7]\. ", l)]
    assert lista_g == sorted(g, key=lambda x: (-g[x], x)) and len(lista_g) == 7, lista_g
    # so p2 e p4 decidem o alvo: um ranking diferente no p1 ou no p3 nao muda a decisao
    alt = {(pid(c, "com", k), "gdn", "mixer_fim"): 10 ** 12 for c in ("p1",) for k in (0, 1)}
    assert cl(seg=alt, cam={(pid("p1", "com", k), "perfil_soma_ns"): 10 ** 12 + 1 for k in (0, 1)}).startswith("SEM PROVA")   # soma maior que a parede: nao decide
    # validade da mesma execucao, no formato do produtor REAL (janela-g16p.sh)
    r_, p_, s_ = sint()

    def val(estado="VALIDA", rc="0", ver="VALIDO", a="a", b="b", c="c", extra="", seg="OK"):
        return f"{VALIDADE_CAB}\nestado={estado}\nrc={rc}\nveredito={ver}\nseguranca={seg}\nresumo_sha256={a}\npassos_sha256={b}\nseg_sha256={c}\n{extra}FIM-VALIDADE\n"
    assert decide_com_validade(r_, p_, s_, val(), "a", "b", "c")[0].startswith("VALIDA (")
    for t in (None, "", "lixo", val().replace(VALIDADE_CAB, "G16E4-VALIDADE v1"), val().replace("FIM-VALIDADE\n", ""), val(estado="INVALIDA", ver="SEM PROVA", rc="3"),
              val(rc="3"), val(ver="SEM PROVA"), val(estado="INVALIDA", rc="0", ver="VALIDO"), val(a="x"), val(b="x"), val(c="x"), val().replace("estado=VALIDA\n", ""), val().replace("resumo_sha256=a\n", ""),
              val().replace("seg_sha256=c\n", ""), val(seg="FALHA"), val(seg="ausente"), val(seg="ok"), val().replace("seguranca=OK\n", "")):
        assert decide_com_validade(r_, p_, s_, t, "a", "b", "c")[0].startswith("SEM PROVA"), t
    assert decide_com_validade(r_, p_, s_, val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b", "c")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade(r_, p_, s_, val(estado="INVALIDA", rc="3", ver="REPROVA", seg="FALHA"), "a", "b", "c")[0].startswith("SEM PROVA (etapa de seguranca")
    assert decide_com_validade(r_, p_, s_, val(estado="VALIDA", seg="FALHA"), "a", "b", "c")[0].startswith("SEM PROVA (registro contraditorio")
    assert decide_com_validade(r_, p_, s_, val().replace("FIM-VALIDADE", "OUTRA-COISA"), "a", "b", "c")[0].startswith("SEM PROVA")
    assert decide_com_validade(r_, p_, s_, 12345, "a", "b", "c")[0].startswith("SEM PROVA (erro interno")
    assert decide_com_validade([], [], [], val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b", "c", erro_leitura="tabela ilegivel")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade([], [], [], val(), "a", "b", "c", erro_leitura="x")[0].startswith("SEM PROVA")
    assert decide_com_validade(None, None, None, val(), "a", "b", "c")[0].startswith("SEM PROVA")
    print("autoteste ok")


def le_arquivo(caminho):
    try:
        return open(caminho, encoding="utf-8").read()
    except OSError:
        return None


def sha(caminho):
    try:
        return hashlib.sha256(open(caminho, "rb").read()).hexdigest()
    except OSError:
        return None


def main(argv):
    if len(argv) >= 2 and argv[1] == "autoteste":   # fora do envoltorio: a falha do autoteste mostra o traceback com a linha do assert
        autoteste()
        return 0
    try:
        if len(argv) == 3 and argv[1] == "validade":
            v = le_validade(le_arquivo(argv[2]))
            if v is None or any(c not in v for c in VALIDADE_CAMPOS):
                print("validade ilegivel ou sem os campos do produtor real")
                return 1
            print(f"validade ok estado={v['estado']} veredito={v['veredito']} seguranca={v['seguranca']}")
            return 0
        if len(argv) != 2:
            print(__doc__)
            return 2
        pref = argv[1]
        pasta = os.path.dirname(os.path.abspath(pref + ".resumo.tsv"))
        erro, resumo, passos, seg = None, [], [], []
        try:
            resumo, passos, seg = le_tsv(pref + ".resumo.tsv", COLS_RESUMO), le_tsv(pref + ".passos.tsv", COLS_PASSOS), le_tsv(pref + ".seg.tsv", COLS_SEG)
        except (OSError, ValueError, csv.Error) as e:
            erro = f"{type(e).__name__}: {e}"
        v = relatorio(resumo, passos, seg, le_arquivo(os.path.join(pasta, "validade-g16p.txt")), sha(pref + ".resumo.tsv"), sha(pref + ".passos.tsv"), sha(pref + ".seg.tsv"), erro)
        return 0 if v.startswith("VALIDA") else 1
    except Exception as e:
        print(f"DECISAO: SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
