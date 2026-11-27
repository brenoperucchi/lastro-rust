#!/usr/bin/env python3
"""G16 eventos CUDA por kernel do S3 do decode com LASTRO_ENCADEIA=on: aplica a regra CONGELADA (CRITERIO.md) as tabelas do teste g16s_integra (quatro vias na mesma execucao: ref, sem, com e fila; 4 prompts;
cronometro por segmento ligado em sem, com e fila; eventos CUDA por kernel do S3 atras de LASTRO_EVENT_PROFILE em com (on) e em fila (a stream segurada no inicio do S3 ate o host soltar: tempo PURO de cada kernel)).
Decide a VALIDADE da janela e, so se ela for valida, G_puro, L (residuo do span depois do kernel puro, max(0, SP - G_puro); nao e tempo do host) e a classe do gargalo (kernels, lancamento, host/descida ou nada). Derivado de analisa-g16p.py. Uso:
  analisa-g16s.py <prefixo>      (le <prefixo>.resumo.tsv, .passos.tsv, .seg.tsv e .evt.tsv e, na MESMA pasta, validade-g16s.txt escrito pelo roteiro no fim da janela;
                                  so decide se a validade da mesma execucao for coerente e os hashes das quatro tabelas baterem)
  analisa-g16s.py validade <arquivo>   (confere que o arquivo tem o formato do produtor real: usado por test-janela-g16s.sh contra a validade que a janela de verdade escreve)
  analisa-g16s.py autoteste
Nenhuma constante da regra vem do dado. Falha FECHADA: tabela ausente, ilegivel, com celula nao numerica, NaN ou fora do roteiro e SEM PROVA, nunca VALIDA. Qualquer excecao inesperada vira SEM PROVA.
Aritmetica: toda comparacao de decisao e feita em fracoes exatas (Fraction) sobre inteiros e decimais persistidos; float so aparece no relato."""
import sys, csv, os, re, hashlib, statistics, itertools
from fractions import Fraction

VIAS = ("ref", "sem", "com", "queue")
EVT_LANES = ("com", "queue")                                       # as vias com eventos CUDA por kernel (com = on, fila = a stream segurada)
CASOS = [("p2", 16), ("p4", 16), ("p1", 16), ("p3", 4)]          # (prompt, passos de decode), na ordem do roteiro
TOKENS = {"p2": 53, "p4": 37, "p1": 5, "p3": 2217}               # tokens de prompt (dumps do G-1)
PEQUENOS = ("p2", "p4", "p1")                                    # entram na validade (overhead, dispersao)
ALVO_PROMPTS = ("p2", "p4")                                      # a decisao usa so estes (os da meta da etapa 4); p1 e p3 so relato
CAMADAS = 40
ATENCAO = 10
GDN = CAMADAS - ATENCAO
FIOS = 3
SEQ_PEQUENO = [("ref", 1), ("sem", 1), ("com", 1), ("queue", 1), ("sem", 0), ("com", 0), ("queue", 0), ("queue", 0), ("com", 0), ("sem", 0)]   # (via, descartado)
SEQ_P3 = [("ref", 1), ("sem", 0), ("com", 0), ("queue", 0)]
ROTEIRO = []
for _c, _d in CASOS:
    for _v, _x in (SEQ_P3 if _c == "p3" else SEQ_PEQUENO):
        ROTEIRO.append((_c, _v, _x))                              # (caso, via, descartado) do pedido 1 a 34
# os 20 pares (tipo, segmento) do cronometro por segmento, na ordem da tabela de segmentos (tipo gdn, atn, tok; segmentos na ordem do modulo perfil_seg)
SEGS_ORDEM = ("embedding", "mixer_fim", "atn_qkv", "atn_nucleo", "pos_mixer", "roteador", "topk", "cache_h2d", "s3", "host_moe", "host_camada", "cauda")
VALE = {"gdn": ("mixer_fim", "pos_mixer", "roteador", "topk", "cache_h2d", "s3", "host_moe", "host_camada"),
        "atn": ("mixer_fim", "atn_qkv", "atn_nucleo", "pos_mixer", "roteador", "topk", "cache_h2d", "s3", "host_moe", "host_camada"),
        "tok": ("embedding", "cauda")}
PARES = [(t, s) for t in ("gdn", "atn", "tok") for s in SEGS_ORDEM if s in VALE[t]]
# as 11 etapas (kernels) do S3 na ordem de lancamento (modulo event_profile): 4 fases dos experts em grade, 6 kernels do shared, moe_soma
STAGES = ("exp_gate_up", "exp_silu", "exp_down", "exp_acc", "sh_gate", "sh_up", "sh_silu", "sh_down", "sh_router", "sh_router_mul", "sum")
NET = len(STAGES)         # 11
TRANSITIONS = NET - 1     # 10 transicoes entre etapas adjacentes por S3 (a folga da primeira etapa e zero: nao ha kernel antes dela); derivado de STAGES, nao uma constante solta
EV_PER_LAYER = 2 * NET   # 22 eventos gravados por S3 (antes e depois de cada kernel)
# --- limites da VALIDADE e da regra de decisao (CRITERIO.md 3 e 4, congelados antes dos dados) ---
OVERHEAD_MAX = 0.03       # M(com)/M(sem) - 1 por prompt pequeno (p2, p4, p1) <= 3,0% (3,0% passa); acima = SEM PROVA (os eventos perturbam o que medem)
DISP = 0.05               # as duas medidas de uma via (sem, com) em um prompt pequeno diferem entre si ate 5,0% da media (5,0% passa); senao SEM PROVA (janela invalida)
TOL_SUM_NS = 1000        # tolerancia da soma dos intervalos contra a parede do S3: 1000 ns por camada (resolucao do evento CUDA, ~0,5 us, mais o relogio do host)
TOL_IDENT_NS = 25         # tolerancia da identidade span = soma dos gpu + soma das folgas: 25 ns por camada (so o arredondamento para ns de 22 leituras, no maximo 11 ns)
KERNELS_MIN = Fraction(1, 2)   # G_puro/parede do S3 >= 50% (50% passa): o tempo puro dos kernels e a maior parte do S3
QUEUE_GAP_MAX = Fraction(1, 20)    # via fila: a folga total (GPU parada com a fila cheia) <= 5% do span MAIS o piso por transicao abaixo (o limite passa); acima, a retencao nao encheu a fila e G_puro nao e puro
QUEUE_GAP_FLOOR_NS = 1000          # piso da folga da via fila: 1000 ns por transicao entre etapas (TRANSITIONS por camada), MARGEM DE SANIDADE escolhida pelo projeto, so de relogio do DISPOSITIVO: 2 vezes a resolucao aproximada (~0,5 us) documentada para o intervalo de cuEventElapsedTime (a folga sai de uma unica chamada), sem margem extra para o custo de gravacao (fica no dado); o relogio do host NAO entra nesta regra; escolhido pela resolucao e nao pelo dado; o dado do harness (368,6 ns por transicao) foi visto ANTES e motivou rever a regra, nao determinou o valor
# message template of the queue lane gap sanity rule (English text, formatted at the single failure point; the caller prefixes it with the operational marker SEM PROVA)
QUEUE_GAP_MESSAGE = "request {i} ({case} queue lane): total gap {F} ns above {pct}% of the span ({SP} ns) plus {floor} ns x {transitions} transitions x {layers} layers (exact limit {limit} ns, largest integer gap accepted at this span {max_ok} ns): queue lane sanity violated (the gap should stay near the resolution floor), G_puro is not pure"
GP_KERNEL_MAX = Fraction(11, 10)    # G_puro de cada kernel <= 1,10 x G_normal do mesmo kernel (1,10 passa) mais a tolerancia TOL_GP_NS por camada: a retencao so atrasa o inicio da GPU, o kernel nao pode ficar mais lento
GP_TOTAL_MAX = Fraction(21, 20)     # G_puro total (soma dos 11 kernels) <= 1,05 x G_normal total (1,05 passa) mais a tolerancia TOL_GP_NS por camada e por kernel
TOL_GP_NS = 500                     # 500 ns por camada (e por kernel): a resolucao do evento CUDA (~0,5 us) nos kernels de poucos us
DOMINANTE = 0.08          # um componente do S3 so e alvo se passar de 8% do passo (8% nao passa; o mesmo limite da unidade de re-perfil)
TETO_NOMINAL = 12 * 1024 ** 3     # 12.884.901.888 B = 12,885 GB, o teto do PLANO.md da G16 (secao 5): reprova se o pico passar
CRUZ_L2 = 2.0e-6          # limite cruzado do harness (so relato; a regra e bit a bit)
CRUZ_ABS = 2.8371810914e-05
EVT_INT_FIELDS = ("evt_steps", "evt_layers", "evt_recorded", "evt_resolved", "evt_lost", "evt_s3_wall_ns", "evt_span_ns", "evt_descent_ns", "evt_sum_gpu_ns", "evt_sum_gap_ns")
QUEUE_FIELDS = ("evt_queue_held", "evt_queue_released", "evt_queue_failures", "evt_queue_order_ok", "evt_queue_order_violation", "evt_queue_order_missing")   # contadores da retencao da stream e da evidencia causal de ordem (marca de liberacao x primeiro evento do S3): so a via fila os tem diferentes de zero
CAMPOS_INTEIROS = ("dispositivo_copias", "dispositivo_bytes_copiados", "cache_hits", "cache_misses", "cache_bypass", "cache_despejos", "cache_bytes_transferidos",
                   "copia_pedacos_ref", "copia_pedacos_paralelo", "copia_bytes_ref", "copia_bytes_paralelo", "copia_divididos",
                   "rascunho_chamadas_ref", "rascunho_chamadas_fixo", "experts_chamadas_ref", "experts_chamadas_grade", "chamadas_esperadas",
                   "encadeia_passos_ref", "encadeia_passos_on", "encadeia_passos_esperados",
                   "perfil_passos", "perfil_parede_ns", "perfil_soma_ns", "perfil_camadas_gdn", "perfil_camadas_atn", "perfil_ns_pares_invalidos") + EVT_INT_FIELDS + QUEUE_FIELDS
CAMPOS_PEDIDO = ("decode_mediana_ms", "decode_passos", "prefill_tokens", "prefill_s", "prefill_resto_s", "ids_gerados", "logits_hash", "cruzado_l2_max", "cruzado_abs_max", "falhas",
                 "div_passo", "div_gap", "igual_ref_bit_a_bit", "perfil_chave", "evt_key") + CAMPOS_INTEIROS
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
COLS_EVT = ["request", "case", "lane", "discarded", "stage", "gpu_ns", "gap_ns", "launches"]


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


def organiza(resumo, passos, seg, evt):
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
    ev = {}
    for r in evt:
        linha_ok(r, COLS_EVT)
        ev.setdefault(int(r["request"]), []).append((r["stage"], r["gpu_ns"], r["gap_ns"], r["launches"], r["case"], r["lane"], int(r["discarded"])))
    return pedidos, geral, ps, sg, ev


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


def ev_of_request(ev, i):
    """{etapa: (gpu_ns, gap_ns, lanc)} do pedido ou None se a tabela de eventos dele nao e exatamente as 11 etapas na ordem, com inteiros."""
    pl = ev.get(i, [])
    if [e for (e, _, _, _, _, _, _) in pl] != list(STAGES):
        return None
    v = [(inteiro(g), inteiro(f), inteiro(n)) for (_, g, f, n, _, _, _) in pl]
    return None if any(None in t for t in v) else dict(zip(STAGES, v))


EVT_KEY = {"ref": "off", "sem": "off", "com": "on", "queue": "queue"}   # LASTRO_EVENT_PROFILE de cada via


def valida_estrutura(pedidos, geral, ps, sg, ev):
    """None se o roteiro e as tabelas estao completos e coerentes; senao o motivo (vira SEM PROVA)."""
    if sorted(pedidos) != list(range(1, len(ROTEIRO) + 1)):
        return "pedidos diferentes do roteiro congelado"
    if set(ps) != set(range(1, len(ROTEIRO) + 1)):
        return "tabela de passos com pedidos diferentes do roteiro congelado (extra, 0 ou ausente)"
    if set(sg) != set(range(1, len(ROTEIRO) + 1)):
        return "tabela de segmentos com pedidos diferentes do roteiro congelado (extra, 0 ou ausente)"
    if set(ev) != set(range(1, len(ROTEIRO) + 1)):
        return "tabela de eventos com pedidos diferentes do roteiro congelado (extra, 0 ou ausente)"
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
        if d["perfil_chave"] != ("off" if via == "ref" else "on"):
            return f"pedido {i} ({caso} {via}): perfil_chave {d['perfil_chave']!r} diferente do esperado"
        if inteiro(d["perfil_soma_ns"]) != soma:
            return f"pedido {i}: perfil_soma_ns do resumo diferente da soma da tabela de segmentos"
        passos, par, cg, ca = (inteiro(d[k]) for k in ("perfil_passos", "perfil_parede_ns", "perfil_camadas_gdn", "perfil_camadas_atn"))
        if via == "ref":
            if (soma, passos, par, cg, ca) != (0, 0, 0, 0, 0):
                return f"pedido {i} ({caso} {via}): o cronometro contou sem a chave (soma {soma}, passos {passos}, parede {par}, camadas {cg} e {ca}): a chave ausente nao esta desligada"
        else:
            if passos != n or cg != GDN * n or ca != ATENCAO * n:
                return f"pedido {i} ({caso} {via}): passos cronometrados {passos} e camadas {cg} e {ca} diferentes do esperado ({n}, {GDN * n}, {ATENCAO * n})"
            if inteiro(d["perfil_ns_pares_invalidos"]) != 0:
                return f"pedido {i} ({caso} {via}): ha tempo em pares (tipo, seg) que nao existem ({d['perfil_ns_pares_invalidos']})"
            nulos = [f"{t}/{s}" for (t, s), v in nsd.items() if v == 0]
            if nulos:
                return f"pedido {i} ({caso} {via}): segmento sem nenhuma marca ({', '.join(nulos[:3])}): instrumentacao ausente"
            ext = parede_externa_ns(pl)
            if ext is None or not (soma <= par <= ext + 100 * n):
                return f"pedido {i} ({caso} {via}): soma dos trechos {soma} ns, parede interna {par} ns e parede do harness {ext} ns incoerentes (esperado soma <= interna <= harness)"
        if via == "ref" and inteiro(d["perfil_ns_pares_invalidos"]) != 0:
            return f"pedido {i}: perfil_ns_pares_invalidos diferente de zero fora das vias com cronometro"
        # eventos por kernel do S3
        if any((c, v, x) != (caso, via, desc) for (_, _, _, _, c, v, x) in ev.get(i, [])):
            return f"pedido {i}: tabela de eventos com caso, via ou descartado diferente"
        evd = ev_of_request(ev, i)
        if evd is None:
            return f"pedido {i}: tabela de eventos nao e exatamente as {NET} etapas na ordem, com inteiros"
        sg_gpu, sg_gap = sum(g for g, _, _ in evd.values()), sum(f for _, f, _ in evd.values())
        if d["evt_key"] != EVT_KEY[via]:
            return f"pedido {i} ({caso} {via}): evt_key {d['evt_key']!r} diferente do esperado ({EVT_KEY[via]!r})"
        if inteiro(d["evt_sum_gpu_ns"]) != sg_gpu or inteiro(d["evt_sum_gap_ns"]) != sg_gap:
            return f"pedido {i}: evt_sum_gpu_ns ou evt_sum_gap_ns do resumo diferente da soma da tabela de eventos"
        ec = {k: inteiro(d[k]) for k in EVT_INT_FIELDS}
        fl = {k: inteiro(d[k]) for k in QUEUE_FIELDS}
        if via not in EVT_LANES:
            if any(ec.values()) or any(g or f or q for g, f, q in evd.values()) or any(fl.values()):
                return f"pedido {i} ({caso} {via}): os eventos ou a retencao contaram sem a chave (a chave ausente nao esta desligada)"
        elif ec["evt_steps"] != n or ec["evt_layers"] != CAMADAS * n:
            return f"pedido {i} ({caso} {via}): passos com eventos {ec['evt_steps']} e camadas {ec['evt_layers']} diferentes do esperado ({n}, {CAMADAS * n})"
        # a retencao da stream: so na via fila, em TODA camada e sem falha (sem suporte a cuStreamWaitValue32 ou erro de alocacao e de enfileiramento = SEM PROVA, nunca se segue sem o controle)
        if via == "queue":
            if fl["evt_queue_failures"] != 0:
                return f"pedido {i} ({caso} fila): {fl['evt_queue_failures']} falhas da retencao da stream (sem suporte a operacoes de memoria da stream, alocacao ou enfileiramento): a via fila nao tem o controle"
            if (fl["evt_queue_held"], fl["evt_queue_released"]) != (CAMADAS * n, CAMADAS * n):
                return f"pedido {i} ({caso} fila): a stream foi retida em {fl['evt_queue_held']} e solta em {fl['evt_queue_released']} camadas (esperado {CAMADAS * n} em cada)"
        elif any(fl.values()):
            return f"pedido {i} ({caso} {via}): a retencao da stream contou fora da via fila (retidas {fl['evt_queue_held']}, liberadas {fl['evt_queue_released']}, falhas {fl['evt_queue_failures']}, ordem ok {fl['evt_queue_order_ok']}, violacoes {fl['evt_queue_order_violation']}, sem marca {fl['evt_queue_order_missing']})"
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
    if inteiro(geral.get("stages_recorded")) != NET:
        return "stages_recorded do teste diferente do congelado"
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
    NAO DECIDE (nao e culpa da instrumentacao); so se os `sem` concordam e o `com` ou o `fila` difere o motivo e REPROVA (a chave do perfil mexeu no cache)."""
    nd = None
    for caso, _ in CASOS:
        refs = {k: {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, "sem")} for k in CAMPOS_IGUAIS}
        instavel = [k for k in CAMPOS_IGUAIS if len(refs[k]) != 1]
        if instavel:
            k = instavel[0]
            nd = nd or f"{caso}: {k} difere entre os pedidos sem medidos ({sorted(v for v in refs[k] if v is not None)}): o cache nao esta estacionario"
            continue
        for k in CAMPOS_IGUAIS:
            for v_evt in EVT_LANES:
                outro = {inteiro(pedidos[i][k]) for i in medidos(pedidos, caso, v_evt)}
                if outro and outro != refs[k]:
                    return f"{caso}: {k} de {v_evt} ({sorted(v for v in outro if v is not None)}) difere do sem ({sorted(v for v in refs[k] if v is not None)})", None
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



def events_resolved(pedidos, ev):
    """None se, em TODO pedido das vias com eventos (`com` e `fila`), os eventos gravados foram todos resolvidos e nenhum se perdeu; senao o motivo."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        if via not in EVT_LANES:
            continue
        d = pedidos[i]
        cam = CAMADAS * dict(CASOS)[caso]
        reg, res, per = (inteiro(d[k]) for k in ("evt_recorded", "evt_resolved", "evt_lost"))
        esp = EV_PER_LAYER * cam
        if (reg, res, per) != (esp, esp, 0):
            return f"pedido {i} ({caso} {via}): eventos registrados {reg}, resolvidos {res} e perdidos {per} (esperado {esp}, {esp} e 0): evento perdido ou nao resolvido"
    return None


def stages_ok(pedidos, ev):
    """None se, em TODO pedido `com` e `fila`, cada uma das 11 etapas teve um lancamento por S3 e algum tempo de GPU, e a folga da primeira etapa e zero (nao ha kernel antes dela); senao o motivo."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        if via not in EVT_LANES:
            continue
        cam = CAMADAS * dict(CASOS)[caso]
        for k, (e, (g, f, q)) in enumerate(ev_of_request(ev, i).items()):
            if q != cam:
                return f"pedido {i} ({caso} {via}): etapa {e} com {q} lancamentos (esperado {cam}, um por S3)"
            if g == 0:
                return f"pedido {i} ({caso} {via}): etapa {e} sem nenhum tempo de GPU: marca ausente"
            if k == 0 and f != 0:
                return f"pedido {i} ({caso} {via}): a primeira etapa {e} tem folga {f} (esperado 0: nao ha kernel antes dela)"
    return None


def sum_vs_wall(pedidos, ps, sg, ev):
    """None se, em TODO pedido `com` e `fila`: (gpu + folga) <= parede do S3 do host + tolerancia; descida cronometrada <= parede do S3 (sem tolerancia); |span - (gpu + folga)| <= tolerancia da identidade; a parede do S3 dos eventos cabe dentro do trecho S3 do
    cronometro por segmento (as marcas estao aninhadas, sem tolerancia) e dentro da parede do harness; senao o motivo."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        if via not in EVT_LANES:
            continue
        d = pedidos[i]
        cam = CAMADAS * dict(CASOS)[caso]
        G, F, P, SP = (inteiro(d[k]) for k in ("evt_sum_gpu_ns", "evt_sum_gap_ns", "evt_s3_wall_ns", "evt_span_ns"))
        if P == 0:
            return f"pedido {i} ({caso} {via}): parede do S3 dos eventos zero"
        if G + F > P + TOL_SUM_NS * cam:
            return f"pedido {i} ({caso} {via}): soma dos intervalos (gpu {G} + folga {F} ns) acima da parede do S3 ({P} ns) mais a tolerancia de {TOL_SUM_NS * cam} ns"
        if abs(SP - (G + F)) > TOL_IDENT_NS * cam:
            return f"pedido {i} ({caso} {via}): span {SP} ns diferente de gpu + folga ({G + F} ns) por mais que a tolerancia de {TOL_IDENT_NS * cam} ns"
        nsd = ns_do_pedido(sg, i)
        if P > nsd[("gdn", "s3")] + nsd[("atn", "s3")]:
            return f"pedido {i} ({caso} {via}): parede do S3 dos eventos ({P} ns) maior que o trecho s3 do cronometro por segmento ({nsd[('gdn', 's3')] + nsd[('atn', 's3')]} ns)"
        ext = parede_externa_ns(ps[i])
        if ext is None or P > ext:
            return f"pedido {i} ({caso} {via}): parede do S3 dos eventos ({P} ns) maior que a parede do harness ({ext} ns)"
        D = inteiro(d["evt_descent_ns"])
        if D > P:
            return f"pedido {i} ({caso} {via}): descida cronometrada ({D} ns) maior que a parede do S3 dos eventos ({P} ns): a descida fica dentro da parede (sem tolerancia)"
    return None


CLASSES = {
    "KERNELS": ("O TEMPO PURO DOS KERNELS DOMINA O S3", "fusao H3 dos kernels do S3 (menos kernels e menos bytes lidos: reduz G_puro, o tempo dos kernels com a fila cheia); o grafo H2 age sobre L (o preparo e a latencia de lancamento dentro do span), nao sobre G_puro"),
    "LANCAMENTO": ("O RESIDUO DENTRO DO SPAN DOMINA O S3 (L: preparo e lancamento do host e folga entre marcas, estavel sem o custo dos eventos e sem a folga de base)", "grafo CUDA H2 do S3 (um lancamento por S3 em vez de um por kernel: ataca L, a espera de lancamento que a GPU faminta sofre); a fusao H3 tambem corta lancamentos, mas o dado aponta L, nao G_puro"),
    "HOST": ("O QUE FICA FORA DO SPAN (entrada, descida e espera) DOMINA O S3", "nem fusao H3 nem grafo H2: a entrada (tabela, primeiro lancamento) e a descida unica (baixa_varias e a espera); outra unidade, por exemplo trazer a soma residual para a GPU ou sobrepor a descida"),
    "NADA": ("NENHUM COMPONENTE DO S3 PASSA DE 8% DO PASSO", "nada: o S3 nao e alvo de fusao nem de grafo"),
}


def classify(Gp, L, O, P, W):
    """A regra de decisao (CRITERIO.md 4), em fracoes exatas. Gp = G_puro (soma do tempo dos kernels do S3 com a stream segurada e a fila cheia, via fila, escalada ao numero de camadas da via com), L = max(0, span da via com
    - G_puro) (residuo do span depois do kernel puro, nao tempo do host: preparo e latencia de lancamento com a GPU faminta mais o que mais couber ali), O = max(0, P - span) (fora do span: entrada, descida e espera), P = parede do S3 no host (via com),
    W = parede do passo (harness), tudo em ns nos mesmos prompts. Em ordem: NADA se nenhum dos tres componentes (Gp, L, O) passa de 8% do passo (8% nao passa); KERNELS se Gp/P >= 1/2 (50% passa); senao o maior
    entre L e O (L no empate) decide: se nao passa de 8% do passo, NADA; L >= O = LANCAMENTO; senao HOST."""
    Gp, L, O, P, W = (Fraction(x) for x in (Gp, L, O, P, W))
    lim = fr(DOMINANTE)
    if max(Gp / W, L / W, O / W) <= lim:
        return "NADA"
    if Gp >= KERNELS_MIN * P:
        return "KERNELS"
    m = L if L >= O else O
    if m / W <= lim:
        return "NADA"
    return "LANCAMENTO" if L >= O else "HOST"


def sums(pedidos, ps, ev, casos, via):
    """Para as medidas da `via` (com ou fila) dos `casos`: dict com P, G, F, D, SP, W (paredes do harness em ns, Fraction), passos, camadas e GPU/folga/lancamentos por etapa."""
    a = {"P": 0, "G": 0, "F": 0, "D": 0, "SP": 0, "W": Fraction(0), "passos": 0, "cam": 0, "gpu": {e: 0 for e in STAGES}, "folga": {e: 0 for e in STAGES}, "launches": {e: 0 for e in STAGES}}
    for caso in casos:
        for i in medidos(pedidos, caso, via):
            d = pedidos[i]
            for k, c in (("P", "evt_s3_wall_ns"), ("G", "evt_sum_gpu_ns"), ("F", "evt_sum_gap_ns"), ("D", "evt_descent_ns"), ("SP", "evt_span_ns"), ("passos", "evt_steps"), ("cam", "evt_layers")):
                a[k] += inteiro(d[c])
            a["W"] += parede_externa_ns(ps[i])
            for e, (g, f, q) in ev_of_request(ev, i).items():
                a["gpu"][e] += g
                a["folga"][e] += f
                a["launches"][e] += q
    return a


def components(pedidos, ps, ev, casos):
    """Os componentes da decisao nos `casos`: G_puro (via fila, escalado as camadas da via com), L = max(0, span com - G_puro), O = max(0, P com - span com), P, W e os passos da via com."""
    ac, af, asm = sums(pedidos, ps, ev, casos, "com"), sums(pedidos, ps, ev, casos, "queue"), sums(pedidos, ps, ev, casos, "sem")
    Gp = Fraction(af["G"], af["cam"]) * ac["cam"]
    P, SP = Fraction(ac["P"]), Fraction(ac["SP"])
    L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)
    base_gap = Fraction(af["F"], af["cam"]) * ac["cam"]            # folga de base: o custo entre marcas MEDIDO com a stream segurada (via fila), escalado as camadas da via com
    event_cost = max(Fraction(0), ac["W"] - asm["W"])               # custo dos proprios eventos: parede do passo com menos sem, nos mesmos prompts (so o que passa de zero)
    return {"ac": ac, "af": af, "Gp": Gp, "L": L, "O": O, "P": P, "SP": SP, "W": ac["W"], "n": ac["passos"], "base_gap": base_gap, "event_cost": event_cost, "interval_delta": Fraction(ac["G"]) - Gp, "com_gap": Fraction(ac["F"])}


def variants(c):
    """As quatro leituras da decisao, fixadas ANTES dos dados (CRITERIO.md 4.1): crua; sem o custo dos eventos (P' = P - D, L' = max(0, L - D), W' = W - D, D = parede com - parede sem, so se > 0); sem a folga de base da
    via fila (L'' = max(0, L - base_gap)); sem os dois. Devolve {nome: classe}. A classe so vale se as quatro coincidem."""
    Gp, L, O, P, W, base_gap, D = c["Gp"], c["L"], c["O"], c["P"], c["W"], c["base_gap"], c["event_cost"]
    Pd, Wd = max(P - D, Fraction(1)), max(W - D, Fraction(1))
    return {"crua": classify(Gp, L, O, P, W),
            "sem o custo dos eventos": classify(Gp, max(Fraction(0), L - D), O, Pd, Wd),
            "sem a folga de base": classify(Gp, max(Fraction(0), L - base_gap), O, P, W),
            "sem os dois": classify(Gp, max(Fraction(0), L - D - base_gap), O, Pd, Wd)}


def validate_queue(pedidos, ev):
    """None se a via fila e um controle valido: em TODO pedido fila (1) a descida cronometrada no host e pelo menos o span menos a tolerancia da soma por camada (com a stream segurada a GPU so comeca depois de
    `descent_start`, entao o span roda dentro da descida; se a descida for menor, a descida e incoerente com o span: so COERENCIA, nao prova; a prova causal e a ordem marca x primeiro evento, acima) e (2) a folga total fica em ate 5% do span mais 1000 ns por transicao (TRANSITIONS por camada) e por camada (so SANIDADE: a folga e o custo de gravar o
    evento e fica perto de zero com ou sem retencao); e, nos prompts da decisao, G_puro de cada kernel e o total ficam em ate 1,10 e 1,05 vezes o G normal (via com) mais a tolerancia por camada (a retencao so
    atrasa o inicio da GPU; kernel mais lento invalida G_puro); senao o motivo."""
    for i, (caso, via, _) in enumerate(ROTEIRO, start=1):
        if via != "queue":
            continue
        d = pedidos[i]
        # (0) EVIDENCIA CAUSAL por camada retida (revisao 297): a marca de liberacao e gravada numa stream de controle ociosa e CONFIRMADA (cuEventQuery, dentro do prazo) ANTES de o HOST escrever o valor que solta a barreira (a stream de controle nao escreve a palavra); o primeiro evento do S3 NAO pode
        # anteceder essa marca. Violacao = a GPU comecou antes da liberacao (a retencao nao segurou a fila); marca indisponivel ou contagem diferente das camadas = sem prova. A desigualdade da descida abaixo e so coerencia.
        nlayers_o = inteiro(d["evt_layers"])
        ok_o, violation_o, missing_o = inteiro(d["evt_queue_order_ok"]), inteiro(d["evt_queue_order_violation"]), inteiro(d["evt_queue_order_missing"])
        if violation_o != 0:
            return f"pedido {i} ({caso} fila): o primeiro evento do S3 antecede a marca de liberacao em {violation_o} camadas: a GPU comecou antes da liberacao da barreira, a retencao nao segurou a fila"
        if missing_o != 0:
            return f"pedido {i} ({caso} fila): marca de liberacao ou evento indisponivel em {missing_o} camadas: sem evidencia causal da ordem"
        if ok_o != nlayers_o:
            return f"pedido {i} ({caso} fila): a ordem da liberacao foi conferida em {ok_o} de {nlayers_o} camadas: sem evidencia causal em todas"
        F, SP, D = inteiro(d["evt_sum_gap_ns"]), inteiro(d["evt_span_ns"]), inteiro(d["evt_descent_ns"])
        cam = CAMADAS * dict(CASOS)[caso]
        if D < SP - TOL_SUM_NS * cam:
            return f"pedido {i} ({caso} fila): descida {D} ns abaixo do span {SP} ns menos a tolerancia de {TOL_SUM_NS * cam} ns: descida incoerente com o span"
        gap_limit = QUEUE_GAP_MAX * SP + QUEUE_GAP_FLOOR_NS * TRANSITIONS * cam
        if Fraction(F) > gap_limit:
            return QUEUE_GAP_MESSAGE.format(i=i, case=caso, F=F, pct=f"{float(QUEUE_GAP_MAX) * 100:.0f}", SP=SP, floor=QUEUE_GAP_FLOOR_NS, transitions=TRANSITIONS, layers=cam, limit=str(gap_limit) if gap_limit.denominator == 1 else f"{gap_limit.numerator}/{gap_limit.denominator} (= {float(gap_limit):.3f})", max_ok=gap_limit.numerator // gap_limit.denominator)
    gn, gp = {e: 0 for e in STAGES}, {e: 0 for e in STAGES}
    cn = cp = 0
    for caso in ALVO_PROMPTS:
        for i in medidos(pedidos, caso, "com"):
            cn += inteiro(pedidos[i]["evt_layers"])
            for e, (g, _, _) in ev_of_request(ev, i).items():
                gn[e] += g
        for i in medidos(pedidos, caso, "queue"):
            cp += inteiro(pedidos[i]["evt_layers"])
            for e, (g, _, _) in ev_of_request(ev, i).items():
                gp[e] += g
    if cn == 0 or cp == 0:
        return "sem camadas medidas nas vias com e fila nos prompts da decisao"
    for e in STAGES:
        pk, nk = Fraction(gp[e], cp), Fraction(gn[e], cn)   # ns por camada
        if pk > GP_KERNEL_MAX * nk + TOL_GP_NS:
            return f"G_puro do kernel {e} ({float(pk):.0f} ns por camada) acima de {float(GP_KERNEL_MAX):.2f} x o normal ({float(nk):.0f} ns por camada) mais {TOL_GP_NS} ns: a retencao deixou o kernel mais lento"
    pt, nt = Fraction(sum(gp.values()), cp), Fraction(sum(gn.values()), cn)
    if pt > GP_TOTAL_MAX * nt + TOL_GP_NS * NET:
        return f"G_puro total ({float(pt):.0f} ns por camada) acima de {float(GP_TOTAL_MAX):.2f} x o normal ({float(nt):.0f} ns por camada) mais {TOL_GP_NS * NET} ns"
    return None


def decide_interno(resumo, passos, seg, evt):
    try:
        pedidos, geral, ps, sg, ev = organiza(resumo, passos, seg, evt)
    except (ValueError, KeyError) as e:
        return "SEM PROVA (tabela ilegivel: " + str(e) + ")", []
    erro = valida_estrutura(pedidos, geral, ps, sg, ev)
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
    # dispersao das duas medidas de cada via (sem, com, fila) nos prompts pequenos
    med = {}
    for caso in PEQUENOS:
        for via in ("sem", "com", "queue"):
            ids_m = medidos(pedidos, caso, via)
            if len(ids_m) != 2:
                return f"SEM PROVA (faltam as duas medidas de {via} em {caso})", linhas
            ms = [Fraction(pedidos[i]["decode_mediana_ms"]) for i in ids_m]
            media = sum(ms) / 2
            if abs(ms[0] - ms[1]) / media > fr(DISP):
                return f"SEM PROVA (janela invalida: as duas medidas de decode de {via} em {caso} diferem {float(abs(ms[0] - ms[1]) / media):.3f} da media; limite {DISP})", linhas + [f"  {caso} {via} decode {[float(m) for m in ms]}"]
            med[(caso, via)] = media
    if any(len(medidos(pedidos, "p3", v)) != 1 for v in ("sem", "com", "queue")):
        return "SEM PROVA (falta a medida do p3 de uma via)", linhas
    # eventos: todos resolvidos, nenhum perdido, uma etapa por lancamento
    erro = events_resolved(pedidos, ev) or stages_ok(pedidos, ev)
    if erro:
        return f"SEM PROVA (eventos: {erro})", linhas
    # a soma dos intervalos nao passa da parede do trecho
    erro = sum_vs_wall(pedidos, ps, sg, ev)
    if erro:
        return f"SEM PROVA (intervalos incoerentes com a parede: {erro})", linhas
    # overhead dos eventos com/sem
    over = {c: med[(c, "com")] / med[(c, "sem")] - 1 for c in PEQUENOS}
    linhas.append("  overhead dos eventos com/sem - 1 (decode): " + ", ".join(f"{c} {float(over[c]) * 100:.2f}%" for c in PEQUENOS) + f" (limite {OVERHEAD_MAX * 100:.1f}%); ms/passo sem " + ", ".join(f"{c} {float(med[(c, 'sem')]):.3f}" for c in PEQUENOS) + ", com " + ", ".join(f"{c} {float(med[(c, 'com')]):.3f}" for c in PEQUENOS))
    acima = [f"{c} {float(over[c]) * 100:.2f}%" for c in PEQUENOS if over[c] > fr(OVERHEAD_MAX)]
    if acima:
        return f"SEM PROVA (os proprios eventos custam mais que {OVERHEAD_MAX * 100:.1f}% do passo: {'; '.join(acima)})", linhas
    # o controle da fila cheia: folga ~0 e G_puro nao maior que o G normal (so depois de os eventos, as somas e o overhead estarem validos)
    erro = validate_queue(pedidos, ev)
    if erro:
        return f"SEM PROVA (controle da fila cheia: {erro})", linhas
    linhas.append("  via fila (controle, a stream segurada ate o host soltar): ms/passo " + ", ".join(f"{c} {float(med[(c, 'queue')]):.3f}" for c in PEQUENOS) + " (so relato: a via fila e mais lenta por construcao, a GPU espera a fila)")
    # ---- janela VALIDA: a decisao (so aqui) ----
    c = components(pedidos, ps, ev, ALVO_PROMPTS)
    Gp, L, O, P, SP, W, n, ac, af = c["Gp"], c["L"], c["O"], c["P"], c["SP"], c["W"], c["n"], c["ac"], c["af"]
    classe = classify(Gp, L, O, P, W)
    vars_ = variants(c)
    ms_tok = float(W / n / 10 ** 6)
    linhas.append(f"  decisao em {' e '.join(ALVO_PROMPTS)} (medidas com e fila; parede do passo {ms_tok:.3f} ms/token, {n} passos):")
    linhas.append(f"    S3 (parede no host, via com): {float(P / n / 10 ** 6):.3f} ms/token = {float(P / W) * 100:.2f}% do passo")
    linhas.append(f"    G_puro (kernels com a fila cheia, via fila): {float(Gp / P) * 100:.2f}% do S3 = {float(Gp / n / 10 ** 6):.3f} ms/token | L = max(0, SP - G_puro) (residuo dentro do span, com o piso em zero; o residuo ASSINADO R = SP - G_puro vale {float((SP - Gp) / n / 10 ** 6):.3f} ms/token; nao e tempo do host, e o que sobra do span da via com depois do kernel puro): {float(L / P) * 100:.2f}% = {float(L / n / 10 ** 6):.3f} ms/token | O (fora do span: entrada, descida, espera): {float(O / P) * 100:.2f}% = {float(O / n / 10 ** 6):.3f} ms/token")
    linhas.append(f"    descida unica (baixa_varias, parede no host, via com; inclui a espera da fila): {float(Fraction(ac['D']) / n / 10 ** 6):.3f} ms/token = {float(Fraction(ac['D']) / P) * 100:.2f}% do S3")
    linhas.append(f"    tetos teoricos (nao promessa): eliminar todo o L {float(W / (W - L)):.3f}x do passo; eliminar o span inteiro (SP da via com, {float(SP / n / 10 ** 6):.3f} ms/token) {float(W / (W - SP)):.3f}x do passo")
    interval_delta, with_gap, base_gap, event_cost = c["interval_delta"], c["com_gap"], c["base_gap"], c["event_cost"]
    linhas.append(f"    L em partes: (i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) {float(interval_delta / n / 10 ** 6):.4f} ms/token = {float(interval_delta / P) * 100:.2f}% do S3 | (ii) folga entre marcas: via com {float(with_gap / n / 10 ** 6):.4f} ms/token, via fila (base, com a GPU segurada) {float(base_gap / n / 10 ** 6):.4f} ms/token | (iii) residuo ASSINADO R = SP - G_puro = (i) + (ii da via com) = {float((SP - Gp) / n / 10 ** 6):.4f} ms/token (dentro da tolerancia da identidade); L = max(0, R) = {float(L / n / 10 ** 6):.4f} ms/token (piso {"APLICADO: R negativo vira zero" if SP < Gp else "nao aplicado"})")
    linhas.append(f"    custo dos proprios eventos (parede do passo com menos sem, nos mesmos prompts): {float(event_cost / n / 10 ** 6):.4f} ms/token = {float(event_cost / W) * 100:.2f}% do passo; classes por leitura: " + ", ".join(f"{k} {v}" for k, v in vars_.items()))
    linhas.append("    por kernel (ms/token de G_puro | ms/token de G normal | ms/token de delta do intervalo ini->fim, com menos fila | lancamentos por token | fracao do S3 de G_puro): " + "; ".join(
        f"{e} {float(Fraction(af['gpu'][e], af['cam']) * ac['cam'] / n / 10 ** 6):.4f} | {float(Fraction(ac['gpu'][e]) / n / 10 ** 6):.4f} | {float(max(Fraction(0), Fraction(ac['gpu'][e]) - Fraction(af['gpu'][e], af['cam']) * ac['cam']) / n / 10 ** 6):.4f} | {ac['launches'][e] / n:.0f} | {float(Fraction(af['gpu'][e], af['cam']) * ac['cam'] / P) * 100:.2f}%" for e in STAGES))
    for c_ in ("p1", "p3"):
        c2 = components(pedidos, ps, ev, (c_,))
        linhas.append(f"  relato {c_}: G_puro/parede do S3 {float(c2['Gp'] / c2['P']) * 100:.1f}%, L {float(c2['L'] / c2['P']) * 100:.1f}%, O {float(c2['O'] / c2['P']) * 100:.1f}%, classe {classify(c2['Gp'], c2['L'], c2['O'], c2['P'], c2['W'])}")
    for c_ in ALVO_PROMPTS:
        c2 = components(pedidos, ps, ev, (c_,))
        linhas.append(f"  relato {c_}: G_puro/parede do S3 {float(c2['Gp'] / c2['P']) * 100:.1f}%, L {float(c2['L'] / c2['P']) * 100:.1f}%, classe {classify(c2['Gp'], c2['L'], c2['O'], c2['P'], c2['W'])}")
    if len(set(vars_.values())) != 1:
        return "NAO DECIDE (a classe depende do custo dos proprios eventos ou da folga de base: " + ", ".join(f"{k} {v}" for k, v in vars_.items()) + "; so vale uma classe estavel nas quatro leituras)", linhas
    nome, candidate = CLASSES[classe]
    return f"VALIDA ({nome}: G_puro/parede do S3 {float(Gp / P) * 100:.2f}%, L {float(L / P) * 100:.2f}%, fora do span {float(O / P) * 100:.2f}%; classe {classe}; candidata: {candidate}; saida bit a bit igual ao ref em todos os pedidos; overhead dentro do limite; controle da fila cheia valido)", linhas


VALIDADE_CAB = "G16S-VALIDADE v1"
VALIDADE_CAMPOS = ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256")


def le_validade(texto):
    """Formato do produtor REAL (janela-g16s.sh, escreve a validade): primeira linha G16S-VALIDADE v1, estado=, rc=, veredito=, seguranca=, resumo_sha256=, passos_sha256=, seg_sha256=, evt_sha256=, ultima FIM-VALIDADE."""
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != VALIDADE_CAB or ls[-1] != "FIM-VALIDADE":
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if "estado" in kv else None


def decide_com_validade_interno(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura=None):
    """erro_leitura: motivo de ler as tabelas (ValueError do le_tsv); a classificacao da validade segue igual, mas a analise das tabelas vira SEM PROVA (tabela ilegivel)."""
    def analisa():
        return (f"SEM PROVA (tabela ilegivel: {erro_leitura})", []) if erro_leitura else decide(resumo, passos, seg, evt)
    v = le_validade(texto_validade)
    if v is None:
        return "SEM PROVA (evidencia de validade da janela ausente ou malformada: nenhuma decisao)", []
    for campo in VALIDADE_CAMPOS:
        if campo not in v:
            return f"SEM PROVA (registro de validade sem o campo {campo}: nenhuma decisao)", []
    if v["resumo_sha256"] != sha_resumo or v["passos_sha256"] != sha_passos or v["seg_sha256"] != sha_seg or v["evt_sha256"] != sha_evt:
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


def decide(resumo, passos, seg, evt):
    """Envoltorio de seguranca: QUALQUER excecao inesperada da analise vira SEM PROVA (erro interno do analisador), nunca traceback nem decisao."""
    try:
        return decide_interno(resumo, passos, seg, evt)
    except Exception as e:
        return f"SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})", []


def decide_com_validade(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura=None):
    try:
        return decide_com_validade_interno(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura)
    except Exception as e:
        return f"SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})", []


def relatorio(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura=None):
    v, linhas = decide_com_validade(resumo, passos, seg, evt, texto_validade, sha_resumo, sha_passos, sha_seg, sha_evt, erro_leitura)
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
    assert len(ROTEIRO) == 34 and ROTEIRO[0] == ("p2", "ref", 1) and ROTEIRO[-1] == ("p3", "queue", 0) and len(CAMPOS_PEDIDO) == len(set(CAMPOS_PEDIDO)) and len(CAMPOS_INTEIROS) == len(set(CAMPOS_INTEIROS))
    assert ROTEIRO[:10] == [("p2", "ref", 1), ("p2", "sem", 1), ("p2", "com", 1), ("p2", "queue", 1), ("p2", "sem", 0), ("p2", "com", 0), ("p2", "queue", 0), ("p2", "queue", 0), ("p2", "com", 0), ("p2", "sem", 0)]
    assert ROTEIRO[30:] == [("p3", "ref", 1), ("p3", "sem", 0), ("p3", "com", 0), ("p3", "queue", 0)] and VIAS == ("ref", "sem", "com", "queue") and EVT_LANES == ("com", "queue")
    assert sum(1 for c_, v_, d_ in ROTEIRO if v_ == "queue" and d_ == 0) == 7 and sum(1 for c_, v_, d_ in ROTEIRO if v_ == "queue") == 10
    assert len(PARES) == 20 == N_SEG and sum(1 for t, _ in PARES if t == "gdn") == 8 and sum(1 for t, _ in PARES if t == "atn") == 10 and sum(1 for t, _ in PARES if t == "tok") == 2
    assert NET == 11 == len(set(STAGES)) and EV_PER_LAYER == 22 and STAGES[0] == "exp_gate_up" and STAGES[-1] == "sum" and STAGES.index("sh_gate") == 4
    # as constantes congeladas conferem com o texto do CRITERIO.md, literal a literal
    crit = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CRITERIO.md"), encoding="utf-8").read()
    assert (CAMADAS, ATENCAO, GDN) == (40, 10, 30), (CAMADAS, ATENCAO, GDN)   # o Groot-19B-A3B: 40 camadas, 10 de atencao, 30 GDN
    for const, lit, txt in ((OVERHEAD_MAX, 0.03, "3,0%"), (DISP, 0.05, "5,0%"), (DOMINANTE, 0.08, "8% do passo"), (KERNELS_MIN, Fraction(1, 2), "50%"), (TOL_SUM_NS, 1000, "1000 ns por camada"),
                            (TOL_IDENT_NS, 25, "25 ns por camada"), (FIOS, 3, "3 fios"), (len(ROTEIRO), 34, "34 pedidos"), (N_SEG, 20, "20 pares"), (NET, 11, "11 kernels"), (EV_PER_LAYER, 22, "22 eventos"),
                            (QUEUE_GAP_MAX, Fraction(1, 20), "5% do span"), (QUEUE_GAP_FLOOR_NS, 1000, "1000 ns por transição"), (TRANSITIONS, 10, "10 transições"), (GP_KERNEL_MAX, Fraction(11, 10), "1,10 vezes"), (GP_TOTAL_MAX, Fraction(21, 20), "1,05 vezes"), (TOL_GP_NS, 500, "500 ns por camada")):
        assert const == lit and txt in crit, (const, lit, txt)
    assert CRUZ_L2 == 2.0e-6 and CRUZ_ABS == 2.8371810914e-05 and TETO_NOMINAL == 12884901888 and "12.884.901.888" in crit and "12,885" in crit and "G16S-VALIDADE v1" in crit
    assert tuple(QUEUE_FIELDS) == ("evt_queue_held", "evt_queue_released", "evt_queue_failures", "evt_queue_order_ok", "evt_queue_order_violation", "evt_queue_order_missing") and all(c_ in crit for c_ in QUEUE_FIELDS) and EVT_KEY == {"ref": "off", "sem": "off", "com": "on", "queue": "queue"}
    assert "G_puro" in crit and "cuStreamWaitValue32" in crit and "CAN_USE_STREAM_MEM_OPS_V1" in crit
    for e in STAGES:
        assert e in crit, e
    for k in CLASSES:
        assert k in crit, k
    assert VALIDADE_CAB == "G16S-VALIDADE v1" and VALIDADE_CAMPOS == ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256")   # o formato que a janela REAL escreve (janela-g16s.sh)
    COPIAS = {"p2": 9750, "p4": 8000, "p1": 3000, "p3": 686727}
    FATIA3 = 3342336
    DEC = {"ref": 14.7, "sem": 10.1}      # ms/passo; com = sem * (1 + overhead)
    BASE = {("gdn", "mixer_fim"): 100, ("gdn", "pos_mixer"): 20, ("gdn", "roteador"): 25, ("gdn", "topk"): 5, ("gdn", "cache_h2d"): 25, ("gdn", "s3"): 105, ("gdn", "host_moe"): 10, ("gdn", "host_camada"): 2,
            ("atn", "atn_qkv"): 40, ("atn", "atn_nucleo"): 60, ("atn", "mixer_fim"): 30, ("atn", "pos_mixer"): 20, ("atn", "roteador"): 25, ("atn", "topk"): 5, ("atn", "cache_h2d"): 25, ("atn", "s3"): 105,
            ("atn", "host_moe"): 10, ("atn", "host_camada"): 2}
    # um S3 sintetico (ns por camada): kernels PUROS somam 52 us (G_puro), o preparo do host dentro do span soma 20 us (L), fora do span 12 us (entrada e descida) = parede de 84 us; G_puro/parede = 61,9% (KERNELS); a descida de 15 us
    DURATION0 = [10000, 2000, 12000, 3000, 4000, 4000, 1000, 6000, 3000, 2000, 5000]
    GAP0 = [0, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000, 2000]
    OUTSIDE0, DESCENT0 = 12000, 15000

    def passos_de(caso):
        n = dict(CASOS)[caso]
        return (TOKENS[caso] + n) * CAMADAS + (2 if TOKENS[caso] > 1 else 1) + n

    def sint(ms=None, falhas=None, ref_ids="true", ref_hashes="true", pico=7 * 1024 ** 3, lims=None, sem=(), chaves=None, ger=None, fios=FIOS, cam=None, nan_em=None, hashes=None, idsd=None,
             over=0.01, cobertura=0.92, seg=None, segcol=None, pre=None, dur=None, gap=None, fora=None, evcol=None, evtab=None, dur_queue=None, record_cost=0, record_cost_queue=0, between=None, queue_failed=False):
        """Imita o produtor REAL (g16s_integra.rs): ms = {pedido: ms por passo}; falhas = {pedido: n}; cam = {(pedido, campo): valor}; ger = {chave geral: valor}; sem = campos gerais omitidos;
        nan_em = {(pedido, campo): texto}; hashes = {pedido: hash}; idsd = {pedido: {passo: id}}; over = overhead da via com; cobertura = soma dos trechos / parede; seg = {(pedido, tipo, seg): ns};
        dur = ns por camada do kernel PURO de cada etapa (11 valores; e o `gpu` da via fila); gap = ns por camada do que o host leva entre gravar o `ini` e lancar o kernel (11 valores, o primeiro 0): na via com cai DENTRO
        do `gpu` (dur + gap) e a folga fica no custo do evento (`cola` por kernel depois do primeiro, 0 por padrao); dur_fila = o `gpu` da via fila (padrao: dur); cola_fila = o custo entre marcas na via fila (padrao 0); entre = ns por camada de ESPERA DO HOST ENTRE `fim(k-1)` e `ini(k)` (11 valores, o primeiro 0): na via com a GPU
        fica parada e cai na FOLGA, na via fila nao aparece (a stream segurada ja tem toda a fila); fila_falhou = a retencao nao segurou: a via fila sai igual a via com (gpu, folga, span e descida); fora = ns por camada fora do span (entrada e descida);
        evtab = {(pedido, etapa): (gpu, folga, lanc)}; evcol = funcao sobre a tabela de eventos."""
        res, pas, sgs, evs = [], [], [], []
        dec = dict(CASOS)
        dur, gap, fora = dur or DURATION0, gap or GAP0, OUTSIDE0 if fora is None else fora
        for i, (caso, via, d) in enumerate(ROTEIRO, start=1):
            n = dec[caso]
            ids = [100 + k for k in range(n + 1)]
            for pp, vv in (idsd or {}).get(i, {}).items():
                ids[pp] = vv
            msi = (ms or {}).get(i, DEC["ref"] if via == "ref" else DEC["sem"] * {"sem": 1, "com": 1 + over, "queue": 1.3}[via])
            esp = (TOKENS[caso] + n) * CAMADAS
            cp = COPIAS[caso]
            pr = (pre or {}).get(i, 1.0)
            ps_ = passos_de(caso)
            h = (hashes or {}).get(i, f"{0x1234abcd5678ef00 + ord(caso[1]):016x}")
            igual = "-" if i == 1 else ("true" if (ids == [100 + k for k in range(n + 1)] and h == f"{0x1234abcd5678ef00 + ord(caso[1]):016x}") else "false")
            nlayers = CAMADAS * n
            # eventos (em com e em fila)
            ee = via in EVT_LANES
            ent = between or [0] * NET
            P_layer_sum = sum(dur) + sum(gap) + fora + record_cost * (NET - 1) + sum(ent)
            dqueue = dur_queue or dur
            if via == "com" or (via == "queue" and queue_failed):
                evd = {e: ((dur[k] + gap[k]) * nlayers, ((record_cost if k else 0) + ent[k]) * nlayers, nlayers) for k, e in enumerate(STAGES)}
                sp_layer = sum(dur) + sum(gap) + record_cost * (NET - 1) + sum(ent)
            elif via == "queue":
                evd = {e: (dqueue[k] * nlayers, (record_cost_queue if k else 0) * nlayers, nlayers) for k, e in enumerate(STAGES)}
                sp_layer = sum(dqueue) + record_cost_queue * (NET - 1)
            else:
                evd = {e: (0, 0, 0) for e in STAGES}
                sp_layer = 0
            for (pp, e), v in (evtab or {}).items():
                if pp == i:
                    evd[e] = v
            ev_fields = {"evt_key": EVT_KEY[via], "evt_steps": str(n if ee else 0), "evt_layers": str(nlayers if ee else 0),
                         "evt_recorded": str(EV_PER_LAYER * nlayers if ee else 0), "evt_resolved": str(EV_PER_LAYER * nlayers if ee else 0), "evt_lost": "0",
                         "evt_s3_wall_ns": str(P_layer_sum * nlayers if ee else 0), "evt_span_ns": str(sp_layer * nlayers if ee else 0),
                         "evt_descent_ns": str((max(min(DESCENT0, P_layer_sum), sp_layer) if (via == "queue" and not queue_failed) else min(DESCENT0, P_layer_sum)) * nlayers if ee else 0), "evt_sum_gpu_ns": str(sum(g for g, _, _ in evd.values())), "evt_sum_gap_ns": str(sum(f for _, f, _ in evd.values())),
                         "evt_queue_held": str(nlayers if via == "queue" else 0), "evt_queue_released": str(nlayers if via == "queue" else 0), "evt_queue_failures": "0",
                         "evt_queue_order_ok": str(nlayers if (via == "queue" and not queue_failed) else 0), "evt_queue_order_violation": str(nlayers if (via == "queue" and queue_failed) else 0), "evt_queue_order_missing": "0"}
            # cronometro por segmento (em sem e com): o s3 acomoda a parede dos eventos (P <= s3)
            nsd = {p: 0 for p in PARES}
            if via != "ref":
                w = {p: BASE[p] * (GDN if p[0] == "gdn" else ATENCAO) for p in BASE}
                w[("tok", "embedding")] = 20
                w[("tok", "cauda")] = 400
                esc = msi * 1e6 * cobertura / sum(w.values())
                nsd = {p: max(1, int(w[p] * esc)) * n for p in PARES}
                s3 = int(P_layer_sum * nlayers * 1.02)
                nsd[("gdn", "s3")], nsd[("atn", "s3")] = s3 * 3 // 4, s3 - s3 * 3 // 4
            for (pp, t, s), v in (seg or {}).items():
                if pp == i:
                    nsd[(t, s)] = v
            soma = sum(nsd.values())
            par_int = max(int(msi * 1e6 * n * 0.9985), soma) if via != "ref" else 0
            campos = {"prefill_tokens": str(TOKENS[caso]), "prefill_s": f"{pr * 1.1:.6f}", "prefill_primeiro_s": "0.100000", "prefill_resto_s": f"{pr:.6f}", "prefill_tok_s": "100.0000",
                      "decode_passos": str(n), "decode_s": f"{msi * n / 1000:.6f}", "decode_tok_s": "50.0000", "decode_mediana_ms": f"{msi:.4f}", "fora_do_motor_s": "0.010000",
                      "logits_hash": h, "igual_ref_bit_a_bit": igual, "rascunho_chamadas_ref": "0", "rascunho_chamadas_fixo": str(esp),
                      "encadeia_passos_ref": str(ps_) if via == "ref" else "0", "encadeia_passos_on": "0" if via == "ref" else str(ps_), "encadeia_passos_esperados": str(ps_),
                      "perfil_chave": "off" if via == "ref" else "on", "perfil_passos": str(0 if via == "ref" else n), "perfil_parede_ns": str(par_int),
                      "perfil_soma_ns": str(soma), "perfil_camadas_gdn": str(0 if via == "ref" else GDN * n), "perfil_camadas_atn": str(0 if via == "ref" else ATENCAO * n), "perfil_ns_pares_invalidos": "0",
                      "dispositivo_copias": str(cp), "dispositivo_bytes_copiados": str(cp * FATIA3 // 3), "cache_hits": "18830", "cache_misses": str(cp // 3), "cache_bypass": str(cp // 6),
                      "cache_despejos": "0", "cache_bytes_transferidos": str(cp * FATIA3 // 3), "copia_pedacos_ref": "0", "copia_pedacos_paralelo": str(cp), "copia_bytes_ref": "0",
                      "copia_bytes_paralelo": str(cp * FATIA3 // 3), "copia_divididos": str(cp), "experts_chamadas_ref": "0", "experts_chamadas_grade": str(esp), "chamadas_esperadas": str(esp),
                      "dump_l2_max": rust_e(1e-7), "cruzado_l2_max": rust_e(0.0), "cruzado_abs_max": rust_e(0.0), "div_gap": "-", "div_passo": "-", "div_aceita": "true",
                      "ids_gerados": ",".join(map(str, ids)), "falhas": str((falhas or {}).get(i, 0))}
            campos.update(ev_fields)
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
            for e in STAGES:
                g, f, q = evd[e]
                evs.append({"request": str(i), "case": caso, "lane": via, "discarded": str(d), "stage": e, "gpu_ns": str(g), "gap_ns": str(f), "launches": str(q)})
        l = lims or (CRUZ_L2, CRUZ_ABS)
        geral = [("vram_pico_processo", str(pico)), ("vram_teto_nominal", str(TETO_NOMINAL)), ("vram_pico", str(pico + 100)), ("lim_dump_l2", rust_e(7.6e-2)), ("lim_dump_abs", rust_e(1.0)),
                 ("lim_cruzado_l2", l[0] if isinstance(l[0], str) else rust_e(l[0])), ("lim_cruzado_abs", l[1] if isinstance(l[1], str) else rust_e(l[1])),
                 ("ref_hashes_iguais", ref_hashes), ("ref_ids_iguais", ref_ids), ("pedidos", str(len(ROTEIRO))), ("fios", str(fios)), ("segmentos_gravados", str(N_SEG)), ("stages_recorded", str(NET))]
        geral += list((chaves or dict(CHAVES_FIXAS)).items())
        for k, v in (ger or {}).items():
            geral = [(kk, vv) for kk, vv in geral if kk != k] + [(k, v)]
        for k, v in geral:
            res.append({"pedido": "0", "caso": "geral", "via": "geral", "descartado": "0", "campo": k, "valor": v})
        res = [x for x in res if not (x["pedido"] == "0" and x["campo"] in sem)]
        if segcol:
            sgs = segcol(sgs)
        if evcol:
            evs = evcol(evs)
        return res, pas, sgs, evs

    def cl(**kw):
        return decide(*sint(**kw))[0]

    def pid(caso, via, k=0):   # numero do k-esimo pedido MEDIDO (descartado=0) da via no prompt
        return [i for i, (c, v, d) in enumerate(ROTEIRO, start=1) if c == caso and v == via and d == 0][k]

    def msv(via, valor, casos=PEQUENOS):   # ms/passo de TODOS os pedidos medidos da via nos prompts dados
        return {i: valor for i, (c, v, d_) in enumerate(ROTEIRO, start=1) if v == via and d_ == 0 and c in casos}

    def with_all(campo, f):   # altera um campo do resumo em TODOS os pedidos `com`
        r_, p_, s_, e_ = sint()
        for x in r_:
            if x["via"] == "com" and x["campo"] == campo:
                x["valor"] = str(f(int(x["valor"]), x))
        return r_, p_, s_, e_
    r0 = cl()
    assert r0.startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and "classe KERNELS" in r0 and "G_puro/parede do S3 61.9" in r0 and "controle da fila cheia valido" in r0, r0
    # ---- a regra de decisao isolada, em fracoes exatas, em cada fronteira e de cada lado (classifica(Gp, L, O, P, W)) ----
    W = 500                                                                       # 8% do passo = 40
    assert classify(40, 40, 40, 120, W) == "NADA"                                # os tres componentes exatamente em 8% do passo: nao passa
    # fronteiras acima de 2**53 (onde o float arredonda e a Fraction nao): Gp = 8% de W mais 1 ns passa de 8%; Gp/P um ns abaixo de 1/2 nao e KERNELS
    BIG = 2 ** 60
    assert classify(8 * BIG + 1, 0, 0, 8 * BIG + 1, 100 * BIG) == "KERNELS" and classify(8 * BIG, 0, 0, 8 * BIG, 100 * BIG) == "NADA"
    assert classify(10 * BIG, 5 * BIG, 5 * BIG + 1, 20 * BIG + 1, 50 * BIG) == "HOST" and classify(10 * BIG, 5 * BIG, 5 * BIG, 20 * BIG, 50 * BIG) == "KERNELS"
    assert classify(10 * BIG, 5 * BIG + 1, 5 * BIG, 20 * BIG + 1, 50 * BIG) == "LANCAMENTO"
    assert classify(40, 0, 0, 80, W) == "NADA" and classify(41, 0, 0, 82, W) == "KERNELS"   # Gp de 8,2% com Gp/P = 1/2 exatamente: passa
    assert classify(100, 60, 40, 200, W) == "KERNELS"                            # Gp/P = 1/2 exatamente: KERNELS (50% passa)
    assert classify(100, 60, 41, 201, W) == "LANCAMENTO"                         # Gp/P = 100/201 < 1/2: sai de KERNELS (o maior entre L e O decide)
    assert classify(99, 60, 41, 200, W) == "LANCAMENTO"                          # um ns a menos em Gp com o mesmo P
    assert classify(300, 100, 0, 399, 1000) == "KERNELS"                         # P menor que Gp + L + O (ruido): a regra so compara Gp com P
    # L >= O: o empate vai para LANCAMENTO; um a menos em L vira HOST; um a mais volta
    assert classify(100, 150, 150, 400, W) == "LANCAMENTO" and classify(100, 149, 150, 400, W) == "HOST" and classify(100, 150, 149, 400, W) == "LANCAMENTO"
    # o maior entre L e O so decide se passa de 8% do passo (8% nao passa)
    assert classify(70, 40, 30, 150, W) == "NADA" and classify(70, 41, 30, 150, W) == "LANCAMENTO" and classify(70, 30, 40, 150, W) == "NADA" and classify(70, 30, 41, 150, W) == "HOST"
    assert classify(70, 30, 50, 150, W) == "HOST" and classify(70, 50, 30, 150, W) == "LANCAMENTO"
    assert classify(70, 30, 40, 141, W) == "NADA" and classify(70, 30, 41, 141, W) == "HOST" and classify(70, 30, 40, 140, W) == "KERNELS" and classify(70, 30, 41, 140, W) == "KERNELS"
    # 8% em fracao exata (o float nao decide): 14/175 = 2/25 nao passa; 15/175 passa
    assert classify(14, 14, 0, 28, 175) == "NADA" and classify(15, 0, 0, 30, 175) == "KERNELS" and classify(14, 0, 0, 28, 175) == "NADA"
    assert classify(Fraction(28, 2), 14, 14, 28, 175) == "NADA"
    # a separacao que a revisao 295 exigiu: o MESMO tempo de GPU parada/preparo no span cai em L (nao em Gp); so Gp decide KERNELS
    assert classify(30, 200, 10, 240, W) == "LANCAMENTO" and classify(200, 30, 10, 240, W) == "KERNELS"
    # ---- a classe pela forma do S3 sintetico (do produtor real) ----
    r = cl(dur=[500] * NET, gap=[0] + [6000] * 10, fora=5000)
    assert r.startswith("VALIDA (O RESIDUO DENTRO DO SPAN DOMINA O S3") and "classe LANCAMENTO" in r, r
    r = cl(dur=[500] * NET, gap=[0] + [500] * 10, fora=60000)
    assert r.startswith("VALIDA (O QUE FICA FORA DO SPAN") and "classe HOST" in r, r
    r = cl(dur=[100] * NET, gap=[0] + [100] * 10, fora=1000)
    assert r.startswith("VALIDA (NENHUM COMPONENTE") and "classe NADA" in r, r
    # a revisao 295: o preparo do host dentro do span (gap) NAO muda G_puro; a mesma soma dos kernels com mais preparo sai de KERNELS e vai para LANCAMENTO
    assert cl(dur=[2000] * NET, gap=[0] + [100] * 10, fora=2000).startswith("VALIDA (O TEMPO PURO DOS KERNELS") and cl(dur=[2000] * NET, gap=[0] + [3000] * 10, fora=2000).startswith("VALIDA (O RESIDUO DENTRO DO SPAN")
    # ---- validade: overhead, dispersao ----
    assert cl(over=0.0299).startswith("VALIDA"), cl(over=0.0299)
    r = cl(over=0.031); assert r.startswith("SEM PROVA (os proprios eventos custam") and "p2" in r, r
    for c in PEQUENOS:   # so um prompt acima do limite ja invalida; o p3 nao entra na regra
        ms = {**msv("com", DEC["sem"] * 1.01), **msv("com", DEC["sem"] * 1.035, (c,))}
        assert cl(ms=ms).startswith("SEM PROVA (os proprios eventos"), c
    assert cl(ms=msv("com", DEC["sem"] * 1.2, ("p3",))).startswith("VALIDA")
    assert cl(over=-0.02).startswith("VALIDA")      # com mais rapido que sem dentro do ruido nao invalida
    # fronteiras EXATAS (decimais persistidos, comparacao com fracoes): 10,1000 x 10,4030 e exatamente +3,0% e passa; 10,4031 passa de 3,0%
    assert cl(ms={**msv("sem", 10.1), **msv("com", 10.403)}).startswith("VALIDA"), cl(ms={**msv("sem", 10.1), **msv("com", 10.403)})
    assert cl(ms={**msv("sem", 10.1), **msv("com", 10.4031)}).startswith("SEM PROVA (os proprios eventos"), cl(ms={**msv("sem", 10.1), **msv("com", 10.4031)})
    # dispersao: 9,75 e 10,25 diferem exatamente 5,0% da media (passa); 9,7499 e 10,2501 passam do limite
    for via in ("sem", "com", "queue"):
        for c in PEQUENOS:
            a_, b_ = pid(c, via, 0), pid(c, via, 1)
            assert cl(ms={a_: 9.75, b_: 10.25}).startswith("VALIDA"), (via, c)
            assert cl(ms={a_: 9.7499, b_: 10.2501}).startswith("SEM PROVA (janela invalida"), (via, c)
    # ---- eventos: todos resolvidos, nenhum perdido, uma etapa por lancamento, tempo em toda etapa ----
    ic = pid("p2", "com", 0)
    nlayers = CAMADAS * 16
    for campo, valor in (("evt_lost", 1), ("evt_recorded", EV_PER_LAYER * nlayers + 1), ("evt_resolved", EV_PER_LAYER * nlayers - 1), ("evt_recorded", EV_PER_LAYER * nlayers - 1)):
        r = cl(cam={(ic, campo): valor}); assert r.startswith("SEM PROVA (eventos:") and "perdido" in r, (campo, valor, r)
    iq = pid("p2", "queue", 0)
    for via in EVT_LANES:
        for c in ("p2", "p4", "p1", "p3"):
            for k in (0,) if c == "p3" else (0, 1):
                assert cl(cam={(pid(c, via, k), "evt_lost"): 1}).startswith("SEM PROVA (eventos:"), (via, c, k)
        # tambem em pedido DESCARTADO (a validade vale em todo pedido)
        desc = [i_ for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1) if c_ == "p2" and v_ == via and d_ == 1][0]
        assert cl(cam={(desc, "evt_lost"): 1}).startswith("SEM PROVA (eventos:"), (via, desc)
    for e in STAGES:
        for i_ in (ic, iq):
            r = cl(evtab={(i_, e): (0, 0, nlayers)})
            assert r.startswith("SEM PROVA (eventos:") and "sem nenhum tempo" in r, (e, i_, r)
            r = cl(evtab={(i_, e): (DURATION0[STAGES.index(e)] * nlayers, 0, nlayers - 1)})
            assert r.startswith("SEM PROVA (eventos:") and "lancamentos" in r, (e, i_, r)
    for i_ in (ic, iq):
        r_, p_, s_, e_ = sint(evtab={(i_, "exp_gate_up"): (DURATION0[0] * nlayers, 7, nlayers)})
        r = decide(r_, p_, s_, e_)[0]; assert r.startswith("SEM PROVA (eventos:") and "primeira etapa" in r, r
    # a soma dos intervalos contra a parede do S3: (gpu + folga) <= parede + 1000 ns por camada (fronteira exata) e identidade com o span (25 ns por camada)
    P_layer = sum(DURATION0) + sum(GAP0) + OUTSIDE0
    for via in EVT_LANES:
        for caso in ("p2", "p4", "p1", "p3"):
            i = pid(caso, via, 0)
            nc = CAMADAS * dict(CASOS)[caso]
            G, F = (sum(DURATION0) + (sum(GAP0) if via == "com" else 0)) * nc, 0      # com: gpu = kernel + preparo do host, folga ~0; fila: gpu = kernel puro, folga 0
            P_ok = G + F - TOL_SUM_NS * nc          # gpu + folga = parede + tolerancia exatamente: passa
            for P, esperado in ((P_ok, "VALIDA"), (P_ok - 1, "SEM PROVA (intervalos incoerentes")):
                r = cl(cam={(i, "evt_s3_wall_ns"): P, (i, "evt_span_ns"): G + F, (i, "evt_descent_ns"): P}, seg={(i, "gdn", "s3"): P, (i, "atn", "s3"): 1})
                assert r.startswith(esperado), (via, caso, P, esperado, r)
            for sp, esperado in ((G + F + TOL_IDENT_NS * nc, "VALIDA"), (G + F - TOL_IDENT_NS * nc, "VALIDA"), (G + F + TOL_IDENT_NS * nc + 1, "SEM PROVA (intervalos"), (G + F - TOL_IDENT_NS * nc - 1, "SEM PROVA (intervalos")):
                r = cl(cam={(i, "evt_span_ns"): sp})
                assert r.startswith(esperado), (via, caso, sp, esperado, r)
            # parede dos eventos x trecho s3 do cronometro por segmento: igual passa, um a mais reprova (aninhamento sem tolerancia)
            Pq = P_layer * nc
            assert cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 5}).startswith("VALIDA"), (via, caso)
            r = cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 4}); assert r.startswith("SEM PROVA (intervalos incoerentes") and "cronometro por segmento" in r, (via, caso, r)
            # descida cronometrada contra a parede do S3 dos eventos: D = P passa (e mantem validos os contadores causais), D = P + 1 ns reprova; sem tolerancia, nas duas vias
            assert cl(cam={(i, "evt_descent_ns"): Pq}).startswith("VALIDA"), (via, caso)
            r = cl(cam={(i, "evt_descent_ns"): Pq + 1}); assert r.startswith("SEM PROVA (intervalos incoerentes") and "descida cronometrada" in r and "maior que a parede do S3" in r, (via, caso, r)
    # parede do S3 maior que a parede do harness (16 passos de 10,201 ms = 163.216.000 ns): P = ext + 1000 passa nas contas do cronometro por segmento (soma <= interna <= harness + 100 por passo) e reprova aqui
    ext = 163216000
    all1 = {(ic, t, s): 1 for (t, s) in PARES if s != "s3"}
    r = cl(cam={(ic, "evt_s3_wall_ns"): ext + 1000}, seg={**all1, (ic, "gdn", "s3"): ext + 999, (ic, "atn", "s3"): 1}); assert r.startswith("SEM PROVA (intervalos incoerentes") and "parede do harness" in r, r
    r = cl(cam={(ic, "evt_s3_wall_ns"): ext}, seg={**all1, (ic, "gdn", "s3"): ext - 1, (ic, "atn", "s3"): 1}); assert r.startswith("VALIDA"), r
    assert cl(cam={(ic, "evt_s3_wall_ns"): 0}).startswith("SEM PROVA")
    # ---- corretude: saida diferente do ref em QUALQUER pedido de sem ou com e REPROVA ----
    for via in ("sem", "com"):
        for caso in ("p2", "p4", "p1", "p3"):
            i = pid(caso, via, 0)
            r = cl(hashes={i: "ffffffffffffffff"}); assert r.startswith("REPROVA (corretude") and "hash dos logits" in r, (caso, via, r)
            r = cl(idsd={i: {9: 999}}) if caso != "p3" else cl(idsd={i: {2: 999}}); assert r.startswith("REPROVA (corretude") and "ids gerados" in r, (caso, via, r)
            assert cl(falhas={i: 1}).startswith("REPROVA (corretude"), (caso, via)
    assert cl(hashes={2: "ffffffffffffffff"}).startswith("REPROVA (corretude") and cl(hashes={3: "ffffffffffffffff"}).startswith("REPROVA (corretude")
    assert cl(falhas={1: 1}).startswith("REPROVA")
    pe = pid("p2", "com", 0)
    r_, p_, s_, e_ = sint(); [x.update(valor="true") for x in r_ if x["pedido"] == str(pe) and x["campo"] == "igual_ref_bit_a_bit"]
    r2, p2x, s2, e2 = sint(hashes={pe: "ffffffffffffffff"}); [x.update(valor="true") for x in r2 if x["pedido"] == str(pe) and x["campo"] == "igual_ref_bit_a_bit"]
    assert decide(r2, p2x, s2, e2)[0].startswith("REPROVA (corretude")   # o campo do teste mentindo nao esconde o hash diferente
    r2, p2x, s2, e2 = sint(); [x.update(valor="false") for x in r2 if x["pedido"] == str(pe) and x["campo"] == "igual_ref_bit_a_bit"]
    assert decide(r2, p2x, s2, e2)[0].startswith("REPROVA (corretude")
    assert cl(pico=TETO_NOMINAL + 1).startswith("REPROVA (VRAM") and cl(pico=TETO_NOMINAL).startswith("VALIDA")

    def mexe(i, campo, delta=1):
        r_, p_, s_, e_ = sint(); [x.update(valor=str(int(x["valor"]) + delta)) for x in r_ if x["pedido"] == str(i) and x["campo"] == campo]
        return r_, p_, s_, e_
    for campo in CAMPOS_IGUAIS:
        for caso in ("p2", "p4", "p1", "p3"):
            for v_evt in EVT_LANES:
                r_, p_, s_, e_ = mexe(pid(caso, v_evt, 0), campo)
                assert decide(r_, p_, s_, e_)[0].startswith("REPROVA (contagens") or campo in ("dispositivo_bytes_copiados", "dispositivo_copias"), (v_evt, campo, caso, decide(r_, p_, s_, e_)[0])
        if campo in ("cache_hits", "cache_misses", "cache_bypass", "cache_despejos"):
            for i in (pid("p2", "sem", 0), pid("p4", "sem", 1), pid("p1", "sem", 0)):
                r_, p_, s_, e_ = mexe(i, campo)
                assert decide(r_, p_, s_, e_)[0].startswith("NAO DECIDE (") and "estacionario" in decide(r_, p_, s_, e_)[0], (campo, i, decide(r_, p_, s_, e_)[0])
    r_, p_, s_, e_ = mexe(pid("p2", "sem", 0), "cache_hits"); [x.update(valor=str(int(x["valor"]) + 5)) for x in r_ if x["pedido"] == str(pid("p4", "com", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_, s_, e_)[0].startswith("REPROVA (contagens")
    r_, p_, s_, e_ = mexe(pid("p2", "sem", 0), "cache_hits"); [x.update(valor=str(int(x["valor"]) + 1)) for x in r_ if x["pedido"] == str(pid("p2", "com", 0)) and x["campo"] == "cache_misses"]
    assert decide(r_, p_, s_, e_)[0].startswith("NAO DECIDE (")
    r_, p_, s_, e_ = mexe(pid("p2", "sem", 0), "cache_hits"); [x.update(valor="0") for x in r_ if x["pedido"] == str(pid("p2", "com", 0)) and x["campo"] == "copia_divididos"]
    assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA (caminho")
    assert cl(ref_ids="false").startswith("NAO DECIDE") and cl(ref_hashes="false").startswith("NAO DECIDE")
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
    # ---- cronometro por segmento: desligado so em ref; ligado (passos, camadas, marcas, coerencia) em sem e com ----
    ir = 1
    for campo, valor in (("perfil_passos", 1), ("perfil_parede_ns", 5), ("perfil_camadas_gdn", 30), ("perfil_camadas_atn", 10), ("perfil_soma_ns", 7)):
        assert cl(cam={(ir, campo): valor}).startswith("SEM PROVA"), campo
    assert cl(cam={(ir, "perfil_chave"): "on"}).startswith("SEM PROVA") and cl(seg={(ir, "gdn", "s3"): 5}).startswith("SEM PROVA") and cl(cam={(ir, "perfil_ns_pares_invalidos"): 1}).startswith("SEM PROVA")
    for via in ("sem", "com", "queue"):
        i = pid("p2", via, 0)
        assert cl(cam={(i, "perfil_chave"): "off"}).startswith("SEM PROVA"), via
        assert cl(cam={(i, "perfil_passos"): 15}).startswith("SEM PROVA") and cl(cam={(i, "perfil_passos"): 17}).startswith("SEM PROVA"), via
        assert cl(cam={(i, "perfil_camadas_gdn"): 479}).startswith("SEM PROVA") and cl(cam={(i, "perfil_camadas_atn"): 161}).startswith("SEM PROVA"), via
        assert cl(cam={(i, "perfil_ns_pares_invalidos"): 3}).startswith("SEM PROVA"), via
        r = cl(seg={(i, "atn", "atn_qkv"): 0}); assert r.startswith("SEM PROVA") and "sem nenhuma marca" in r, (via, r)
        assert cl(cam={(i, "perfil_soma_ns"): 5}).startswith("SEM PROVA") and cl(cam={(i, "perfil_parede_ns"): 1000}).startswith("SEM PROVA"), via
        assert cl(cam={(i, "perfil_parede_ns"): int(16 * DEC["sem"] * 1.01 * 1e6 * 1.5)}).startswith("SEM PROVA"), via
    for f in (lambda s: s[:-1], lambda s: s + [dict(s[0])], lambda s: [s[1], s[0]] + s[2:], lambda s: [dict(x, ns="abc") if k == 3 else x for k, x in enumerate(s)],
              lambda s: [dict(x, ns="-5") if k == 3 else x for k, x in enumerate(s)], lambda s: [dict(x, ns="1.5") if k == 3 else x for k, x in enumerate(s)],
              lambda s: [dict(x, seg="s3") if k == 3 else x for k, x in enumerate(s)], lambda s: [dict(x, via="sem") if k == 3 else x for k, x in enumerate(s)],
              lambda s: [x for x in s if x["pedido"] != "5"], lambda s: s + [dict(s[0], pedido="35")], lambda s: [dict(x, tipo="atn") if k == 0 else x for k, x in enumerate(s)]):
        assert decide(*sint(segcol=f))[0].startswith("SEM PROVA"), f
    # ---- eventos: desligados em ref e sem; evt_key; resumo e tabela concordam; estrutura da tabela de eventos ----
    for via in ("ref", "sem"):
        i = 1 if via == "ref" else pid("p2", "sem", 0)
        for campo in EVT_INT_FIELDS + QUEUE_FIELDS:
            assert cl(cam={(i, campo): 1}).startswith("SEM PROVA"), (via, campo)
        assert cl(cam={(i, "evt_key"): "on"}).startswith("SEM PROVA") and cl(cam={(i, "evt_key"): "queue"}).startswith("SEM PROVA"), via
        assert cl(evtab={(i, "sum"): (5, 0, 0)}).startswith("SEM PROVA"), via
        assert cl(evtab={(i, "sum"): (0, 5, 0)}).startswith("SEM PROVA"), via
        assert cl(evtab={(i, "sum"): (0, 0, 1)}).startswith("SEM PROVA"), via
    assert cl(cam={(ic, "evt_key"): "off"}).startswith("SEM PROVA") and cl(cam={(ic, "evt_key"): "queue"}).startswith("SEM PROVA")
    assert cl(cam={(iq, "evt_key"): "off"}).startswith("SEM PROVA") and cl(cam={(iq, "evt_key"): "on"}).startswith("SEM PROVA")
    for campo in QUEUE_FIELDS:   # a retencao nao conta fora da via fila
        assert cl(cam={(ic, campo): 1}).startswith("SEM PROVA"), campo
    assert cl(cam={(ic, "evt_steps"): 15}).startswith("SEM PROVA") and cl(cam={(ic, "evt_steps"): 17}).startswith("SEM PROVA")
    assert cl(cam={(ic, "evt_layers"): nlayers - 1}).startswith("SEM PROVA") and cl(cam={(ic, "evt_layers"): nlayers + 1}).startswith("SEM PROVA")
    assert cl(cam={(ic, "evt_sum_gpu_ns"): (sum(DURATION0) + sum(GAP0)) * nlayers + 1}).startswith("SEM PROVA") and cl(cam={(ic, "evt_sum_gap_ns"): 1}).startswith("SEM PROVA")
    assert cl(cam={(iq, "evt_sum_gpu_ns"): sum(DURATION0) * nlayers + 1}).startswith("SEM PROVA") and cl(cam={(iq, "evt_sum_gap_ns"): 1}).startswith("SEM PROVA")
    # ---- a via fila (controle): retencao em toda camada e sem falha; fila cheia (folga <= 5% do span); G_puro <= G normal ----
    for i_ in [i_ for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1) if v_ == "queue"]:   # em TODO pedido fila, descartado ou medido
        r = cl(cam={(i_, "evt_queue_failures"): 1}); assert r.startswith("SEM PROVA") and "falhas da retencao" in r, (i_, r)
        nc_ = CAMADAS * dict(CASOS)[ROTEIRO[i_ - 1][0]]
        for campo in ("evt_queue_held", "evt_queue_released"):
            for v in (nc_ - 1, nc_ + 1, 0):
                r = cl(cam={(i_, campo): v}); assert r.startswith("SEM PROVA") and "retida" in r, (i_, campo, v, r)
    # folga: o limite e 5% do span MAIS 1000 ns x 10 transicoes x camadas: F = (G + 20 T)/19 EXATO (F e exatamente SP/20 + T) passa, F + 1 reprova; G e ajustado (menos de 19 ns) para (G + 20 T) ser multiplo de 19
    assert TRANSITIONS == NET - 1 == 10 and QUEUE_GAP_FLOOR_NS == TOL_SUM_NS == 1000
    Tq = QUEUE_GAP_FLOOR_NS * TRANSITIONS * nlayers
    Gq0 = sum(DURATION0) * nlayers
    dl = (-(Gq0 + 20 * Tq)) % 19
    Gq = Gq0 + dl
    Fok = (Gq + 20 * Tq) // 19
    assert 19 * Fok == Gq + 20 * Tq and 20 * (Fok - Tq) == Gq + Fok          # F = SP/20 + T exatamente
    for F_, esperado in ((Fok, "VALIDA"), (Fok + 1, "SEM PROVA (controle da fila cheia")):
        r = cl(evtab={(iq, "sum"): (DURATION0[10] * nlayers + dl, F_, nlayers)}, cam={(iq, "evt_span_ns"): Gq + F_, (iq, "evt_descent_ns"): Gq + F_, (iq, "evt_s3_wall_ns"): Gq + F_})
        assert r.startswith(esperado) and (esperado == "VALIDA" or "total gap" in r), (F_, esperado, r)
    # fronteira FRACIONARIA (revisao 303): com o span G + 10 + F o limite exato e SP/20 + T = Fok + 0,55 ns; Fok passa (limite 0,5 acima) e Fok + 1 reprova, e a mensagem distingue a folga recusada do limite (o arredondamento a 0 casas daria Fok + 1, igual a folga recusada)
    Gq2 = Gq + 10
    for F_, esperado in ((Fok, "VALIDA"), (Fok + 1, "SEM PROVA (controle da fila cheia")):
        r = cl(evtab={(iq, "sum"): (DURATION0[10] * nlayers + dl + 10, F_, nlayers)}, cam={(iq, "evt_span_ns"): Gq2 + F_, (iq, "evt_descent_ns"): Gq2 + F_, (iq, "evt_s3_wall_ns"): Gq2 + F_})
        assert r.startswith(esperado), (F_, esperado, r)
        if esperado != "VALIDA":
            lim_ = Fraction(Gq2 + F_, 20) + Tq
            assert lim_ == Fok + Fraction(11, 20) and round(lim_) == Fok + 1 == F_, (lim_, Fok, F_)   # o limite arredondado seria igual a folga recusada
            assert f"total gap {F_} ns" in r and f"exact limit {lim_.numerator}/{lim_.denominator} (= {float(lim_):.3f}) ns" in r and f"largest integer gap accepted at this span {Fok} ns" in r and f"limit {F_} ns" not in r, r
    # a folga vale tambem no pedido fila DESCARTADO (a validade e de todo pedido da via)
    dq = [i_ for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1) if c_ == "p2" and v_ == "queue" and d_ == 1][0]
    r = cl(evtab={(dq, "sum"): (DURATION0[10] * nlayers + dl, Fok + 1, nlayers)}, cam={(dq, "evt_span_ns"): Gq + Fok + 1, (dq, "evt_descent_ns"): Gq + Fok + 1, (dq, "evt_s3_wall_ns"): Gq + Fok + 1}); assert r.startswith("SEM PROVA (controle da fila cheia") and f"request {dq} " in r, r
    # folga de base REALISTA (revisao 301): ~370 ns por transicao (o harness da janela de 26/11 deu 368,6; o piso de 1000 ns vem da resolucao do evento, nao desse numero) e span de ~60 a 80 us por camada: VALIDA
    # (10 transicoes = 3,7 us por camada passam de 5% de um span de 60 a 73 us, que a regra antiga reprovava)
    for dur_k in (5500, 6000, 7000):   # span por camada = 11 x dur_k + 3700 = 64,2 / 69,7 / 80,7 us
        r = cl(dur=[dur_k] * NET, gap=[0] * NET, fora=6000, record_cost=0, record_cost_queue=370); assert r.startswith("VALIDA"), (dur_k, r)
    # caso do revisor da 302: 11 kernels de 5,5 us e 1300 ns de folga por transicao (13 us por camada, span de 73,5 us): a regra atual PASSA por pouco (limite 73,5/20 + 10 = 13,675 us por camada: margem de 0,675 us) e a classificacao esperada e VALIDA;
    # 1400 ns por transicao (14 us, span de 74,5 us, limite 13,725 us) ja reprova. O piso deixa passar ate 10 us por camada: e regra de SANIDADE (alcance registrado no CRITERIO.md), nao prova causal
    assert 11 * 5500 + 13000 == 73500 and Fraction(13000) <= QUEUE_GAP_MAX * 73500 + QUEUE_GAP_FLOOR_NS * TRANSITIONS and Fraction(14000) > QUEUE_GAP_MAX * 74500 + QUEUE_GAP_FLOOR_NS * TRANSITIONS
    r = cl(dur=[5500] * NET, gap=[0] * NET, fora=6000, record_cost=1300, record_cost_queue=1300); assert r.startswith("VALIDA"), r
    r = cl(dur=[5500] * NET, gap=[0] * NET, fora=6000, record_cost=1400, record_cost_queue=1400); assert r.startswith("SEM PROVA (controle da fila cheia") and "total gap" in r, r
    # sem o piso a mesma folga reprovaria (a folga de 3700 ns por camada passa de 5% de 64,2 us = 3210 ns): o piso e o que muda o resultado
    assert Fraction(3700) > QUEUE_GAP_MAX * (11 * 5500 + 3700) and Fraction(3700) <= QUEUE_GAP_MAX * (11 * 5500 + 3700) + QUEUE_GAP_FLOOR_NS * TRANSITIONS
    # G_puro por kernel: o limite e 1,10 x o gpu normal da via com mais 500 ns por camada (por kernel); 1 ns acima reprova; o total tem o seu limite
    normal = [DURATION0[k] + GAP0[k] for k in range(NET)]
    lim_k = [normal[k] * 11 // 10 + TOL_GP_NS for k in range(NET)]       # inteiros: todos os normais sao multiplos de 10
    assert all(normal[k] % 10 == 0 for k in range(NET))
    for k in range(NET):
        for dk, esperado in ((0, "VALIDA"), (1, "SEM PROVA (controle da fila cheia")):
            df = list(DURATION0); df[k] = lim_k[k] + dk
            if sum(df) > sum(normal) * 21 // 20 + TOL_GP_NS * NET:   # este kernel sozinho nao estoura o total: so ele testa o limite do kernel
                continue
            r = cl(dur_queue=df)
            assert r.startswith(esperado) and (esperado == "VALIDA" or f"kernel {STAGES[k]}" in r), (k, dk, esperado, r)
    # total: 1,05 x o normal total + 500 x 11 = 81100 ns por camada; reparte o excesso entre os kernels sem passar o limite de nenhum
    def split_evenly(alvo):
        df = list(normal); missing = alvo - sum(df)
        for k in range(NET):
            d = min(missing, lim_k[k] - normal[k]); df[k] += d; missing -= d
        assert missing == 0
        return df
    # L e O nunca ficam negativos: G_puro um pouco acima do span (dentro da validade) da L = 0; a parede do S3 um pouco abaixo do span (dentro da tolerancia da soma) da O = 0
    df = list(normal); df[0] += 1500
    r, lines_ = decide(*sint(dur_queue=df)); txt_ = "\n".join(lines_)
    assert r.startswith("VALIDA") and "nao e tempo do host, e o que sobra do span da via com depois do kernel puro): 0.00%" in txt_, (r, txt_)
    r, lines_ = decide(*sint(fora=-500)); txt_ = "\n".join(lines_)
    assert r.startswith("VALIDA") and "fora do span 0.00%" in r, r
    tot = sum(normal) * 21 // 20 + TOL_GP_NS * NET
    assert sum(normal) * 21 % 20 == 0 and tot == 81100
    assert cl(dur_queue=split_evenly(tot)).startswith("VALIDA")
    r = cl(dur_queue=split_evenly(tot + 1)); assert r.startswith("SEM PROVA (controle da fila cheia") and "G_puro total" in r, r
    for f in (lambda s: s[:-1], lambda s: s + [dict(s[0])], lambda s: [s[1], s[0]] + s[2:], lambda s: [dict(x, gpu_ns="abc") if k == 30 else x for k, x in enumerate(s)],
              lambda s: [dict(x, gpu_ns="-5") if k == 30 else x for k, x in enumerate(s)], lambda s: [dict(x, gap_ns="1.5") if k == 30 else x for k, x in enumerate(s)],
              lambda s: [dict(x, launches="nan") if k == 30 else x for k, x in enumerate(s)], lambda s: [dict(x, stage="soma2") if k == 30 else x for k, x in enumerate(s)],
              lambda s: [dict(x, lane="sem") if k == 30 else x for k, x in enumerate(s)], lambda s: [x for x in s if x["request"] != "5"], lambda s: s + [dict(s[0], request="35")],
              lambda s: [dict(x, case="p4") if k == 30 else x for k, x in enumerate(s)]):
        assert decide(*sint(evcol=f))[0].startswith("SEM PROVA"), f
    # ---- estrutura: SEM PROVA com cada campo ausente, nao numerico, NaN, negativo ou nao inteiro em qualquer pedido ----
    ped_e = pid("p2", "com", 0)
    for campo in CAMPOS_PEDIDO:
        r_, p_, s_, e_ = sint(); r_ = [x for x in r_ if not (x["pedido"] == str(ped_e) and x["campo"] == campo)]
        assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA"), campo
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
    assert cl(ger={"pedidos": "40"}).startswith("SEM PROVA") and cl(ger={"segmentos_gravados": "21"}).startswith("SEM PROVA") and cl(sem=("segmentos_gravados",)).startswith("SEM PROVA")
    assert cl(ger={"stages_recorded": "10"}).startswith("SEM PROVA") and cl(ger={"stages_recorded": "12"}).startswith("SEM PROVA") and cl(sem=("stages_recorded",)).startswith("SEM PROVA")
    assert cl(fios=2).startswith("SEM PROVA") and cl(fios=4).startswith("SEM PROVA")
    for k, v in CHAVES_FIXAS:
        assert cl(chaves={kk: ("outra" if kk == k else vv) for kk, vv in CHAVES_FIXAS}).startswith("SEM PROVA"), k
    assert cl(chaves={"chave_densa": "v2a", "chave_experts": "v2a", "chave_agrupamento": "grade", "chave_encadeia": "x"}).startswith("VALIDA")
    for lim in (("1e-6", None), (None, "1e-5")):
        l = (lim[0] or rust_e(CRUZ_L2), lim[1] or rust_e(CRUZ_ABS))
        assert cl(lims=l).startswith("SEM PROVA"), lim
    for k in ("vram_pico_processo", "vram_teto_nominal", "lim_cruzado_l2", "lim_cruzado_abs", "ref_ids_iguais", "ref_hashes_iguais", "fios", "chave_densa", "pedidos"):
        assert cl(sem=(k,)).startswith("SEM PROVA"), k
    assert cl(ger={"vram_teto_nominal": str(TETO_NOMINAL + 1)}).startswith("SEM PROVA")
    n_ult = str(len(ROTEIRO))
    r_, p_, s_, e_ = sint(); r2 = [x for x in r_ if x["pedido"] != n_ult]; assert decide(r2, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); p2_ = [x for x in p_ if x["pedido"] != n_ult]; assert decide(r_, p2_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); [x.update(via="sem") for x in r_ if x["pedido"] == "1"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); [x.update(descartado="0") for x in r_ if x["pedido"] == "2"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); r_.append(dict(r_[0])); assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); r_.append({"pedido": "35", "caso": "p2", "via": "ref", "descartado": "0", "campo": "x", "valor": "1"}); assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); del r_[5]["valor"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); r_[5][None] = ["extra"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); r_[5]["pedido"] = "x"; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); p_ = [x for x in p_ if not (x["pedido"] == str(ped_e) and x["passo"] == "3")]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); [x.update(ms="abc") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); [x.update(id="1") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); [x.update(margem="nan") for x in p_ if x["pedido"] == str(ped_e) and x["passo"] == "3"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); [x.update(valor="999") for x in r_ if x["pedido"] == str(ped_e) and x["campo"] == "decode_mediana_ms"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    r_, p_, s_, e_ = sint(); [x.update(valor="54") for x in r_ if x["pedido"] == str(ped_e) and x["campo"] == "prefill_tokens"]; assert decide(r_, p_, s_, e_)[0].startswith("SEM PROVA")
    # falha fechada: qualquer excecao interna vira SEM PROVA
    assert decide(None, None, None, None)[0].startswith("SEM PROVA")
    assert decide([{"x": 1}], [], [], [])[0].startswith("SEM PROVA")
    assert decide(*sint(ger={"vram_pico_processo": "x"}))[0].startswith("SEM PROVA")
    # ---- revisao 296 (B2): a retencao tem de segurar a GPU: descida >= span - tolerancia, em todo pedido fila ----
    Sq = sum(DURATION0) * nlayers
    tolq = TOL_SUM_NS * nlayers
    for dq_, esperado in ((Sq - tolq, "VALIDA"), (Sq - tolq - 1, "SEM PROVA (controle da fila cheia")):
        r = cl(cam={(iq, "evt_descent_ns"): dq_})
        assert r.startswith(esperado) and (esperado == "VALIDA" or ("pedido %d" % iq in r and "descida incoerente com o span" in r)), (dq_, esperado, r)
    dqd = [i_ for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1) if c_ == "p2" and v_ == "queue" and d_ == 1][0]
    r = cl(cam={(dqd, "evt_descent_ns"): Sq - tolq - 1}); assert r.startswith("SEM PROVA (controle da fila cheia") and "descida incoerente com o span" in r, r   # vale tambem no descartado
    # cenario "a retencao falhou": a via fila sai igual a via com (a GPU comecou cedo); a descida fica abaixo do span e a janela e SEM PROVA, nunca VALIDA KERNELS
    r = cl(queue_failed=True); assert r.startswith("SEM PROVA (controle da fila cheia") and "antecede a marca de liberacao" in r and "a retencao nao segurou a fila" in r, r
    def nlayers_of(i_):   # camadas de S3 do pedido i_ (40 por passo de decode do prompt)
        return CAMADAS * dict(CASOS)[ROTEIRO[i_ - 1][0]]
    # ---- revisao 297 (P1): a descida longa e so coerencia; a prova de fila cheia e CAUSAL (ordem da marca de liberacao x primeiro evento do S3, por camada, so na via fila) ----
    # o cenario do revisor: retencao falhou (a GPU comecou antes da liberacao), descida da via fila alongada de proposito (73 us/camada contra span de 72 us): a coerencia passa, a evidencia causal recusa
    rv, pv, sv, ev_ = sint(queue_failed=True, fora=80000, cobertura=0.5)
    ncv = CAMADAS * 16
    for x_ in rv:
        if x_["via"] == "queue" and x_["campo"] == "evt_descent_ns":
            x_["valor"] = str(73000 * CAMADAS * int(next(y["valor"] for y in rv if y["pedido"] == x_["pedido"] and y["campo"] == "evt_steps")))
    r, ls_ = decide(rv, pv, sv, ev_)
    assert r.startswith("SEM PROVA (controle da fila cheia") and "antecede a marca de liberacao" in r and "VALIDA" not in r, r
    # liberacao correta (contadores ok) com a mesma descida alongada: VALIDA (a descida maior que o span e coerente)
    r = cl(fora=80000, cobertura=0.5, cam={(iq, "evt_descent_ns"): 73000 * nlayers}); assert r.startswith("VALIDA"), r
    # cada contador, em cada pedido fila (inclusive o descartado): violacao, sem marca e contagem menor que as camadas = SEM PROVA; o texto diz qual
    for pf_ in [i_ for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1) if v_ == "queue"]:
        r = cl(cam={(pf_, "evt_queue_order_violation"): 1, (pf_, "evt_queue_order_ok"): nlayers_of(pf_) - 1}); assert r.startswith("SEM PROVA (controle da fila cheia") and "pedido %d" % pf_ in r and "antecede a marca de liberacao em 1 camadas" in r, (pf_, r)
        r = cl(cam={(pf_, "evt_queue_order_missing"): 1, (pf_, "evt_queue_order_ok"): nlayers_of(pf_) - 1}); assert r.startswith("SEM PROVA (controle da fila cheia") and "pedido %d" % pf_ in r and "indisponivel em 1 camadas" in r, (pf_, r)
        r = cl(cam={(pf_, "evt_queue_order_ok"): nlayers_of(pf_) - 1}); assert r.startswith("SEM PROVA (controle da fila cheia") and "conferida em %d de %d camadas" % (nlayers_of(pf_) - 1, nlayers_of(pf_)) in r, (pf_, r)
        r = cl(cam={(pf_, "evt_queue_order_ok"): 0}); assert r.startswith("SEM PROVA (controle da fila cheia"), (pf_, r)
    # fronteira: todas as camadas ok = VALIDA; uma a menos ou a mais = SEM PROVA
    assert cl().startswith("VALIDA") and cl(cam={(iq, "evt_queue_order_ok"): nlayers + 1}).startswith("SEM PROVA")
    # os contadores de ordem fora da via fila (ref, sem, com) sao zero: qualquer valor e SEM PROVA (a estrutura recusa)
    for lane_, campo_ in itertools.product(("ref", "sem", "com"), ("evt_queue_order_ok", "evt_queue_order_violation", "evt_queue_order_missing")):
        r = cl(cam={([i_ for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1) if c_ == "p2" and v_ == lane_][0], campo_): 1}); assert r.startswith("SEM PROVA") and ("fora da via fila" in r or "contaram sem a chave" in r), (lane_, campo_, r)
    # coerencia continua valendo sozinha: ordem ok em tudo mas descida menor que o span menos a tolerancia = SEM PROVA
    r = cl(cam={(iq, "evt_descent_ns"): Sq - tolq - 1}); assert r.startswith("SEM PROVA (controle da fila cheia") and "descida incoerente com o span" in r, r
    # ---- revisao 297 (P3): o fixture do revisor: G_puro (5300 ns) um pouco acima do span da via com (5000 ns): residuo ASSINADO negativo, piso aplicado, teto do span pelo SP da via com ----
    r, ls_ = decide(*sint(dur=[5000] * NET, dur_queue=[5300] * NET, gap=[0] * NET, fora=12000, cobertura=0.5)); t_ = "\n".join(ls_)
    assert r.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "classe KERNELS" in r, r
    assert "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) -0.1320 ms/token" in t_, t_
    assert "(iii) residuo ASSINADO R = SP - G_puro = (i) + (ii da via com) = -0.1320 ms/token (dentro da tolerancia da identidade); L = max(0, R) = 0.0000 ms/token (piso APLICADO: R negativo vira zero)" in t_, t_
    assert "eliminar o span inteiro (SP da via com, 2.200 ms/token) 1.275x do passo" in t_ and "eliminar todo o L 1.000x do passo" in t_, t_
    assert "nao e tempo do host" in t_ and "igual a (i) + (ii)" not in t_ and "o que o host acrescenta" not in t_, t_
    # sem o piso (G_puro abaixo do span) o relato diz que ele nao foi aplicado
    r, ls_ = decide(*sint()); assert any("piso nao aplicado" in l for l in ls_), ls_
    # ---- revisao 296 (C): o custo dos proprios eventos entra em L e P da via com; a classe so vale se for a mesma sem ele ----
    DC = [10000, 2000, 12000, 3000, 4000, 4000, 1000, 6000, 3000, 2000, 3000]   # 50 us de kernel puro por camada
    GC = [0] + [3000] * 10                                                         # 30 us de preparo do host dentro do span (L)
    base_c = dict(dur=DC, gap=GC, fora=24000, cobertura=0.5)                                      # fora do span 24 us: parede 104 us, G_puro/P 48,1%
    r, ls_ = decide(*sint(over=0.01, **base_c)); assert r.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, r
    r, ls_ = decide(*sint(over=0.03, **base_c)); assert r.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos") and "crua LANCAMENTO" in r and "sem o custo dos eventos KERNELS" in r, r
    for ov_ in (0.0, -0.02):   # custo zero ou negativo (com mais rapido que sem): sem correcao, a classe crua
        r = cl(over=ov_, **base_c); assert r.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, (ov_, r)
    r, ls_ = decide(*sint(over=0.03, **base_c)); assert any("custo dos proprios eventos" in l and "classes por leitura: crua LANCAMENTO" in l for l in ls_), ls_
    r, ls_ = decide(*sint(**base_c)); assert any("custo dos proprios eventos (parede do passo com menos sem" in l and "0.1" in l for l in ls_), ls_   # o delta e relatado
    r, ls_ = decide(*sint(over=-0.02, **base_c)); assert any("custo dos proprios eventos (parede do passo com menos sem, nos mesmos prompts): 0.0000 ms/token = 0.00% do passo" in l for l in ls_), ls_   # delta negativo vale 0
    W_, Gp_, P_ = Fraction(100), Fraction(20), Fraction(60)
    cv = {"Gp": Gp_, "L": Fraction(20), "O": Fraction(10), "P": P_, "W": W_, "base_gap": Fraction(0), "event_cost": Fraction(0)}
    assert variants(cv) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "LANCAMENTO", "sem a folga de base": "LANCAMENTO", "sem os dois": "LANCAMENTO"}
    assert variants({**cv, "event_cost": Fraction(20)}) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "KERNELS", "sem a folga de base": "LANCAMENTO", "sem os dois": "KERNELS"}   # delta igual a L: L' = 0
    assert variants({**cv, "event_cost": Fraction(19)})["sem o custo dos eventos"] == "HOST" and variants({**cv, "event_cost": Fraction(21)})["sem o custo dos eventos"] == "KERNELS"
    assert variants({**cv, "base_gap": Fraction(20)}) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "LANCAMENTO", "sem a folga de base": "HOST", "sem os dois": "HOST"}   # folga de base igual a L
    # ---- revisao 296 (D): L em partes; a folga entre marcas nao e tempo de lancamento do host ----
    DK = [1000] * NET
    # controle 1: o MESMO custo entre marcas nas duas vias e nenhuma espera do host: aparece como BASE (folga das duas vias, delta dos intervalos zero), nunca como lancamento do host
    r, ls_ = decide(*sint(dur=[10000] * NET, gap=[0] * NET, fora=2000, record_cost=500, record_cost_queue=500, cobertura=0.5)); t_ = "\n".join(ls_)
    assert r.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "classe KERNELS" in r, r
    assert "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) 0.0000 ms/token" in t_ and "via com 0.2000 ms/token, via fila (base, com a GPU segurada) 0.2000 ms/token" in t_, t_
    assert "o que o host acrescenta" not in t_ and "o que o host acrescenta" not in r and "L do kernel" not in t_
    # a folga de base decide: L cru passa de 8% do passo e vira LANCAMENTO, mas sem a base (folga da via fila) cai abaixo: NAO DECIDE, nunca LANCAMENTO
    DB = [3600] * 10 + [4000]   # 40 us de kernel puro por camada
    r, ls_ = decide(*sint(over=0.0, dur=DB, gap=[0] + [1850] * 10, fora=20000, record_cost=200, record_cost_queue=200, cobertura=0.5))
    assert r.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos ou da folga de base") and "crua LANCAMENTO" in r and "sem a folga de base NADA" in r, r
    # o caso do revisor (kernels de 5000 ns, espera do host zero, 500 ns entre marcas, 6000 ns fora dos kernels): com o custo nas duas vias a folga de base passa de 5% do span mais o piso por transicao (fila nao e controle: SEM PROVA; no revisor da 301 o custo subiu de 500 para 1500 ns por transicao, porque 500 cabe no piso de 1000);
    # so na via com (fila com folga zero) o L e todo folga entre marcas, e o relato nunca o chama de tempo do host
    r = cl(dur=[5000] * NET, gap=[0] * NET, fora=6000, record_cost=1500, record_cost_queue=1500); assert r.startswith("SEM PROVA (controle da fila cheia") and "queue lane sanity violated" in r, r
    r, ls_ = decide(*sint(dur=[5000] * NET, gap=[0] * NET, fora=6000, record_cost=500)); t_ = "\n".join(ls_)
    assert "classe LANCAMENTO" not in r and "o que o host acrescenta" not in t_ and "o que o host acrescenta" not in r and "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) 0.0000 ms/token" in t_, (r, t_)
    # controle 2: uma espera injetada ENTRE fim(k-1) e ini(k) aparece ENTRE MARCAS (folga da via com, base da fila zero), nao no intervalo do kernel
    r, ls_ = decide(*sint(dur=DK, gap=[0] * NET, fora=2000, between=[0] + [3000] * 10)); t_ = "\n".join(ls_)
    assert r.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, r
    assert "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) 0.0000 ms/token" in t_ and "via com 1.2000 ms/token, via fila (base, com a GPU segurada) 0.0000 ms/token" in t_, t_
    # a espera entre o ini e o lancamento (gap) e o contrario: cai no intervalo do kernel, folga zero
    r, ls_ = decide(*sint(dur=DK, gap=[0] + [3000] * 10, fora=2000)); t_ = "\n".join(ls_)
    assert "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) 1.2000 ms/token" in t_ and "via com 0.0000 ms/token, via fila (base, com a GPU segurada) 0.0000 ms/token" in t_, t_
    # ordem das classes: estrutura > REPROVA > SEM PROVA de caminho > NAO DECIDE > dispersao > eventos > soma x parede > overhead > VALIDA
    assert cl(falhas={ped_e: 1}, nan_em={(ped_e, "prefill_resto_s"): "nan"}).startswith("SEM PROVA")
    assert cl(falhas={ped_e: 1}, cam={(ped_e, "copia_divididos"): 0}).startswith("REPROVA (corretude")
    disp = {pid("p2", "sem", 0): DEC["sem"] * 1.2}
    assert cl(cam={(ped_e, "copia_divididos"): 0}, ms=disp).startswith("SEM PROVA (caminho")
    assert cl(ms=disp, ref_ids="false").startswith("NAO DECIDE")
    assert cl(ms={**disp, **msv("com", DEC["sem"] * 1.5)}).startswith("SEM PROVA (janela invalida")
    assert cl(cam={(ic, "evt_lost"): 1}, over=0.1).startswith("SEM PROVA (eventos:")                  # evento perdido vence o overhead
    assert cl(cam={(ic, "evt_lost"): 1}, ms=disp).startswith("SEM PROVA (janela invalida")           # dispersao vence o evento perdido
    assert cl(cam={(ic, "evt_s3_wall_ns"): 1}, over=0.1).startswith("SEM PROVA (intervalos")           # soma x parede vence o overhead
    assert cl(cam={(ic, "evt_lost"): 1, (ic, "evt_s3_wall_ns"): 1}).startswith("SEM PROVA (eventos:")   # eventos vencem soma x parede
    # ---- relato: numeros do S3 sintetico ----
    r, linhas = decide(*sint())
    txt = "\n".join(linhas)
    assert "  decisao em p2 e p4 (medidas com e fila;" in txt and "G_puro (kernels com a fila cheia, via fila): 61.90% do S3" in txt and "L = max(0, SP - G_puro) (residuo dentro do span, com o piso em zero;" in txt and "23.81%" in txt
    assert "O (fora do span: entrada, descida, espera): 14.29%" in txt
    assert "tetos teoricos" in txt and "por kernel (ms/token de G_puro | ms/token de G normal | ms/token de delta do intervalo ini->fim, com menos fila" in txt and "relato p1" in txt and "relato p3" in txt and "overhead dos eventos com/sem" in txt and "descida unica" in txt
    assert "via fila (controle, a stream segurada ate o host soltar): ms/passo" in txt
    for e in STAGES:
        assert f"{e} " in txt, e
    # calculo direto: 52 us de kernel puro por camada x 40 camadas = 2,080 ms/token; L = 20 us x 40 = 0,800 ms/token; S3 84 us x 40 = 3,360 ms/token; lancamentos 40 por token por etapa
    assert "2.080 ms/token" in txt and "0.800 ms/token" in txt and "3.360 ms/token" in txt and "| 40 |" in txt, txt
    # por kernel (soma): G_puro do exp_gate_up 10 us x 40 = 0,4000; G normal 10 us; L do kernel 0; a etapa seguinte tem G normal 4 us (2 de preparo): L do kernel 0,0800
    assert "exp_gate_up 0.4000 | 0.4000 | 0.0000 | 40 |" in txt and "exp_silu 0.0800 | 0.1600 | 0.0800 | 40 |" in txt, txt
    # validade da mesma execucao, no formato do produtor REAL (janela-g16s.sh)
    r_, p_, s_, e_ = sint()

    def val(estado="VALIDA", rc="0", ver="VALIDO", a="a", b="b", c="c", d="d", seg="OK"):
        return f"{VALIDADE_CAB}\nestado={estado}\nrc={rc}\nveredito={ver}\nseguranca={seg}\nresumo_sha256={a}\npassos_sha256={b}\nseg_sha256={c}\nevt_sha256={d}\nFIM-VALIDADE\n"
    assert decide_com_validade(r_, p_, s_, e_, val(), "a", "b", "c", "d")[0].startswith("VALIDA (")
    for t in (None, "", "lixo", val().replace(VALIDADE_CAB, "G16P-VALIDADE v1"), val().replace("FIM-VALIDADE\n", ""), val(estado="INVALIDA", ver="SEM PROVA", rc="3"),
              val(rc="3"), val(ver="SEM PROVA"), val(estado="INVALIDA", rc="0", ver="VALIDO"), val(a="x"), val(b="x"), val(c="x"), val(d="x"), val().replace("estado=VALIDA\n", ""), val().replace("resumo_sha256=a\n", ""),
              val().replace("seg_sha256=c\n", ""), val().replace("evt_sha256=d\n", ""), val(seg="FALHA"), val(seg="ausente"), val(seg="ok"), val().replace("seguranca=OK\n", "")):
        assert decide_com_validade(r_, p_, s_, e_, t, "a", "b", "c", "d")[0].startswith("SEM PROVA"), t
    assert decide_com_validade(r_, p_, s_, e_, val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b", "c", "d")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade(r_, p_, s_, e_, val(estado="INVALIDA", rc="3", ver="REPROVA", seg="FALHA"), "a", "b", "c", "d")[0].startswith("SEM PROVA (etapa de seguranca")
    assert decide_com_validade(r_, p_, s_, e_, val(estado="VALIDA", seg="FALHA"), "a", "b", "c", "d")[0].startswith("SEM PROVA (registro contraditorio")
    assert decide_com_validade(r_, p_, s_, e_, val().replace("FIM-VALIDADE", "OUTRA-COISA"), "a", "b", "c", "d")[0].startswith("SEM PROVA")
    assert decide_com_validade(r_, p_, s_, e_, 12345, "a", "b", "c", "d")[0].startswith("SEM PROVA (erro interno")
    assert decide_com_validade([], [], [], [], val(estado="INVALIDA", rc="3", ver="REPROVA"), "a", "b", "c", "d", erro_leitura="tabela ilegivel")[0].startswith("REPROVA (veredito do teste")
    assert decide_com_validade([], [], [], [], val(), "a", "b", "c", "d", erro_leitura="x")[0].startswith("SEM PROVA")
    assert decide_com_validade(None, None, None, None, val(), "a", "b", "c", "d")[0].startswith("SEM PROVA")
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
        erro, resumo, passos, seg, evt = None, [], [], [], []
        try:
            resumo, passos, seg, evt = (le_tsv(pref + ".resumo.tsv", COLS_RESUMO), le_tsv(pref + ".passos.tsv", COLS_PASSOS), le_tsv(pref + ".seg.tsv", COLS_SEG), le_tsv(pref + ".evt.tsv", COLS_EVT))
        except (OSError, ValueError, csv.Error) as e:
            erro = f"{type(e).__name__}: {e}"
        v = relatorio(resumo, passos, seg, evt, le_arquivo(os.path.join(pasta, "validade-g16s.txt")), sha(pref + ".resumo.tsv"), sha(pref + ".passos.tsv"), sha(pref + ".seg.tsv"), sha(pref + ".evt.tsv"), erro)
        return 0 if v.startswith("VALIDA") else 1
    except Exception as e:
        print(f"DECISAO: SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
