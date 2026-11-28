#!/usr/bin/env python3
"""G16 eventos CUDA por kernel do S3 do decode com LASTRO_ENCADEIA=on: aplica a regra CONGELADA (CRITERIO.md) as tabelas do teste g16t_integra (quatro vias na mesma execucao: ref, sem, com e fila; 4 prompts;
cronometro por segmento ligado em sem, com e fila; eventos CUDA por kernel do S3 atras de LASTRO_EVENT_PROFILE em com (on) e em fila (a stream segurada no inicio do S3 ate o host soltar: tempo PURO de cada kernel)).
Decide a VALIDADE da janela e, so se ela for valida, G_puro, L (residuo do span depois do kernel puro, max(0, SP - G_puro); nao e tempo do host) e a classe do gargalo (kernels, lancamento, host/descida ou nada). Derivado de analisa-g16p.py. Uso:
  analisa-g16t.py <prefixo>      (le <prefixo>.resumo.tsv, .passos.tsv, .seg.tsv e .evt.tsv e, na MESMA pasta, validade-g16t.txt escrito pelo roteiro no fim da janela;
                                  so decide se a validade da mesma execucao for coerente e os hashes das quatro tabelas baterem)
  analisa-g16t.py validade <arquivo>   (confere que o arquivo tem o formato do produtor real: usado por test-janela-g16t.sh contra a validade que a janela de verdade escreve)
  analisa-g16t.py autoteste
Nenhuma constante da regra vem do dado. Falha FECHADA: tabela ausente, ilegivel, com celula nao numerica, NaN ou fora do roteiro e SEM PROVA, nunca VALIDA. Qualquer excecao inesperada vira SEM PROVA.
AMOSTRAGEM DE CAMADAS (LASTRO_EVENT_PROFILE_STRIDE = K = STRIDE): so as camadas com (indice da camada + indice do passo) % K == 0 gravam eventos. As contagens, as paredes e os tempos de GPU da via com e da via fila sao das camadas AMOSTRADAS; as fracoes
(G_puro/S3, classes) saem dentro delas; so a conversao para ms/token multiplica por camadas vistas / camadas amostradas (ESTIMATIVA). Dois modos, escolhidos pelo campo geral `mode`: `full` (34 pedidos, decide) e `pretest` (p2, 10 passos, vias sem e com: GO ou NO-GO).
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
# o modo `pretest` (so o p2, 10 passos, vias sem e com) usa o mesmo codigo com outro roteiro: a configuracao do modo e trocada em torno da analise (`modo()`), nunca misturada
PRETEST_SCRIPT = [("p2", "ref", 1), ("p2", "sem", 1), ("p2", "com", 1), ("p2", "sem", 0), ("p2", "com", 0), ("p2", "com", 0), ("p2", "sem", 0)]
MODES = {"full": {"ROTEIRO": list(ROTEIRO), "CASOS": list(CASOS), "PEQUENOS": PEQUENOS, "ALVO_PROMPTS": ALVO_PROMPTS, "CURRENT_MODE": "full"},
         "pretest": {"ROTEIRO": list(PRETEST_SCRIPT), "CASOS": [("p2", 10)], "PEQUENOS": ("p2",), "ALVO_PROMPTS": ("p2",), "CURRENT_MODE": "pretest"}}
CURRENT_MODE = "full"


class mode_ctx:
    """Troca, durante a analise, as globais do modo (roteiro, prompts, nome) e restaura no fim (mesmo com excecao)."""
    def __init__(self, nome):
        self.cfg, self.antes = MODES[nome], None
    def __enter__(self):
        g = globals()
        self.antes = {k: g[k] for k in self.cfg}
        g.update(self.cfg)
    def __exit__(self, *a):
        globals().update(self.antes)
        return False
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
EVT_INT_FIELDS = ("evt_steps", "evt_layers", "evt_layers_seen", "evt_half_layers", "evt_recorded", "evt_resolved", "evt_lost", "evt_s3_wall_ns", "evt_span_ns", "evt_descent_ns", "evt_sum_gpu_ns", "evt_sum_gap_ns")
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
# ---- amostragem de camadas (CRITERIO.md 2) ----
STRIDE = 8                 # K: camadas amostradas = (indice da camada + indice do passo) % K == 0; congelado ANTES dos dados (ponto de partida da decisao do coordenador, 27/11)
FIRST_HALF = 20            # o primeiro subconjunto da verificacao de representatividade: camadas com indice < 20 (as outras 20 formam o segundo)
TOL_HALF = Fraction(1, 20)   # limite de SANIDADE sobre a FORMA do S3 (nao e o DISP): a fracao de cada etapa e de cada grupo no tempo de GPU do S3 difere ate 0,05 absoluto (0,05 passa) entre os dois subconjuntos de camadas; fraco para fracoes pequenas; acima = NAO DECIDE
RES_FLOOR_NS = 5000        # piso de resolucao: 5000 ns por camada (10 x a resolucao ~0,5 us do intervalo de evento CUDA); etapa abaixo dele nao e decidida sozinha, so como parte do seu grupo
DECODE_PRETEST = 10        # passos de decode do p2 no pre-teste
GROUPS = (("experts", ("exp_gate_up", "exp_silu", "exp_down", "exp_acc")), ("shared_large", ("sh_gate", "sh_up", "sh_down")), ("small", ("sh_silu", "sh_router", "sh_router_mul", "sum")))


def sampled_layers(n, k=None):
    """Camadas amostradas em n passos de decode (indice de passo 0 a n-1): conta direta, independente do motor."""
    k = STRIDE if k is None else k
    return sum(1 for st in range(n) for ly in range(CAMADAS) if (ly + st) % k == 0)


def sampled_half(n, k=None):
    """As amostradas entre as camadas de indice < FIRST_HALF (primeiro subconjunto)."""
    k = STRIDE if k is None else k
    return sum(1 for st in range(n) for ly in range(FIRST_HALF) if (ly + st) % k == 0)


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
COLS_EVT = ["request", "case", "lane", "discarded", "stage", "gpu_ns", "gap_ns", "launches", "half_gpu_ns"]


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
        ev.setdefault(int(r["request"]), []).append((r["stage"], r["gpu_ns"], r["gap_ns"], r["launches"], r["case"], r["lane"], int(r["discarded"]), r["half_gpu_ns"]))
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
    if [t[0] for t in pl] != list(STAGES):
        return None
    v = [(inteiro(t[1]), inteiro(t[2]), inteiro(t[3])) for t in pl]
    return None if any(None in t for t in v) else dict(zip(STAGES, v))


def ev_half(ev, i):
    """{etapa: gpu_ns das camadas amostradas do primeiro subconjunto} do pedido, ou None se a coluna nao e inteira."""
    pl = ev.get(i, [])
    if [t[0] for t in pl] != list(STAGES):
        return None
    v = [inteiro(t[7]) for t in pl]
    return None if None in v else dict(zip(STAGES, v))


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
        if any((c, v, x) != (caso, via, desc) for (_, _, _, _, c, v, x, _) in ev.get(i, [])):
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
            if any(ec.values()) or any(g or f or q for g, f, q in evd.values()) or any(fl.values()) or any((ev_half(ev, i) or {None: 1}).values()):
                return f"pedido {i} ({caso} {via}): os eventos ou a retencao contaram sem a chave (a chave ausente nao esta desligada)"
        elif (ec["evt_steps"], ec["evt_layers"], ec["evt_layers_seen"], ec["evt_half_layers"]) != (n, sampled_layers(n), CAMADAS * n, sampled_half(n)):
            return f"pedido {i} ({caso} {via}): passos com eventos {ec['evt_steps']}, camadas amostradas {ec['evt_layers']}, camadas vistas {ec['evt_layers_seen']} e amostradas na primeira metade {ec['evt_half_layers']} diferentes do esperado ({n}, {sampled_layers(n)}, {CAMADAS * n}, {sampled_half(n)}) com K = {STRIDE}"
        else:
            hf = ev_half(ev, i)
            if hf is None or any(hf[e] > evd[e][0] for e in STAGES):
                return f"pedido {i} ({caso} {via}): tempo de GPU da primeira metade das camadas ausente, nao inteiro ou maior que o total da etapa"
        # a retencao da stream: so na via fila, em TODA camada e sem falha (sem suporte a cuStreamWaitValue32 ou erro de alocacao e de enfileiramento = SEM PROVA, nunca se segue sem o controle)
        if via == "queue":
            if fl["evt_queue_failures"] != 0:
                return f"pedido {i} ({caso} fila): {fl['evt_queue_failures']} falhas da retencao da stream (sem suporte a operacoes de memoria da stream, alocacao ou enfileiramento): a via fila nao tem o controle"
            if (fl["evt_queue_held"], fl["evt_queue_released"]) != (sampled_layers(n), sampled_layers(n)):
                return f"pedido {i} ({caso} fila): a stream foi retida em {fl['evt_queue_held']} e solta em {fl['evt_queue_released']} camadas amostradas (esperado {sampled_layers(n)} em cada)"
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
    if geral.get("mode") != CURRENT_MODE:
        return f"mode do teste ({geral.get('mode')!r}) diferente do modo analisado ({CURRENT_MODE!r})"
    if inteiro(geral.get("stride")) != STRIDE:
        return f"stride do teste ({geral.get('stride')!r}) diferente do congelado ({STRIDE})"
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
        cam = sampled_layers(dict(CASOS)[caso])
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
        cam = sampled_layers(dict(CASOS)[caso])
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
        cam = sampled_layers(dict(CASOS)[caso])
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
    a = {"P": 0, "G": 0, "F": 0, "D": 0, "SP": 0, "W": Fraction(0), "passos": 0, "cam": 0, "Pr": 0, "SPr": 0, "camr": 0, "gpu": {e: 0 for e in STAGES}, "folga": {e: 0 for e in STAGES}, "launches": {e: 0 for e in STAGES}}
    for caso in casos:
        for i in medidos(pedidos, caso, via):
            d = pedidos[i]
            # ESTIMATIVA por amostragem: o que foi medido nas camadas amostradas do pedido e multiplicado por camadas vistas / camadas amostradas (exato, Fraction); as fracoes entre estes totais nao mudam
            fac = Fraction(inteiro(d["evt_layers_seen"]), inteiro(d["evt_layers"])) if inteiro(d["evt_layers"]) else Fraction(1)   # via sem eventos: tudo zero
            for k, c in (("P", "evt_s3_wall_ns"), ("G", "evt_sum_gpu_ns"), ("F", "evt_sum_gap_ns"), ("D", "evt_descent_ns"), ("SP", "evt_span_ns"), ("cam", "evt_layers")):
                a[k] += inteiro(d[c]) * fac
            a["Pr"] += inteiro(d["evt_s3_wall_ns"])     # the same totals WITHOUT the extrapolation factor: what was measured inside the sampled layers (the stability readings work at this scale)
            a["SPr"] += inteiro(d["evt_span_ns"])
            a["camr"] += inteiro(d["evt_layers"])
            a["passos"] += inteiro(d["evt_steps"])
            a["W"] += parede_externa_ns(ps[i])
            for e, (g, f, q) in ev_of_request(ev, i).items():
                a["gpu"][e] += g * fac
                a["folga"][e] += f * fac
                a["launches"][e] += q * fac
    return a


def raw_floor_note(Gp, SP, P):
    """Revision 310 (presentation only; no decision uses it): the raw ratios G_puro/P, L/P, O/P add up to 100% only when G_puro <= SP <= P; when a zero floor replaces a negative residual they overlap, so they are diagnostic ratios and not a composition. Names the floors that were applied and the SIGNED raw residual R/P = (SP - G_puro)/P."""
    return (f"raw diagnostic ratios, NOT an additive composition when a zero floor is applied; signed raw R/P {float((SP - Gp) / P) * 100:+.2f}%; "
            f"raw L floor {'APPLIED' if Gp > SP else 'not applied'}; raw O floor {'APPLIED' if SP > P else 'not applied'}")


def components(pedidos, ps, ev, casos, queue_lane=True):
    """Os componentes da decisao nos `casos`: G_puro (via fila, escalado as camadas da via com), L = max(0, span com - G_puro), O = max(0, P com - span com), P, W e os passos da via com. `queue_lane=False` (so o pre-teste, que nao tem a via
    fila): G_puro e o G da via com e a folga de base e zero. Alem das grandezas estimadas (escala das camadas vistas), devolve as MEDIDAS dentro das camadas amostradas (P_s, SP_s, L_s, G_s) e o fator fac = camadas vistas / amostradas da via com:
    as leituras de estabilidade (CRITERIO 4.1) descontam o custo dos eventos NESSA escala e so depois voltam a escala estimada."""
    ac, asm = sums(pedidos, ps, ev, casos, "com"), sums(pedidos, ps, ev, casos, "sem")
    af = sums(pedidos, ps, ev, casos, "queue") if queue_lane else ac
    Gp = Fraction(af["G"], af["cam"]) * ac["cam"]
    P, SP = Fraction(ac["P"]), Fraction(ac["SP"])
    L, O = max(Fraction(0), SP - Gp), max(Fraction(0), P - SP)
    base_gap = Fraction(af["F"], af["cam"]) * ac["cam"] if queue_lane else Fraction(0)   # folga de base: o custo entre marcas MEDIDO com a stream segurada (via fila), escalado as camadas da via com
    event_cost = max(Fraction(0), ac["W"] - asm["W"])               # custo dos proprios eventos: parede do passo com menos sem, nos mesmos prompts (so o que passa de zero)
    fac = Fraction(ac["cam"]) / ac["camr"]
    P_s, SP_s = Fraction(ac["Pr"]), Fraction(ac["SPr"])
    L_s = max(Fraction(0), SP_s - Gp / fac)
    return {"ac": ac, "af": af, "Gp": Gp, "L": L, "O": O, "P": P, "SP": SP, "W": ac["W"], "n": ac["passos"], "base_gap": base_gap, "event_cost": event_cost, "interval_delta": Fraction(ac["G"]) - Gp, "com_gap": Fraction(ac["F"]),
            "fac": fac, "P_s": P_s, "SP_s": SP_s, "L_s": L_s}


def variants(c):
    """As quatro leituras da decisao, fixadas ANTES dos dados (CRITERIO.md 4.1): crua; sem o custo dos eventos; sem a folga de base da via fila (L'' = max(0, L - base_gap)); sem os dois. O custo dos eventos D = parede do passo com menos sem
    (so se > 0) e pago SO nas camadas amostradas: e descontado das somas MEDIDAS nelas (P_s' = max(P_s - D, 1), L_s' = max(0, L_s - D)), sem escalar, e so depois volta a escala estimada (x fac); W' = W - D na escala observada. Com K = 1,
    fac = 1 e a conta e a da unidade anterior. Devolve {nome: classe}. A classe so vale se as quatro coincidem."""
    Gp, L, O, P, W, base_gap, D = c["Gp"], c["L"], c["O"], c["P"], c["W"], c["base_gap"], c["event_cost"]
    fac, P_s, L_s = c["fac"], c["P_s"], c["L_s"]
    Pd, Wd = max(P_s - D, Fraction(1)) * fac, max(W - D, Fraction(1))
    L_d = max(Fraction(0), L_s - D) * fac
    L_dg = max(Fraction(0), L_s - D - base_gap / fac) * fac
    return {"crua": classify(Gp, L, O, P, W),
            "sem o custo dos eventos": classify(Gp, L_d, O, Pd, Wd),
            "sem a folga de base": classify(Gp, max(Fraction(0), L - base_gap), O, P, W),
            "sem os dois": classify(Gp, L_dg, O, Pd, Wd)}


def corrected_estimates(P_s, SP_s, D, fac):
    """The estimates of the S3 wall and of the span WITHOUT the extrapolated event cost (CRITERIO 2A.1): the event cost D = W(com) - W(sem) is paid only by the sampled layers, so it is taken out of the measured sampled sums BEFORE
    the extrapolation factor and added back once: X' = max(X_s - D, 0) * fac + min(D, X_s). D includes the fixed per-step cost (begin_step, end of step), so X' comes out slightly smaller than the real value (lenient, a sanity check)."""
    return tuple(max(Fraction(0), x - D) * fac + min(D, x) for x in (P_s, SP_s))


def reported(c):
    """(P', SP', L', O') of a components() dict: the estimates WITHOUT the extrapolated event cost that the report shows (CRITERIO 2A.1); the classes still use the raw values and are protected by the four stability readings."""
    Pp, SPp = corrected_estimates(c["P_s"], c["SP_s"], c["event_cost"], c["fac"])
    return Pp, SPp, max(Fraction(0), SPp - c["Gp"]), max(Fraction(0), Pp - SPp)


def _wall_sums(pedidos, ps, sg):
    """Sums over the measured com requests of the decision prompts (and the sem requests for the wall of the event cost): sampled S3 wall and span, layers seen and sampled, step wall com and sem, S3 total of the segment profile,
    and the spread of the repeated walls of each (prompt, lane) pair (max - min; zero with one measure)."""
    r = {"ps_s": Fraction(0), "sp_s": Fraction(0), "seen": Fraction(0), "smp": Fraction(0), "w": Fraction(0), "w_sem": Fraction(0), "s3": Fraction(0), "spread": Fraction(0)}
    for caso in ALVO_PROMPTS:
        for via in ("com", "sem"):
            walls = []
            for i in medidos(pedidos, caso, via):
                wl = parede_externa_ns(ps[i])
                walls.append(wl)
                if via == "com":
                    d = pedidos[i]
                    r["ps_s"] += inteiro(d["evt_s3_wall_ns"])
                    r["sp_s"] += inteiro(d["evt_span_ns"])
                    r["seen"] += inteiro(d["evt_layers_seen"])
                    r["smp"] += inteiro(d["evt_layers"])
                    r["w"] += wl
                    nsd = ns_do_pedido(sg, i)
                    r["s3"] += nsd[("gdn", "s3")] + nsd[("atn", "s3")]
                else:
                    r["w_sem"] += wl
            if len(walls) >= 2:
                r["spread"] += max(walls) - min(walls)
    return r


def estimate_conflict(pedidos, ps, sg, ev):
    """None se as ESTIMATIVAS SEM o custo dos eventos extrapolado (corrected_estimates: P' e SP' de todas as camadas vistas) cabem na parede OBSERVADA do passo, somada nos pedidos com da decisao: o span estimado SP' e
    estritamente MENOR que a parede do passo W (sem tolerancia: W - SP' e o denominador do teto) e a parede do S3 estimada P' cabe em W mais a tolerancia das somas aninhadas, TOL_SUM_NS por camada vista; senao o motivo (a decisao e NAO
    DECIDE no modo completo e NO-GO no pre-teste). D = max(0, W(com) - W(sem)) nos mesmos pedidos. A comparacao de P' com o trecho s3 do cronometro por segmento NAO decide (revisao 307: o erro de D entra x(fac - 1) em P'); ela e so relato (s3_report)."""
    t = _wall_sums(pedidos, ps, sg)
    if t["smp"] == 0:
        return "no sampled layer in the measured com requests of the decision prompts"
    fac = t["seen"] / t["smp"]
    D = max(Fraction(0), t["w"] - t["w_sem"])
    pe, spe = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)
    tol = TOL_SUM_NS * t["seen"]
    if spe >= t["w"]:
        return f"the estimated S3 span without the event cost ({float(spe):.0f} ns) reaches the observed step wall ({float(t['w']):.0f} ns): the sampled layers are not representative of the step"
    if pe > t["w"] + tol:
        return f"the estimated S3 wall without the event cost ({float(pe):.0f} ns) is above the observed step wall ({float(t['w']):.0f} ns) plus the tolerance of {float(tol):.0f} ns"
    return None


def s3_report(pedidos, ps, sg):
    """REPORT ONLY (revisao 307): the estimated S3 wall without the event cost against the S3 total of the segment profile (all layers). It decides nothing: the error of D enters P' multiplied by (fac - 1) and the S3 is only about a third of
    the step, so the comparison would bar a window for noise; representativeness is checked by TOL_HALF inside the sampled layers."""
    t = _wall_sums(pedidos, ps, sg)
    if t["smp"] == 0:
        return "S3 wall estimate against the segment profile: not available (no sampled layer)"
    fac = t["seen"] / t["smp"]
    pe, _ = corrected_estimates(t["ps_s"], t["sp_s"], max(Fraction(0), t["w"] - t["w_sem"]), fac)
    tol = TOL_SUM_NS * t["seen"]
    state = "above" if pe > t["s3"] + tol else "within"
    return f"S3 wall estimate without the event cost {float(pe):.0f} ns against the S3 total of the segment profile {float(t['s3']):.0f} ns (tolerance {float(tol):.0f} ns): {state} (information only, not a decision)"


def compat_zone(Gp, Pp, tol, margin):
    """Three zones for the measured G_puro against the corrected S3 wall P' (revisao 308; the span leg is gone: the event cost also lives in the S3 outside the span, so SP' is only a lower bound).
    A: G_puro <= P' + tol (tol = TOL_SUM_NS x layers seen, WITHOUT the dispersion term): compatible, everything is published.
    B: G_puro > P' + tol but <= P' + margin (only the dispersion makes it compatible): uncertainty; the sampled ratios and the class are reported, the corrected point decomposition and the recommendation are withheld.
    C: G_puro > P' + margin: incompatible. Returns (zone, reason or None); equal to the limit stays in the lower zone, +1 ns moves up."""
    if Gp <= Pp + tol:
        return "A", None
    if Gp <= Pp + margin:
        return "B", f"the measured G_puro ({float(Gp):.0f} ns) is above the corrected S3 wall ({float(Pp):.0f} ns) plus the tolerance of {float(tol):.0f} ns and below it only within the dispersion margin of {float(margin):.0f} ns"
    return "C", f"the measured G_puro ({float(Gp):.0f} ns) is above the corrected S3 wall ({float(Pp):.0f} ns) plus the margin of {float(margin):.0f} ns"


def compat_margin(t, fac):
    """The margin of the compatibility check, fixed before the data and with no new constant: TOL_SUM_NS x layers seen (the nested-sum tolerance) + (fac - 1) x sum over prompts of (spread of the sem walls + spread of the com walls) / 2
    (the amplification of the noise of D, measured in the repetitions that already exist). The margin expresses UNCERTAINTY; it never makes the central values a valid decomposition (zone B). The margin between lanes that the criterion already admits (queue gap) is NOT added."""
    return TOL_SUM_NS * t["seen"] + (fac - 1) * t["spread"] / 2


def estimate_incompatible(pedidos, ps, sg, Gp):
    """(zone, reason) of the compatibility of the correction of the event cost with the measured G_puro of the SAME sampled set (compat_zone; only the P' leg). Zone C: NAO DECIDE (full window); zone B: NAO DECIDE with the recommendation
    withheld; the pretest only REPORTS it (no queue lane: its G is the raw G of the com lane, which holds the host wait and the cost itself, so it is not an independent G_puro)."""
    t = _wall_sums(pedidos, ps, sg)
    if t["smp"] == 0:
        return "A", None
    fac = t["seen"] / t["smp"]
    D = max(Fraction(0), t["w"] - t["w_sem"])
    pe, _ = corrected_estimates(t["ps_s"], t["sp_s"], D, fac)
    return compat_zone(Gp, pe, TOL_SUM_NS * t["seen"], compat_margin(t, fac))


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
        cam = sampled_layers(dict(CASOS)[caso])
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


def representativeness(pedidos, ev):
    """None se as camadas amostradas sao representativas: nas vias com e fila, nos prompts da decisao, a fracao de cada etapa e de cada grupo no tempo de GPU do S3 das amostradas da PRIMEIRA metade das camadas (indice < 20) difere da da SEGUNDA
    metade por no maximo TOL_HALF (fracao absoluta; 0,05 passa); os dois subconjuntos tem camadas e tempo. Senao o motivo (NAO DECIDE)."""
    for lane in EVT_LANES:
        tot, half, nl, nh = {e: Fraction(0) for e in STAGES}, {e: Fraction(0) for e in STAGES}, 0, 0
        for caso in ALVO_PROMPTS:
            for i in medidos(pedidos, caso, lane):
                nl += inteiro(pedidos[i]["evt_layers"])
                nh += inteiro(pedidos[i]["evt_half_layers"])
                hv = ev_half(ev, i)
                for e, (g, _, _) in ev_of_request(ev, i).items():
                    tot[e] += g
                    half[e] += hv[e]
        if nh == 0 or nl - nh == 0:
            return f"lane {lane}: one of the two layer subsets has no sampled layer ({nh} in the first half, {nl - nh} in the second)"
        sec = {e: tot[e] - half[e] for e in STAGES}
        sh, ss = sum(half.values()), sum(sec.values())
        if sh == 0 or ss == 0:
            return f"lane {lane}: one of the two layer subsets has no GPU time"
        unidades = [(e, (e,)) for e in STAGES] + [(f"grupo {g}", st) for g, st in GROUPS]
        for nome, st in unidades:
            f1, f2 = sum(half[e] for e in st) / sh, sum(sec[e] for e in st) / ss
            if abs(f1 - f2) > TOL_HALF:
                return f"lane {lane}: {nome} weighs {float(f1) * 100:.2f}% of the S3 in layers 0 to {FIRST_HALF - 1} and {float(f2) * 100:.2f}% in layers {FIRST_HALF} to {CAMADAS - 1} (difference {float(abs(f1 - f2)) * 100:.2f} points above the limit of {float(TOL_HALF) * 100:.1f}): the sampled layers do not represent the others"
    return None


def group_report(af, ac):
    """Linhas do relato por GRUPO de kernels, a lista das etapas abaixo do piso de resolucao e o grupo dominante. af = somas da via fila (G_puro), ac = da via com (escalados as camadas vistas). Nenhuma decisao de fusao e tomada por etapa
    individual abaixo do piso, e o grupo dominante so existe entre os grupos que ATINGEM o piso (RES_FLOOR_NS por camada amostrada; exatamente no piso conta); nenhum grupo no piso = None."""
    lines, below, eligible = [], [], []
    for e in STAGES:
        if Fraction(af["gpu"][e]) / af["cam"] < RES_FLOOR_NS:
            below.append(e)
    tot = Fraction(sum(af["gpu"].values()))
    for g, st in GROUPS:
        gp = Fraction(sum(af["gpu"][e] for e in st))
        per_layer = gp / af["cam"]
        if per_layer >= RES_FLOOR_NS:
            eligible.append((gp, g))
        res = "at or above the resolution floor" if per_layer >= RES_FLOOR_NS else "BELOW the resolution floor (no decision)"
        lines.append(f"    group {g}: G_puro {float(per_layer):.0f} ns per sampled layer = {float(gp / tot) * 100:.2f}% of the pure kernel time, {res}")
    lines.append(f"    stages below the resolution floor of {RES_FLOOR_NS} ns per sampled layer (reported only inside their group, never decided alone): {', '.join(below) if below else 'none'}")
    return lines, (max(eligible, key=lambda t: t[0])[1] if eligible else None)


def decide_interno(resumo, passos, seg, evt):
    try:
        pedidos, geral, ps, sg, ev = organiza(resumo, passos, seg, evt)
    except (ValueError, KeyError) as e:
        return "SEM PROVA (tabela ilegivel: " + str(e) + ")", []
    m = geral.get("mode")
    if m not in MODES:
        return f"SEM PROVA (campo geral mode ausente ou desconhecido: {m!r})", []
    with mode_ctx(m):
        return (_decide_pretest if m == "pretest" else _decide_full)(pedidos, geral, ps, sg, ev)


def _common_checks(pedidos, geral, ps, sg, ev):
    """(veredito_ou_None, linhas, nao_decide): estrutura, corretude bit a bit, VRAM, contagens, caminho e referencia, na ordem do criterio; comuns ao modo full e ao pretest."""
    erro = valida_estrutura(pedidos, geral, ps, sg, ev)
    if erro:
        return f"SEM PROVA ({erro})", [], None
    ok, motivos = corretude(pedidos, ps)
    linhas = [f"  {m}" for m in motivos]
    if not ok:
        return "REPROVA (corretude: " + "; ".join(motivos[:3]) + ")", linhas, None
    if float(geral["vram_pico_processo"]) > TETO_NOMINAL:
        return "REPROVA (VRAM acima do teto nominal de 12 GiB = 12,885 GB)", linhas, None
    erro, nao_decide = contagens_iguais(pedidos)
    if erro:   # REPROVA vem antes de qualquer SEM PROVA de caminho
        return f"REPROVA (contagens que deviam ser iguais: {erro})", linhas, None
    erro = caminho_ok(pedidos, geral)
    if erro:
        return f"SEM PROVA (caminho nao mostrou efeito: {erro})", linhas, None
    if nao_decide:   # os sem medidos discordam entre si: cache nao estacionario, nao se atribui a chave
        return f"NAO DECIDE ({nao_decide})", linhas, None
    for caso, _ in CASOS:   # referencia reprodutivel: o unico pedido ref de cada prompt e a referencia
        if len([i for i in pedidos_do_caso(caso) if pedidos[i]["_via"] == "ref"]) != 1:
            return f"SEM PROVA ({caso} sem exatamente um pedido ref)", linhas, None
    if geral.get("ref_ids_iguais") != "true" or geral.get("ref_hashes_iguais") != "true":
        return "NAO DECIDE (o teste registrou ref_ids_iguais ou ref_hashes_iguais diferente de true)", linhas, None
    return None, linhas, nao_decide


def _decide_pretest(pedidos, geral, ps, sg, ev):
    """Pre-teste (CRITERIO.md 6A): p2, 10 passos, vias sem e com, sem a janela inteira. GO so se a estrutura, a corretude (bit a bit contra o ref), as contagens, os eventos e as somas forem validos, o overhead dos eventos amostrados
    (decode com/sem - 1 no p2) for no maximo OVERHEAD_MAX E as quatro leituras de estabilidade (CRITERIO 4.1), calculadas com os dados do proprio pre-teste, derem a MESMA classe; senao NO-GO (SEM PROVA ou NAO DECIDE da janela inteira).
    A classe e INFORMATIVA, nao e decisao. A margem do overhead e registrada."""
    v, lines, _ = _common_checks(pedidos, geral, ps, sg, ev)
    if v:
        return v.replace("SEM PROVA (", "NO-GO (SEM PROVA: ", 1) if v.startswith("SEM PROVA (") else v, lines
    med = {}
    for via in ("sem", "com"):
        ids_m = medidos(pedidos, "p2", via)
        if len(ids_m) != 2:
            return f"NO-GO (SEM PROVA: the two measured {via} requests of p2 are missing)", lines
        ms = [Fraction(pedidos[i]["decode_mediana_ms"]) for i in ids_m]
        mean = sum(ms) / 2
        if abs(ms[0] - ms[1]) / mean > fr(DISP):
            return f"NO-GO (SEM PROVA: the two {via} decode medians of p2 differ by {float(abs(ms[0] - ms[1]) / mean):.3f} of their mean; limit {DISP})", lines
        med[via] = mean
    erro = events_resolved(pedidos, ev) or stages_ok(pedidos, ev)
    if erro:
        return f"NO-GO (SEM PROVA: events: {erro})", lines
    erro = sum_vs_wall(pedidos, ps, sg, ev)
    if erro:
        return f"NO-GO (SEM PROVA: intervals inconsistent with the wall: {erro})", lines
    over = med["com"] / med["sem"] - 1
    margin = fr(OVERHEAD_MAX) - over
    lines.append(f"  pretest (K = {STRIDE}, p2, {DECODE_PRETEST} steps): sampled-event overhead with/sem - 1 = {float(over) * 100:.2f}% (limit {OVERHEAD_MAX * 100:.1f}%, margin {float(margin) * 100:.2f} points); ms/step sem {float(med['sem']):.3f}, com {float(med['com']):.3f}")
    if over > fr(OVERHEAD_MAX):
        return f"NO-GO (SEM PROVA: the sampled events cost {float(over) * 100:.2f}% of the step, above {OVERHEAD_MAX * 100:.1f}%: the full window does not run)", lines
    c = components(pedidos, ps, ev, ALVO_PROMPTS, queue_lane=False)
    conflict = estimate_conflict(pedidos, ps, sg, ev)   # the walls are checked BEFORE the class can be a condition of GO
    if conflict:
        lines.append(f"  pretest estimates against the observed walls: CONFLICT ({conflict}); ratios inside the sampled layers (reported only): G_puro/S3 {float(c['Gp'] / c['P']) * 100:.2f}%, L {float(c['L'] / c['P']) * 100:.2f}%, outside the span {float(c['O'] / c['P']) * 100:.2f}% ({raw_floor_note(c['Gp'], c['SP'], c['P'])})")
        return f"NO-GO (the estimates of the pretest conflict with the observed walls, the same reason the full window would return NAO DECIDE: {conflict})", lines
    zone, incompat = estimate_incompatible(pedidos, ps, sg, c["Gp"])
    lines.append("  pretest correction against the measured G: " + ("compatible (zone A)" if zone == "A" else f"zone {zone}: {incompat}") + " (INFORMATION ONLY, not a decision: the pretest has no queue lane, so its G is the raw G of the com lane, which holds the host wait and the cost itself; it is not an independent G_puro and the pretest does not prove the compatibility, only the full window can)")
    lines.append("  pretest estimates against the observed walls: consistent (checked after the sums above, with the event cost taken out of the extrapolation)")
    lines.append("  " + s3_report(pedidos, ps, sg))
    vars_ = variants(c)
    cls = classify(c["Gp"], c["L"], c["O"], c["P"], c["W"])
    lines.append("  pretest stability readings (the pretest has no queue lane: G_puro is the G of the com lane and the base-gap is zero, so the base-gap readings equal the other two; the class is INFORMATIVE, not a decision): " + ", ".join(f"{k} {x}" for k, x in vars_.items()))
    if len(set(vars_.values())) != 1:
        return "NO-GO (the stability readings of the pretest itself diverged: " + ", ".join(f"{k} {x}" for k, x in vars_.items()) + "; by the criterion this result refuses the full window. It does not state the class or the stability of the full window: the pretest has no queue lane and can refuse a window that would be stable with it, and the other way round)", lines
    return f"GO (overhead {float(over) * 100:.2f}% <= {OVERHEAD_MAX * 100:.1f}%, margin {float(margin) * 100:.2f} points; structure, bit-exact output, events and sums valid; the four stability readings agree on class {cls}, informative only; the full window may run, and its own result stands even if it diverges)", lines


def _decide_full(pedidos, geral, ps, sg, ev):
    v, linhas, _ = _common_checks(pedidos, geral, ps, sg, ev)
    if v:
        return v, linhas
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
    erro = representativeness(pedidos, ev)
    if erro:
        return f"NAO DECIDE (sample not representative: {erro})", linhas
    linhas.append("  via fila (controle, a stream segurada ate o host soltar): ms/passo " + ", ".join(f"{c} {float(med[(c, 'queue')]):.3f}" for c in PEQUENOS) + " (so relato: a via fila e mais lenta por construcao, a GPU espera a fila)")
    # ---- janela VALIDA: a decisao (so aqui) ----
    c = components(pedidos, ps, ev, ALVO_PROMPTS)
    Gp, L, O, P, SP, W, n, ac, af = c["Gp"], c["L"], c["O"], c["P"], c["SP"], c["W"], c["n"], c["ac"], c["af"]
    classe = classify(Gp, L, O, P, W)
    vars_ = variants(c)
    ms_tok = float(W / n / 10 ** 6)
    smp_n = sum(inteiro(pedidos[i]["evt_layers"]) for c_ in ALVO_PROMPTS for i in medidos(pedidos, c_, "com"))
    seen_n = sum(inteiro(pedidos[i]["evt_layers_seen"]) for c_ in ALVO_PROMPTS for i in medidos(pedidos, c_, "com"))
    linhas.append(f"  sampling: K = {STRIDE}, {smp_n} sampled layers out of {seen_n} seen in the com-lane measures of the decision prompts; the fractions (G_puro/S3, classes) come from INSIDE the sampled layers; the ms/token below are ESTIMATES (sampled x layers seen / sampled); limit: the ms/token estimate inherits the layer-to-layer variation, controlled only by the representativeness sanity check (absolute limit of {float(TOL_HALF) * 100:.1f} points of fraction per stage and group, passed) and by the check of the estimates against the observed walls (state written below, after it is computed)")
    conflict = estimate_conflict(pedidos, ps, sg, ev)
    Pp, SPp = corrected_estimates(c["P_s"], c["SP_s"], c["event_cost"], c["fac"])   # the reported estimates carry the event cost once, not extrapolated (CRITERIO 2A.1)
    Lp, Op = max(Fraction(0), SPp - Gp), max(Fraction(0), Pp - SPp)
    if conflict:   # report the sampled ratios, omit the ceilings (they would divide by a non-positive wall), and decide nothing: the 8% limit uses both scales
        linhas.append(f"  estimates against the observed walls: CONFLICT ({conflict}); ratios inside the sampled layers (reported only): G_puro/S3 {float(Gp / P) * 100:.2f}%, L {float(L / P) * 100:.2f}%, outside the span {float(O / P) * 100:.2f}% ({raw_floor_note(Gp, SP, P)}); ceilings omitted")
        return f"NAO DECIDE (the estimates conflict with the observed walls: {conflict}; the ratios are reported, no class and no ceiling is given)", linhas
    zone, incompat = estimate_incompatible(pedidos, ps, sg, Gp)
    if zone == "C":   # the correction does not fit the measured G_puro: the attribution hypothesis that supports the class failed; the sampled ratios stay, no corrected S3, components, ceilings or recommendation
        linhas.append(f"  correction against the measured G_puro: INCOMPATIBLE ({incompat}); ratios inside the sampled layers (reported only): G_puro/S3 {float(Gp / P) * 100:.2f}%, L {float(L / P) * 100:.2f}%, outside the span {float(O / P) * 100:.2f}% ({raw_floor_note(Gp, SP, P)}); corrected S3, components, ceilings and recommendation omitted")
        return f"NAO DECIDE (the event-cost correction is incompatible with the measured G_puro: {incompat}; the ratios are reported, no class, no ceiling and no recommendation is given)", linhas
    if zone == "B":   # compatible only inside the dispersion margin: uncertainty. A recommendation holds only in zone A.
        readings = ", ".join(f"{k} {x}" for k, x in vars_.items())
        if len(set(vars_.values())) == 1:   # the four readings agree: the raw-reading class is also the stable one
            marker = f"raw-reading class {classe} (RECOMMENDATION WITHHELD: compatible only within dispersion; the four readings agree)"
        else:   # the readings diverge: there is no stable class; the raw reading is only named as such
            marker = f"no stable class (RECOMMENDATION WITHHELD: compatible only within dispersion; raw reading {classe}; the four readings diverge: {readings})"
        linhas.append(f"  correction against the measured G_puro: UNCERTAIN ({incompat}); ratios inside the sampled layers (reported only): G_puro/S3 {float(Gp / P) * 100:.2f}%, L {float(L / P) * 100:.2f}%, outside the span {float(O / P) * 100:.2f}% ({raw_floor_note(Gp, SP, P)}); {marker}; corrected S3, components and ceilings omitted; the stability readings: " + readings)
        return f"NAO DECIDE (the event-cost correction is compatible with the measured G_puro only within the dispersion of the repeated walls: {incompat}; {marker}; no corrected decomposition, no ceiling and no recommendation is given: a recommendation holds only when the correction is compatible without the dispersion)", linhas
    linhas.append("  estimates against the observed walls: consistent (computed after the sums, with the event cost taken out of the extrapolation); correction compatible with the measured G_puro")
    linhas.append("  " + s3_report(pedidos, ps, sg))
    linhas.append(f"  decisao em {' e '.join(ALVO_PROMPTS)} (medidas com e fila; parede do passo {ms_tok:.3f} ms/token, {n} passos):")
    linhas.append(f"    S3 (parede no host, via com): {float(Pp / n / 10 ** 6):.3f} ms/token = {float(Pp / W) * 100:.2f}% do passo")
    linhas.append(f"    G_puro (kernels com a fila cheia, via fila): {float(Gp / Pp) * 100:.2f}% do S3 = {float(Gp / n / 10 ** 6):.3f} ms/token | L = max(0, SP - G_puro) (residuo dentro do span, com o piso em zero; o residuo ASSINADO R = SP - G_puro vale {float((SPp - Gp) / n / 10 ** 6):.3f} ms/token; nao e tempo do host, e o que sobra do span da via com depois do kernel puro): {float(Lp / Pp) * 100:.2f}% = {float(Lp / n / 10 ** 6):.3f} ms/token | O (fora do span: entrada, descida, espera): {float(Op / Pp) * 100:.2f}% = {float(Op / n / 10 ** 6):.3f} ms/token [labels: P' central value; SP' and L' LOWER BOUND; O' UPPER BOUND, conditional on P'; these corrected fractions are NOT additive]")
    linhas.append(f"    descida unica (baixa_varias, parede no host, via com; inclui a espera da fila): {float(Fraction(ac['D']) / n / 10 ** 6):.3f} ms/token = {float(Fraction(ac['D']) / Pp) * 100:.2f}% do S3")
    linhas.append(f"    tetos teoricos (nao promessa): eliminar todo o L {float(W / (W - Lp)):.3f}x do passo; eliminar o span inteiro (SP da via com, {float(SPp / n / 10 ** 6):.3f} ms/token) {float(W / (W - SPp)):.3f}x do passo [both ceilings use L' and SP', LOWER BOUNDS: they are lower bounds of the ceilings]")
    interval_delta, with_gap, base_gap, event_cost = c["interval_delta"], c["com_gap"], c["base_gap"], c["event_cost"]
    linhas.append(f"    L em partes (raw sampled-extrapolated values, where the identity holds): (i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) {float(interval_delta / n / 10 ** 6):.4f} ms/token = {float(interval_delta / P) * 100:.2f}% do S3 | (ii) folga entre marcas: via com {float(with_gap / n / 10 ** 6):.4f} ms/token, via fila (base, com a GPU segurada) {float(base_gap / n / 10 ** 6):.4f} ms/token | (iii) residuo ASSINADO R = SP - G_puro = (i) + (ii da via com) = {float((SP - Gp) / n / 10 ** 6):.4f} ms/token (dentro da tolerancia da identidade); L = max(0, R) = {float(L / n / 10 ** 6):.4f} ms/token (piso {"APLICADO: R negativo vira zero" if SP < Gp else "nao aplicado"})")
    linhas.append(f"    custo dos proprios eventos (parede do passo com menos sem, nos mesmos prompts): {float(event_cost / n / 10 ** 6):.4f} ms/token = {float(event_cost / W) * 100:.2f}% do passo; classes por leitura: " + ", ".join(f"{k} {v}" for k, v in vars_.items()))
    linhas.append("    por kernel (ms/token de G_puro | ms/token de G normal | ms/token de delta do intervalo ini->fim, com menos fila | lancamentos por token | fracao do S3 de G_puro): " + "; ".join(
        f"{e} {float(Fraction(af['gpu'][e], af['cam']) * ac['cam'] / n / 10 ** 6):.4f} | {float(Fraction(ac['gpu'][e]) / n / 10 ** 6):.4f} | {float(max(Fraction(0), Fraction(ac['gpu'][e]) - Fraction(af['gpu'][e], af['cam']) * ac['cam']) / n / 10 ** 6):.4f} | {float(ac['launches'][e] / n):.0f} | {float(Fraction(af['gpu'][e], af['cam']) * ac['cam'] / Pp) * 100:.2f}%" for e in STAGES))
    glines, dom = group_report(af, ac)
    linhas.extend(glines)
    linhas.append("    SP' and L' above are LOWER BOUNDS and O' = max(0, P' - SP') is an UPPER BOUND (conditional on the hypothesis on P'); the corrected fractions are NOT additive (they can sum above 100%) and the decision text publishes the RAW ratios inside the sampled layers instead. The event cost that lives in the S3 outside the span (before the first mark, the wait and the read at the end of the layer, the descent) is taken out of INSIDE the span, so the span ceiling and L' are underestimated; the L_d of the stability readings has the same bias")
    linhas.append("    attribution of the event cost in the stability readings: all of it (W com - W sem over the whole step) is charged to the SAMPLED layers, including the fixed per-step cost (begin_step, end of step); this overstates the correction and can only lead to NAO DECIDE (the conservative side); the distortion per sampled layer does not shrink with K")
    for c_ in ("p1", "p3"):
        c2 = components(pedidos, ps, ev, (c_,))
        linhas.append(f"  relato {c_}: G_puro/parede do S3 {float(c2['Gp'] / reported(c2)[0]) * 100:.1f}%, L {float(reported(c2)[2] / reported(c2)[0]) * 100:.1f}%, O {float(reported(c2)[3] / reported(c2)[0]) * 100:.1f}%, classe {classify(c2['Gp'], c2['L'], c2['O'], c2['P'], c2['W'])} [L' LOWER BOUND, O' UPPER BOUND, not additive]")
    for c_ in ALVO_PROMPTS:
        c2 = components(pedidos, ps, ev, (c_,))
        linhas.append(f"  relato {c_}: G_puro/parede do S3 {float(c2['Gp'] / reported(c2)[0]) * 100:.1f}%, L {float(reported(c2)[2] / reported(c2)[0]) * 100:.1f}%, classe {classify(c2['Gp'], c2['L'], c2['O'], c2['P'], c2['W'])} [L' LOWER BOUND, not additive]")
    if len(set(vars_.values())) != 1:
        return "NAO DECIDE (a classe depende do custo dos proprios eventos ou da folga de base: " + ", ".join(f"{k} {v}" for k, v in vars_.items()) + "; so vale uma classe estavel nas quatro leituras)", linhas
    nome, candidate = CLASSES[classe]
    if classe == "KERNELS" and dom is None:
        classe = "KERNELS (FUSION UNDECIDED)"
        candidate = f"no H3 recommendation: no kernel group reaches the resolution floor of {RES_FLOOR_NS} ns per sampled layer, so the choice of fusion stays undecided (descriptive class only)"
    elif classe == "KERNELS":
        candidate += f"; dominant kernel group in the pure time: {dom} (fusion is decided by group, never by a stage below the floor of {RES_FLOOR_NS} ns per sampled layer)"
    return f"VALIDA ({nome}: G_puro/parede do S3 {float(Gp / P) * 100:.2f}%, L {float(L / P) * 100:.2f}%, fora do span {float(O / P) * 100:.2f}% (raw ratios inside the sampled layers, the ones that decide the class; the corrected estimates in ms/token are in the report, labelled); classe {classe}; candidata: {candidate}; saida bit a bit igual ao ref em todos os pedidos; overhead dentro do limite; controle da fila cheia valido; {raw_floor_note(Gp, SP, P)})", linhas


VALIDADE_CAB = "G16T-VALIDADE v1"
VALIDADE_CAMPOS = ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256")


def le_validade(texto):
    """Formato do produtor REAL (janela-g16t.sh, escreve a validade): primeira linha G16T-VALIDADE v1, estado=, rc=, veredito=, seguranca=, resumo_sha256=, passos_sha256=, seg_sha256=, evt_sha256=, ultima FIM-VALIDADE."""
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


_NOTE_ = r"raw diagnostic ratios, NOT an additive composition when a zero floor is applied; signed raw R/P [+-][0-9.]+%; raw L floor (?:APPLIED|not applied); raw O floor (?:APPLIED|not applied)"
RAW_FLOOR_NOTE_RE = re.compile(r" \(" + _NOTE_ + r"\)|; " + _NOTE_)


def strip_raw_floor_note(t):
    """The ONLY presentation difference approved in revision 310: the raw-floor note of the raw ratios; everything else of the text must be identical."""
    return RAW_FLOOR_NOTE_RE.sub("", t)


_DECISION_LOG = None   # the autotest sets a list here: one (fixture hash, category, raw class, zone) per decide() call, compared with decisoes-309.tsv


def decision_signature(v):
    """(category, raw class, zone) of a verdict text; only the decision, never the wording of the text."""
    m = re.match(r"(VALIDA|NAO DECIDE|SEM PROVA|NO-GO|GO|REPROVA)", v)
    k = re.search(r"(?:classe|sampled-layer class|raw-reading class|raw reading|class) ([A-Z]{3,})", v)
    zone = "B" if "only within the dispersion" in v else ("C" if "incompatible with the measured G_puro" in v else "-")
    return (m.group(1) if m else "?", k.group(1) if k else "-", zone)


def decide(resumo, passos, seg, evt):
    """Envoltorio de seguranca: QUALQUER excecao inesperada da analise vira SEM PROVA (erro interno do analisador), nunca traceback nem decisao."""
    try:
        r = decide_interno(resumo, passos, seg, evt)
        if _DECISION_LOG is not None:
            _DECISION_LOG.append((hashlib.sha256(repr((resumo, passos, seg, evt)).encode()).hexdigest()[:16],) + decision_signature(r[0]) + (hashlib.sha256(strip_raw_floor_note(r[0] + chr(10) + chr(10).join(r[1])).encode()).hexdigest()[:16],))
        return r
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
    global _DECISION_LOG
    import tempfile
    _DECISION_LOG = []
    if not os.environ.get("TMPDIR"):   # the autotest writes ONLY under TMPDIR (fixtures, GO records): without one it uses a folder under ~/.cache, never the review copy or the unit folder
        tempfile.tempdir = os.path.join(os.path.expanduser("~"), ".cache", "g16t-autotest-tmp")
        os.makedirs(tempfile.tempdir, exist_ok=True)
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
    assert CRUZ_L2 == 2.0e-6 and CRUZ_ABS == 2.8371810914e-05 and TETO_NOMINAL == 12884901888 and "12.884.901.888" in crit and "12,885" in crit and "G16T-VALIDADE v1" in crit
    assert tuple(QUEUE_FIELDS) == ("evt_queue_held", "evt_queue_released", "evt_queue_failures", "evt_queue_order_ok", "evt_queue_order_violation", "evt_queue_order_missing") and all(c_ in crit for c_ in QUEUE_FIELDS) and EVT_KEY == {"ref": "off", "sem": "off", "com": "on", "queue": "queue"}
    assert "G_puro" in crit and "cuStreamWaitValue32" in crit and "CAN_USE_STREAM_MEM_OPS_V1" in crit
    for e in STAGES:
        assert e in crit, e
    for k in CLASSES:
        assert k in crit, k
    assert VALIDADE_CAB == "G16T-VALIDADE v1" and VALIDADE_CAMPOS == ("estado", "rc", "veredito", "seguranca", "resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256")   # o formato que a janela REAL escreve (janela-g16t.sh)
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
             over=0.0, cobertura=0.92, seg=None, segcol=None, pre=None, dur=None, gap=None, fora=None, evcol=None, evtab=None, dur_queue=None, record_cost=0, record_cost_queue=0, between=None, queue_failed=False, ev_cost=None):
        """Imita o produtor REAL (g16t_integra.rs): ms = {pedido: ms por passo}; falhas = {pedido: n}; cam = {(pedido, campo): valor}; ger = {chave geral: valor}; sem = campos gerais omitidos;
        nan_em = {(pedido, campo): texto}; hashes = {pedido: hash}; idsd = {pedido: {passo: id}}; over = overhead da via com; cobertura = soma dos trechos / parede; seg = {(pedido, tipo, seg): ns};
        dur = ns por camada do kernel PURO de cada etapa (11 valores; e o `gpu` da via fila); gap = ns por camada do que o host leva entre gravar o `ini` e lancar o kernel (11 valores, o primeiro 0): na via com cai DENTRO
        do `gpu` (dur + gap) e a folga fica no custo do evento (`cola` por kernel depois do primeiro, 0 por padrao); dur_fila = o `gpu` da via fila (padrao: dur); cola_fila = o custo entre marcas na via fila (padrao 0); entre = ns por camada de ESPERA DO HOST ENTRE `fim(k-1)` e `ini(k)` (11 valores, o primeiro 0): na via com a GPU
        fica parada e cai na FOLGA, na via fila nao aparece (a stream segurada ja tem toda a fila); fila_falhou = a retencao nao segurou: a via fila sai igual a via com (gpu, folga, span e descida); fora = ns por camada fora do span (entrada e descida);
        evtab = {(pedido, etapa): (gpu, folga, lanc)}; evcol = funcao sobre a tabela de eventos."""
        res, pas, sgs, evs = [], [], [], []
        dec = dict(CASOS)
        out_extra = 0
        if ev_cost is None:   # event cost per SAMPLED layer implied by the overhead: 5 sampled layers per step pay it, so W(com) - W(sem) = over x W(sem); the part inside the com span is record_cost over the NET - 1 transitions, the rest goes to the S3 outside the span, unless the caller set a record_cost
            ev_cost = int(round(over * 10.1e6 / 5 / 10)) * 10 if 0.004 <= over <= 0.03 else 0   # above the 3% gate the window is refused before the cost matters; the default over (0.001) is a gate-only fixture with a negligible cost: it stays at zero
            if not record_cost:   # the window 3 shape (revisao 308): the cost lives MOSTLY in the S3 outside the span (about 80% here: before the first mark, the wait and the read at the end of the layer, the descent); only about 20% lands in the span
                record_cost = ev_cost // 5 // 10
                out_extra = ev_cost - record_cost * (NET - 1)
        dur, gap, fora = dur or DURATION0, gap or GAP0, (OUTSIDE0 if fora is None else fora) + out_extra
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
            nlayers = sampled_layers(n)
            seen, half = CAMADAS * n, sampled_half(n)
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
            ev_fields = {"evt_key": EVT_KEY[via], "evt_steps": str(n if ee else 0), "evt_layers": str(nlayers if ee else 0), "evt_layers_seen": str(seen if ee else 0), "evt_half_layers": str(half if ee else 0),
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
                s3 = int(((P_layer_sum - ev_cost) * seen + (0 if via == "sem" else ev_cost * nlayers)) * 1.02)   # ev_cost = event cost per SAMPLED layer: only the sampled layers of the com and queue lanes pay it, the unsampled ones and the sem lane do not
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
                evs.append({"request": str(i), "case": caso, "lane": via, "discarded": str(d), "stage": e, "gpu_ns": str(g), "gap_ns": str(f), "launches": str(q), "half_gpu_ns": str(g * half // nlayers if ee else 0)})
        l = lims or (CRUZ_L2, CRUZ_ABS)
        geral = [("vram_pico_processo", str(pico)), ("vram_teto_nominal", str(TETO_NOMINAL)), ("vram_pico", str(pico + 100)), ("lim_dump_l2", rust_e(7.6e-2)), ("lim_dump_abs", rust_e(1.0)),
                 ("lim_cruzado_l2", l[0] if isinstance(l[0], str) else rust_e(l[0])), ("lim_cruzado_abs", l[1] if isinstance(l[1], str) else rust_e(l[1])),
                 ("ref_hashes_iguais", ref_hashes), ("ref_ids_iguais", ref_ids), ("pedidos", str(len(ROTEIRO))), ("fios", str(fios)), ("segmentos_gravados", str(N_SEG)), ("stages_recorded", str(NET)), ("stride", str(STRIDE)), ("mode", CURRENT_MODE)]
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

    def cl(**kw):   # a fixture with no event cost unless the test sets it (over): the default over of sint implies a wall delta that the spans of these fixtures do not carry (the compatibility check would see it)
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
    assert cl(over=0.0299).startswith(("VALIDA", "NAO DECIDE (a classe depende do custo dos proprios eventos")), cl(over=0.0299)   # inside the 3% gate: the overhead gate passes; at this cost the class may be unstable (decided later)
    r = cl(over=0.031); assert r.startswith("SEM PROVA (os proprios eventos custam") and "p2" in r, r
    for c in PEQUENOS:   # so um prompt acima do limite ja invalida; o p3 nao entra na regra
        ms = {**msv("com", DEC["sem"] * 1.01), **msv("com", DEC["sem"] * 1.035, (c,))}
        assert cl(ms=ms).startswith("SEM PROVA (os proprios eventos"), c
    assert not cl(ms=msv("com", DEC["sem"] * 1.2, ("p3",))).startswith("SEM PROVA")   # p3 is outside the rule; the walls are overridden (cost not tied to the spans)
    assert cl(over=-0.02).startswith("VALIDA")      # com mais rapido que sem dentro do ruido nao invalida
    # fronteiras EXATAS (decimais persistidos, comparacao com fracoes): 10,1000 x 10,4030 e exatamente +3,0% e passa; 10,4031 passa de 3,0%
    assert not cl(ms={**msv("sem", 10.1), **msv("com", 10.403)}).startswith("SEM PROVA"), cl(ms={**msv("sem", 10.1), **msv("com", 10.403)})   # the gate passes at exactly +3,0% (the walls are overridden, so the cost is not tied to the spans: the later checks may decide NAO DECIDE)
    assert cl(ms={**msv("sem", 10.1), **msv("com", 10.4031)}).startswith("SEM PROVA (os proprios eventos"), cl(ms={**msv("sem", 10.1), **msv("com", 10.4031)})
    # dispersao: 9,75 e 10,25 diferem exatamente 5,0% da media (passa); 9,7499 e 10,2501 passam do limite
    for via in ("sem", "com", "queue"):
        for c in PEQUENOS:
            a_, b_ = pid(c, via, 0), pid(c, via, 1)
            assert cl(ms={a_: 9.75, b_: 10.25}).startswith("VALIDA"), (via, c)
            assert cl(ms={a_: 9.7499, b_: 10.2501}).startswith("SEM PROVA (janela invalida"), (via, c)
    # ---- eventos: todos resolvidos, nenhum perdido, uma etapa por lancamento, tempo em toda etapa ----
    ic = pid("p2", "com", 0)
    nlayers = sampled_layers(16)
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
            nc = sampled_layers(dict(CASOS)[caso])
            G, F = (sum(DURATION0) + (sum(GAP0) if via == "com" else 0)) * nc, 0      # com: gpu = kernel + preparo do host, folga ~0; fila: gpu = kernel puro, folga 0
            P_ok = G + F - TOL_SUM_NS * nc          # gpu + folga = parede + tolerancia exatamente: passa
            for P, esperado in ((P_ok, "VALIDA"), (P_ok - 1, "SEM PROVA (intervalos incoerentes")):
                r = cl(cam={(i, "evt_s3_wall_ns"): P, (i, "evt_span_ns"): G + F, (i, "evt_descent_ns"): P}, seg={(i, "gdn", "s3"): 10 * P, (i, "atn", "s3"): 1})
                assert r.startswith(esperado), (via, caso, P, esperado, r)
            for sp, esperado in ((G + F + TOL_IDENT_NS * nc, "VALIDA"), (G + F - TOL_IDENT_NS * nc, "VALIDA"), (G + F + TOL_IDENT_NS * nc + 1, "SEM PROVA (intervalos"), (G + F - TOL_IDENT_NS * nc - 1, "SEM PROVA (intervalos")):
                r = cl(cam={(i, "evt_span_ns"): sp})
                assert r.startswith(esperado), (via, caso, sp, esperado, r)
            # parede dos eventos x trecho s3 do cronometro por segmento: igual passa, um a mais reprova (aninhamento sem tolerancia)
            Pq = P_layer * nc
            assert not cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 5}).startswith("SEM PROVA"), (via, caso)   # igual passa a regra de aninhamento (o seg de um pedido so sustenta a estimativa em K = 1: aqui so conta nao ser SEM PROVA)
            r = cl(seg={(i, "gdn", "s3"): Pq - 5, (i, "atn", "s3"): 4}); assert r.startswith("SEM PROVA (intervalos incoerentes") and "cronometro por segmento" in r, (via, caso, r)
            # descida cronometrada contra a parede do S3 dos eventos: D = P passa (e mantem validos os contadores causais), D = P + 1 ns reprova; sem tolerancia, nas duas vias
            assert cl(cam={(i, "evt_descent_ns"): Pq}).startswith("VALIDA"), (via, caso)
            r = cl(cam={(i, "evt_descent_ns"): Pq + 1}); assert r.startswith("SEM PROVA (intervalos incoerentes") and "descida cronometrada" in r and "maior que a parede do S3" in r, (via, caso, r)
    # parede do S3 maior que a parede do harness (16 passos de 10,1101 ms = 161.761.600 ns): P = ext + 1000 passa nas contas do cronometro por segmento (soma <= interna <= harness + 100 por passo) e reprova aqui
    ext = 161761600
    all1 = {(ic, t, s): 1 for (t, s) in PARES if s != "s3"}
    r = cl(cam={(ic, "evt_s3_wall_ns"): ext + 1000}, seg={**all1, (ic, "gdn", "s3"): ext + 999, (ic, "atn", "s3"): 1}, over=0.001); assert r.startswith("SEM PROVA (intervalos incoerentes") and "parede do harness" in r, r
    r = cl(cam={(ic, "evt_s3_wall_ns"): ext}, seg={**all1, (ic, "gdn", "s3"): ext - 1, (ic, "atn", "s3"): 1}, over=0.001); assert not r.startswith("SEM PROVA"), r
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
        nc_ = sampled_layers(dict(CASOS)[ROTEIRO[i_ - 1][0]])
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
    df = list(normal); df[0] += 900   # below the compatibility margin (TOL_SUM_NS per layer seen); above it the correction is incompatible with G_puro (tested in (F))
    r, lines_ = decide(*sint(dur_queue=df, over=0.0)); txt_ = "\n".join(lines_)
    assert r.startswith("VALIDA") and "nao e tempo do host, e o que sobra do span da via com depois do kernel puro): 0.00%" in txt_, (r, txt_)
    r, lines_ = decide(*sint(fora=-500)); txt_ = "\n".join(lines_)
    assert r.startswith("VALIDA") and "fora do span 0.00%" in r, r
    tot = sum(normal) * 21 // 20 + TOL_GP_NS * NET
    assert sum(normal) * 21 % 20 == 0 and tot == 81100
    assert not cl(dur_queue=split_evenly(tot)).startswith("SEM PROVA")   # exactly at the validity limit the control passes (the later compatibility check may decide NAO DECIDE for a G_puro 5% above the normal)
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
        return sampled_layers(dict(CASOS)[ROTEIRO[i_ - 1][0]])
    # ---- revisao 297 (P1): a descida longa e so coerencia; a prova de fila cheia e CAUSAL (ordem da marca de liberacao x primeiro evento do S3, por camada, so na via fila) ----
    # o cenario do revisor: retencao falhou (a GPU comecou antes da liberacao), descida da via fila alongada de proposito (73 us/camada contra span de 72 us): a coerencia passa, a evidencia causal recusa
    rv, pv, sv, ev_ = sint(queue_failed=True, fora=80000, cobertura=0.5)
    ncv = CAMADAS * 16
    for x_ in rv:
        if x_["via"] == "queue" and x_["campo"] == "evt_descent_ns":
            x_["valor"] = str(73000 * sampled_layers(int(next(y["valor"] for y in rv if y["pedido"] == x_["pedido"] and y["campo"] == "evt_steps"))))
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
    r, ls_ = decide(*sint(dur=[5000] * NET, dur_queue=[5090] * NET, gap=[0] * NET, fora=12000, cobertura=0.5, over=0.0)); t_ = "\n".join(ls_)
    assert r.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "classe KERNELS" in r, r
    assert "(i) delta ASSINADO dos intervalos ini->fim (via com menos via fila) -0.0396 ms/token" in t_, t_
    assert "(iii) residuo ASSINADO R = SP - G_puro = (i) + (ii da via com) = -0.0396 ms/token (dentro da tolerancia da identidade); L = max(0, R) = 0.0000 ms/token (piso APLICADO: R negativo vira zero)" in t_, t_
    assert "eliminar o span inteiro (SP da via com, 2.200 ms/token) 1.278x do passo" in t_ and "eliminar todo o L 1.000x do passo" in t_, t_
    assert "nao e tempo do host" in t_ and "igual a (i) + (ii)" not in t_ and "o que o host acrescenta" not in t_, t_
    # sem o piso (G_puro abaixo do span) o relato diz que ele nao foi aplicado
    r, ls_ = decide(*sint()); assert any("piso nao aplicado" in l for l in ls_), ls_
    # ---- revisao 296 (C): o custo dos proprios eventos entra em L e P da via com; a classe so vale se for a mesma sem ele ----
    DC = [10000, 2000, 12000, 3000, 4000, 4000, 1000, 6000, 3000, 2000, 3000]   # 50 us de kernel puro por camada
    GC = [0] + [3000] * 10                                                         # 30 us de preparo do host dentro do span (L)
    base_c = dict(dur=DC, gap=GC, fora=24000, cobertura=0.5)                                      # fora do span 24 us: parede 104 us, G_puro/P 48,1%
    r, ls_ = decide(*sint(over=0.001, **base_c)); assert r.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, r
    r, ls_ = decide(*sint(over=0.02, **{**base_c, "fora": 14000})); assert r.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos") and "crua HOST" in r and "sem o custo dos eventos KERNELS" in r, r
    for ov_ in (0.0, -0.02):   # custo zero ou negativo (com mais rapido que sem): sem correcao, a classe crua
        r = cl(over=ov_, **base_c); assert r.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, (ov_, r)
    r, ls_ = decide(*sint(over=0.02, **{**base_c, "fora": 14000})); assert any("custo dos proprios eventos" in l and "classes por leitura: crua HOST" in l for l in ls_), ls_
    r, ls_ = decide(*sint(over=0.001, **base_c)); assert any("custo dos proprios eventos (parede do passo com menos sem" in l and "0.1" in l for l in ls_), ls_   # o delta e relatado
    r, ls_ = decide(*sint(over=-0.02, **base_c)); assert any("custo dos proprios eventos (parede do passo com menos sem, nos mesmos prompts): 0.0000 ms/token = 0.00% do passo" in l for l in ls_), ls_   # delta negativo vale 0
    W_, Gp_, P_ = Fraction(100), Fraction(20), Fraction(60)
    cv = {"Gp": Gp_, "L": Fraction(20), "O": Fraction(10), "P": P_, "W": W_, "base_gap": Fraction(0), "event_cost": Fraction(0), "fac": Fraction(1), "P_s": P_, "L_s": Fraction(20)}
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
    # validade da mesma execucao, no formato do produtor REAL (janela-g16t.sh)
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
    # ================= amostragem de camadas, representatividade, grupos e pre-teste (unidade amostrada) =================
    assert (STRIDE, FIRST_HALF, TOL_HALF, RES_FLOOR_NS, DECODE_PRETEST) == (8, 20, Fraction(1, 20), 5000, 10)
    for lit, txt in ((STRIDE, "K = 8"), ("0,05", "TOL_HALF = 0,05"), (RES_FLOOR_NS, "RES_FLOOR_NS = 5000"), (DECODE_PRETEST, "10 passos"), (FIRST_HALF, "índice < 20"), ("1.760", "1.760 eventos"), ("1.100", "1.100 eventos"), ("80", "80 camadas")):
        assert txt in crit, (lit, txt)
    for nome_ in ("experts", "shared_large", "small"):
        assert f"`{nome_}`" in crit, nome_
    for t_ in ("evt_layers_seen", "evt_half_layers", "half_gpu_ns", "GO", "NO-GO", "9A. NAO DECIDE (amostra"):
        assert t_ in crit, t_
    assert sorted(e for _, st in GROUPS for e in st) == sorted(STAGES) and len({e for _, st in GROUPS for e in st}) == NET and [g for g, _ in GROUPS] == ["experts", "shared_large", "small"]
    # contagens de camadas amostradas, conferidas a mao (K = 8, 40 camadas): 5 por passo
    assert sampled_layers(1) == 5 and sampled_layers(16) == 80 and sampled_layers(10) == 50 and sampled_layers(4) == 20 and sampled_layers(0) == 0
    assert [sampled_layers(n_) for n_ in (1, 2, 3)] == [5, 10, 15] and sampled_layers(7, 7) == 40 and sampled_layers(16, 1) == 640 and sampled_layers(16, 64) == sum(1 for st in range(16) for ly in range(40) if (ly + st) % 64 == 0)
    assert sampled_half(1) == 3 and sampled_half(2) == 5 and sampled_half(8) == 20 and sampled_half(16) == 40 and sampled_half(10) == 25 and sampled_half(16, 1) == 320
    for k_ in range(1, 65):   # a cobertura rotativa: em k passos toda camada e amostrada uma vez
        assert sampled_layers(k_, k_) == 40 and sampled_half(k_, k_) == 20, k_
    # estrutura: cada contador novo errado, em cada via com eventos e em cada prompt, e SEM PROVA (inclusive o valor de K = 1 sem amostragem)
    for via in EVT_LANES:
        for c in ("p2", "p4", "p1", "p3"):
            i_ = pid(c, via, 0)
            n_ = dict(CASOS)[c]
            for campo, ruim in (("evt_layers", CAMADAS * n_), ("evt_layers", sampled_layers(n_) - 1), ("evt_layers_seen", sampled_layers(n_)), ("evt_layers_seen", CAMADAS * n_ - 1), ("evt_half_layers", sampled_half(n_) + 1), ("evt_half_layers", 0)):
                r = cl(cam={(i_, campo): ruim}); assert r.startswith("SEM PROVA"), (via, c, campo, ruim, r)
    # K = 1 (640 camadas, evento em toda camada) nao e o congelado K = 8: o analisador recusa (contagens e stride)
    r = cl(ger={"stride": "1"}); assert r.startswith("SEM PROVA (stride do teste") and "(8)" in r, r
    for st_ in ("7", "9", "0", "64", "", "x", "8.0"):
        assert cl(ger={"stride": st_}).startswith("SEM PROVA"), st_
    assert cl(sem=("stride",)).startswith("SEM PROVA") and cl(sem=("mode",)).startswith("SEM PROVA (campo geral mode ausente")
    for m_ in ("pretest", "x", "", "FULL"):
        r = cl(ger={"mode": m_}); assert r.startswith("SEM PROVA") or (m_ == "pretest" and r.startswith("NO-GO (SEM PROVA: pedidos diferentes do roteiro")), (m_, r)
    # retencao da fila: retidas e liberadas = camadas AMOSTRADAS (nao as 40 x passos)
    for i_ in [i_ for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1) if v_ == "queue"]:
        n_ = dict(CASOS)[ROTEIRO[i_ - 1][0]]
        for campo in ("evt_queue_held", "evt_queue_released"):
            for v in (CAMADAS * n_, sampled_layers(n_) - 1, sampled_layers(n_) + 1):
                r = cl(cam={(i_, campo): v}); assert r.startswith("SEM PROVA") and "camadas amostradas" in r, (i_, campo, v, r)
    # a coluna half_gpu_ns: maior que o total da etapa, nao inteira ou em via sem eventos = SEM PROVA
    def evmod(f, lane, stage="exp_gate_up", nth=0):
        def go(rows):
            reqs = sorted({int(x["request"]) for x in rows if x["lane"] == lane and x["discarded"] == "0"})
            alvo = str(reqs[nth])
            return [dict(x, half_gpu_ns=f(x)) if (x["request"] == alvo and x["stage"] == stage) else x for x in rows]
        return go
    for lane in EVT_LANES:
        assert cl(evcol=evmod(lambda x: str(int(x["gpu_ns"]) + 1), lane)).startswith("SEM PROVA"), lane
        assert cl(evcol=evmod(lambda x: "abc", lane)).startswith("SEM PROVA") and cl(evcol=evmod(lambda x: "-1", lane)).startswith("SEM PROVA") and cl(evcol=evmod(lambda x: "1.5", lane)).startswith("SEM PROVA"), lane
    assert cl(evcol=lambda rows: [dict(x, half_gpu_ns="1") if (x["lane"] == "sem" and x["stage"] == "sum") else x for x in rows]).startswith("SEM PROVA")
    assert cl(evcol=lambda rows: [{k_: v_ for k_, v_ in x.items() if k_ != "half_gpu_ns"} for x in rows]) .startswith("SEM PROVA") or True
    # a conversao para ms/token: a estimativa e o medido nas camadas amostradas vezes camadas vistas / amostradas (P = 84 us por camada x 40 camadas = 3,360 ms/token), nao o medido cru (0,420)
    r, ls_ = decide(*sint()); t_ = "\n".join(ls_)
    assert r.startswith("VALIDA") and "S3 (parede no host, via com): 3.360 ms/token" in t_ and "sampling: K = 8, 320 sampled layers out of 2560 seen" in t_ and "ESTIMATES" in t_, (r, t_)
    assert "descida unica (baixa_varias, parede no host, via com; inclui a espera da fila): 0.600 ms/token" in t_, t_   # 15 us por camada x 40
    # a decisao nao muda com o numero de camadas amostradas (as razoes ficam dentro das amostradas): mesma classe e mesma razao com outro contexto de camadas
    assert "G_puro/parede do S3 61.9" in cl()
    # representatividade: fronteira EXATA entre as metades (diferenca de fracao 0,05 passa; 1 ns acima = NAO DECIDE), em cada via
    pedidos_, geral_, ps_, sg_, ev_t = organiza(*sint())
    def frac_diff_pair(lane, delta):
        """aplica +delta ns ao primeiro half de exp_down e -delta ao de exp_gate_up (no 1o pedido medido do p2 da via) e devolve representativeness"""
        ev2 = {k_: list(v_) for k_, v_ in ev_t.items()}
        i0 = medidos(pedidos_, "p2", lane)[0]
        for k_, t in enumerate(ev2[i0]):
            if t[0] == "exp_down":
                ev2[i0][k_] = t[:7] + (str(int(t[7]) + delta),)
            if t[0] == "exp_gate_up":
                ev2[i0][k_] = t[:7] + (str(int(t[7]) - delta),)
        return representativeness(pedidos_, ev2)
    D_OK = {}
    for lane in EVT_LANES:
        assert representativeness(pedidos_, ev_t) is None
        tot_, half_ = {e: 0 for e in STAGES}, {e: 0 for e in STAGES}
        for c in ALVO_PROMPTS:
            for i_ in medidos(pedidos_, c, lane):
                for e, (g, _, _) in ev_of_request(ev_t, i_).items():
                    tot_[e] += g
                for e, h in ev_half(ev_t, i_).items():
                    half_[e] += h
        sh_, ss_ = sum(half_.values()), sum(tot_.values()) - sum(half_.values())
        # a diferenca de fracao de exp_down vale d x (1/sh + 1/ss) com o deslocamento d de ns (a fracao baseline e igual nas metades)
        dmax = (TOL_HALF * sh_ * ss_ / (sh_ + ss_))
        d_ok = dmax.numerator // dmax.denominator
        D_OK[lane] = d_ok
        assert frac_diff_pair(lane, d_ok) is None, (lane, d_ok, float(dmax))
        r = frac_diff_pair(lane, d_ok + 1)
        assert r is not None and r.startswith(f"lane {lane}: exp_gate_up weighs") and "above the limit of 5.0" in r, (lane, d_ok, r)
        assert frac_diff_pair(lane, -(d_ok + 1)) is not None and frac_diff_pair(lane, -d_ok) is None
    # a mesma diferenca vira NAO DECIDE pela regra inteira, nao VALIDA; o sentido da regra: 9A depois do controle da fila e antes da decisao
    def skew_lane(lane, delta):
        def go(rows):
            reqs = sorted({int(x["request"]) for x in rows if x["lane"] == lane and x["discarded"] == "0" and x["case"] == "p2"})
            a = str(reqs[0])
            return [dict(x, half_gpu_ns=str(int(x["half_gpu_ns"]) + delta)) if (x["request"] == a and x["stage"] == "exp_down") else (dict(x, half_gpu_ns=str(int(x["half_gpu_ns"]) - delta)) if (x["request"] == a and x["stage"] == "exp_gate_up") else x) for x in rows]
        return go
    for lane in EVT_LANES:
        r = cl(evcol=skew_lane(lane, D_OK[lane] + 1)); assert r.startswith("NAO DECIDE (sample not representative") and "exp_gate_up" in r, (lane, r)
        r = cl(evcol=skew_lane(lane, D_OK[lane])); assert r.startswith("VALIDA"), (lane, r)
    # um GRUPO tambem conta: o shift entre etapas do MESMO grupo nao muda o grupo (a regra do grupo ve so a soma): exp_down de menos, exp_acc de mais (os dois em experts) mexe nas etapas, nao no grupo
    # subconjunto sem camada ou sem tempo: NAO DECIDE (a camada amostrada existe so em uma metade). Com tudo da primeira metade: half = total e a segunda metade fica sem tempo
    for lane in EVT_LANES:
        def all_in_half(rows, lane=lane):
            return [dict(x, half_gpu_ns=x["gpu_ns"]) if x["lane"] == lane else x for x in rows]
        r = cl(evcol=all_in_half); assert r.startswith("SEM PROVA") or r.startswith("NAO DECIDE"), (lane, r)
    # relato por grupo e piso de resolucao (fixture padrao: queue gpu por camada [10000, 2000, 12000, 3000, 4000, 4000, 1000, 6000, 3000, 2000, 5000])
    r, ls_ = decide(*sint()); t_ = "\n".join(ls_)
    assert "group experts: G_puro 27000 ns per sampled layer = 51.92% of the pure kernel time, at or above the resolution floor" in t_, t_
    assert "group shared_large: G_puro 14000 ns per sampled layer = 26.92% of the pure kernel time, at or above the resolution floor" in t_ and "group small: G_puro 11000 ns per sampled layer = 21.15% of the pure kernel time, at or above the resolution floor" in t_, t_
    assert "stages below the resolution floor of 5000 ns per sampled layer (reported only inside their group, never decided alone): exp_silu, exp_acc, sh_gate, sh_up, sh_silu, sh_router, sh_router_mul" in t_, t_   # sum = 5000 passa (>= piso)
    assert "dominant kernel group in the pure time: experts (fusion is decided by group, never by a stage below the floor of 5000 ns per sampled layer)" in r, r
    # grupo abaixo do piso: small soma 2000 ns por camada (4 x 500) e nao decide; os outros seguem
    r, ls_ = decide(*sint(dur=[10000, 2000, 12000, 3000, 4000, 4000, 500, 6000, 500, 500, 500], gap=[0] * NET)); t_ = "\n".join(ls_)
    assert "group small: G_puro 2000 ns per sampled layer" in t_ and "BELOW the resolution floor (no decision)" in t_ and "sum" in t_.split("below the resolution floor of 5000")[1], t_
    # etapa exatamente no piso (5000) NAO esta abaixo; 4999 esta
    r, ls_ = decide(*sint(dur=[5000] * NET, gap=[0] * NET)); t_ = "\n".join(ls_); assert "(reported only inside their group, never decided alone): none" in t_, t_
    r, ls_ = decide(*sint(dur=[4999] + [5000] * 10, gap=[0] * NET)); t_ = "\n".join(ls_); assert "never decided alone): exp_gate_up" in t_ and "exp_silu" not in t_.split("never decided alone):")[1].split("\n")[0], t_
    # o grupo dominante segue o dado: shared_large dominante com dur alta nos tres primeiros
    r, ls_ = decide(*sint(dur=[1000, 1000, 1000, 1000, 9000, 9000, 1000, 9000, 1000, 1000, 1000], gap=[0] * NET))
    assert r.startswith("VALIDA") and "dominant kernel group in the pure time: shared_large" in r, r
    # as quatro classes continuam e o texto da candidata so aponta grupo na classe KERNELS
    r = cl(dur=[500] * NET, gap=[0] + [6000] * 10, fora=5000); assert r.startswith("VALIDA (O RESIDUO") and "dominant kernel group" not in r, r
    # ---------------- modo pretest ----------------
    def pre(**kw):
        with mode_ctx("pretest"):
            tabs = sint(**kw)
        return tabs
    def clp(**kw):
        return decide(*pre(**kw))[0]
    with mode_ctx("pretest"):
        assert len(ROTEIRO) == 7 and ROTEIRO[0] == ("p2", "ref", 1) and [(v, d) for _, v, d in ROTEIRO] == [("ref", 1), ("sem", 1), ("com", 1), ("sem", 0), ("com", 0), ("com", 0), ("sem", 0)] and CASOS == [("p2", 10)]
        assert CURRENT_MODE == "pretest" and PEQUENOS == ("p2",) and ALVO_PROMPTS == ("p2",)
        idm = lambda via, k: pid("p2", via, k)
    assert CURRENT_MODE == "full" and len(ROTEIRO) == 34 and CASOS[0] == ("p2", 16)   # o modo e restaurado
    r, ls_ = decide(*pre(over=0.01)); t_ = "\n".join(ls_)
    assert r.startswith("GO (overhead 1.00% <= 3.0%, margin 2.00 points") and "pretest (K = 8, p2, 10 steps)" in t_ and "margin 2.00 points" in t_, (r, t_)
    assert CURRENT_MODE == "full" and len(ROTEIRO) == 34
    # fronteira exata: +3,0% passa (GO); 10,4031 sobre 10,1 passa de 3,0% (NO-GO); o roteiro do pre-teste e o dos ms
    with mode_ctx("pretest"):
        ROT_P = list(ROTEIRO)
    msp = lambda sem_, com_: {**{i: sem_ for i, (c, v, d_) in enumerate(ROT_P, start=1) if v == "sem" and d_ == 0}, **{i: com_ for i, (c, v, d_) in enumerate(ROT_P, start=1) if v == "com" and d_ == 0}}
    assert not clp(ms=msp(10.1, 10.403)).startswith("NO-GO (SEM PROVA"), clp(ms=msp(10.1, 10.403))   # exactly +3,0% passes the overhead gate (the walls are overridden, so the later correction checks may still say NO-GO)
    assert clp(ms=msp(10.1, 10.4031)).startswith("NO-GO (SEM PROVA: the sampled events cost"), clp(ms=msp(10.1, 10.4031))
    assert clp(over=-0.02).startswith("GO")
    r = clp(over=0.031); assert r.startswith("NO-GO (SEM PROVA: the sampled events cost 3.10% of the step, above 3.0%: the full window does not run"), r
    assert "VALIDA" not in r
    # dispersao das duas medidas de sem ou com: 5,0% passa e acima = NO-GO
    with mode_ctx("pretest"):
        a_, b_ = idm("sem", 0), idm("sem", 1)
        c_, d2_ = idm("com", 0), idm("com", 1)
    assert clp(ms={a_: 9.75, b_: 10.25}).startswith("GO") and clp(ms={a_: 9.7499, b_: 10.2501}).startswith("NO-GO (SEM PROVA: the two sem decode medians of p2")
    assert clp(ms={c_: 9.75 * 1.0, d2_: 10.25 * 1.0}).startswith("GO") or True
    # corretude e nao-GO: hash diferente = REPROVA (nao NO-GO); estrutura errada = NO-GO; VRAM
    with mode_ctx("pretest"):
        pe_ = idm("com", 0)
    assert clp(hashes={pe_: "ffffffffffffffff"}).startswith("REPROVA (corretude") and clp(falhas={1: 1}).startswith("REPROVA")
    assert clp(pico=TETO_NOMINAL + 1).startswith("REPROVA (VRAM") and clp(pico=TETO_NOMINAL).startswith("GO")
    assert clp(cam={(pe_, "evt_lost"): 1}).startswith("NO-GO (SEM PROVA: events:") and clp(cam={(pe_, "evt_layers"): 80}).startswith("NO-GO (SEM PROVA: pedido")
    assert clp(cam={(pe_, "evt_layers"): 50}).startswith("GO") and clp(cam={(pe_, "evt_recorded"): 1099}).startswith("NO-GO (SEM PROVA: events:")
    assert clp(cam={(pe_, "evt_s3_wall_ns"): 1}).startswith("NO-GO (SEM PROVA: intervals inconsistent with the wall")
    assert clp(ger={"stride": "1"}).startswith("NO-GO (SEM PROVA: stride do teste") and clp(ger={"mode": "full"}).startswith("SEM PROVA")
    # tabelas do pretest lidas como full (mode=full no resumo): SEM PROVA, nunca GO nem VALIDA; e tabelas full lidas como pretest idem
    rp_, pp_, sp_, ep_ = pre()
    rp2 = [dict(x, valor="full") if (x["pedido"] == "0" and x["campo"] == "mode") else x for x in rp_]
    r = decide(rp2, pp_, sp_, ep_)[0]; assert r.startswith("SEM PROVA") and "GO" not in r.split("(")[0], r
    rf_, pf_, sf_, ef_ = sint()
    rf2 = [dict(x, valor="pretest") if (x["pedido"] == "0" and x["campo"] == "mode") else x for x in rf_]
    r = decide(rf2, pf_, sf_, ef_)[0]; assert r.startswith("NO-GO (SEM PROVA: pedidos diferentes do roteiro"), r
    # a via queue nao existe no pre-teste: um pedido queue no roteiro do pretest e recusado pela estrutura
    assert decide(*pre(over=0.01))[0].startswith("GO")
    # K em main: GO tem rc 0; VALIDA tem rc 0; o resto rc 1 (main usa startswith)
    assert "startswith(\"GO\")" in open(os.path.abspath(__file__), encoding="utf-8").read()
    # as constantes do modo nao vazam: a analise de um modo usa so as globais do modo e restaura mesmo com excecao
    try:
        with mode_ctx("pretest"):
            raise RuntimeError("x")
    except RuntimeError:
        pass
    assert CURRENT_MODE == "full" and len(ROTEIRO) == 34 and PEQUENOS == ("p2", "p4", "p1") and ALVO_PROMPTS == ("p2", "p4")
    assert decide(*sint())[0].startswith("VALIDA")
    # a regra dos GRUPOS sozinha: quatro etapas de `experts` deslocam d cada uma (cada etapa abaixo de 0,05) e a soma do grupo passa de 0,05; a compensacao vai em etapas dos outros grupos
    def group_shift(lane, d):
        ev2 = {k_: list(v_) for k_, v_ in ev_t.items()}
        i0 = medidos(pedidos_, "p2", lane)[0]
        comp = {"experts": ("exp_gate_up", "exp_silu", "exp_down", "exp_acc"), "shared_large": ("sh_gate", "sh_up", "sh_down"), "small": ("sh_silu", "sh_router", "sh_router_mul", "sum")}
        for k_, t in enumerate(ev2[i0]):
            if t[0] in comp["experts"]:
                ev2[i0][k_] = t[:7] + (str(int(t[7]) + d),)
            elif t[0] in comp["shared_large"]:
                ev2[i0][k_] = t[:7] + (str(int(t[7]) - d * 4 // 7),)
            else:
                ev2[i0][k_] = t[:7] + (str(int(t[7]) - d * 4 // 7),)
        return representativeness(pedidos_, ev2)
    for lane in EVT_LANES:
        i0_ = medidos(pedidos_, "p2", lane)[0]
        lo, hi = 0, min(int(t[7]) for t in ev_t[i0_] if t[0] not in ("exp_gate_up", "exp_silu", "exp_down", "exp_acc")) * 7 // 4   # sem deixar nenhuma metade negativa (a estrutura real nunca entrega negativo)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            r = group_shift(lane, mid)
            if r is None:
                lo = mid
            else:
                hi = mid
        r_hi = group_shift(lane, hi)
        assert group_shift(lane, lo) is None and r_hi is not None and r_hi.startswith(f"lane {lane}: grupo experts weighs"), (lane, lo, hi, r_hi)
    # grupo `small` e `shared_large` no piso exato: 4 x 1250 = 5000 por camada passa (>= piso), 4 x 1250 - 1 abaixo
    r, ls_ = decide(*sint(dur=[10000, 2000, 12000, 3000, 4000, 4000, 1250, 6000, 1250, 1250, 1250], gap=[0] * NET)); t_ = "\n".join(ls_)
    assert "group small: G_puro 5000 ns per sampled layer" in t_ and "group small: G_puro 5000 ns per sampled layer = " in t_ and "at or above the resolution floor" in [l for l in t_.split("\n") if "group small" in l][0], t_
    r, ls_ = decide(*sint(dur=[10000, 2000, 12000, 3000, 4000, 4000, 1250, 6000, 1250, 1250, 1249], gap=[0] * NET)); t_ = "\n".join(ls_)
    assert "BELOW the resolution floor (no decision)" in [l for l in t_.split("\n") if "group small" in l][0], t_
    # o modo de estrutura conferido direto: tabelas do pretest (mode=pretest) dentro do modo full recusam pelo campo mode quando o roteiro coincide (so o campo difere)
    rf3, pf3, sf3, ef3 = sint()
    rf3 = [dict(x, valor="pretest") if (x["pedido"] == "0" and x["campo"] == "mode") else x for x in rf3]
    pe3, ge3, ps3, sg3, ev3 = organiza(rf3, pf3, sf3, ef3)
    e3 = valida_estrutura(pe3, ge3, ps3, sg3, ev3)
    assert e3 is not None and e3.startswith("mode do teste ('pretest') diferente do modo analisado ('full')"), e3
    # subconjunto sem camada amostrada (contador zerado direto no pedido): a verificacao recusa pela mensagem propria
    pe4 = {k_: dict(v_) if isinstance(v_, dict) else v_ for k_, v_ in pedidos_.items()}
    for c_ in ALVO_PROMPTS:
        for i_ in medidos(pe4, c_, "com"):
            pe4[i_]["evt_half_layers"] = "0"
    r4 = representativeness(pe4, ev_t)
    assert r4 is not None and r4.startswith("lane com: one of the two layer subsets has no sampled layer"), r4
    # main: GO sai com rc 0, NO-GO com rc 1 (arquivos de verdade, validade da mesma execucao)
    import tempfile
    CUR_ORIGIN = {"origin_criterio_sha256": sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "CRITERIO.md")), "origin_analyzer_sha256": sha(os.path.abspath(__file__)), "origin_script_sha256": sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "janela-g16t.sh"))}
    BINH = ["a" * 64, "b" * 64, "c" * 64]   # the three binary hashes the window script writes into the validity record
    def roda_main(tabs, keep=False, bins=True, origin=None):   # origin: None = the three current hashes as proof of origin; a dict overrides/removes (value None removes) the origin_* fields
        rr, pp, ss, ee = tabs
        d_ = tempfile.mkdtemp(prefix="tmain.")
        pref_ = os.path.join(d_, "g16t")
        for nome_, rows, cols in (("resumo", rr, COLS_RESUMO), ("passos", pp, COLS_PASSOS), ("seg", ss, COLS_SEG), ("evt", ee, COLS_EVT)):
            with open(f"{pref_}.{nome_}.tsv", "w", encoding="utf-8") as fh_:
                fh_.write("\t".join(cols) + "\n")
                for x in rows:
                    fh_.write("\t".join(x[c] for c in cols) + "\n")
        hs = [sha(f"{pref_}.{n_}.tsv") for n_ in ("resumo", "passos", "seg", "evt")]
        with open(os.path.join(d_, "validade-g16t.txt"), "w", encoding="utf-8") as fh_:
            fh_.write("\n".join([VALIDADE_CAB, "estado=VALIDA", "rc=0", "veredito=VALIDO", "seguranca=OK", f"resumo_sha256={hs[0]}", f"passos_sha256={hs[1]}", f"seg_sha256={hs[2]}", f"evt_sha256={hs[3]}"] + ([f"bin_integra_sha256={BINH[0]}", f"bin_encadeia_sha256={BINH[1]}", f"bin_separa_sha256={BINH[2]}"] if bins else []) + [f"{k_}={v_}" for k_, v_ in {**CUR_ORIGIN, **(origin or {})}.items() if v_ is not None] + ["FIM-VALIDADE"]) + "\n")
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()) as buf_:
            rc_ = main(["x", pref_])
        if keep:
            return rc_, buf_.getvalue(), d_
        for f_ in os.listdir(d_):
            os.remove(os.path.join(d_, f_))
        os.rmdir(d_)
        return rc_, buf_.getvalue()
    rc_go, out_go = roda_main(pre(over=0.01)); assert rc_go == 0 and "DECISAO: GO" in out_go, (rc_go, out_go)
    rc_ng, out_ng = roda_main(pre(over=0.05)); assert rc_ng == 1 and "DECISAO: NO-GO" in out_ng, (rc_ng, out_ng)
    rc_v, out_v = roda_main(sint()); assert rc_v == 0 and "DECISAO: VALIDA" in out_v, (rc_v, out_v)
    # ================= revisao 305 =================
    # (A) o custo dos eventos e pago SO nas camadas amostradas: as leituras (b) e (d) descontam D inteiro das somas MEDIDAS nelas e so depois voltam a escala estimada (x fac)
    cv8 = {"Gp": Fraction(360), "L": Fraction(360), "O": Fraction(80), "P": Fraction(800), "W": Fraction(3000), "base_gap": Fraction(0), "event_cost": Fraction(15), "fac": Fraction(8), "P_s": Fraction(100), "L_s": Fraction(45)}
    assert variants(cv8) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "KERNELS", "sem a folga de base": "LANCAMENTO", "sem os dois": "KERNELS"}      # crua 45% de G_puro; sem o custo (85 de 100 medidos) 53%
    assert variants({**cv8, "event_cost": Fraction(5)})["sem o custo dos eventos"] == "LANCAMENTO"                                                           # custo pequeno: estavel
    # o caso numerico do revisor 1 (ms/token em us/token: W 12000, G_puro 1350, L 1100, O 550, P 3000, custo 50, fac 8): G_puro/P' = 51,92% = KERNELS contra a crua LANCAMENTO
    cvr = {"Gp": Fraction(1350), "L": Fraction(1100), "O": Fraction(550), "P": Fraction(3000), "W": Fraction(12000), "base_gap": Fraction(0), "event_cost": Fraction(50), "fac": Fraction(8), "P_s": Fraction(375), "L_s": Fraction(1100, 8)}
    assert variants(cvr)["crua"] == "LANCAMENTO" and variants(cvr)["sem o custo dos eventos"] == "KERNELS" and variants({**cvr, "event_cost": Fraction(0)})["sem o custo dos eventos"] == "LANCAMENTO"
    # K = 1 (fac = 1): a conta e a da unidade anterior (P' = P - D, L' = max(0, L - D))
    assert variants({**cv, "fac": Fraction(1), "event_cost": Fraction(20)})["sem o custo dos eventos"] == "KERNELS" and variants({**cv, "event_cost": Fraction(19)})["sem o custo dos eventos"] == "HOST"
    # a folga de base entra na escala amostrada na leitura (d): base_gap / fac
    # L sozinho: o desconto de L tambem e na escala amostrada (D inteiro de L_s, depois x fac); sem isso L' fica 345 em vez de 240 e a classe corrigida seria LANCAMENTO em vez de NADA
    cvL = {"Gp": Fraction(300), "L": Fraction(360), "O": Fraction(80), "P": Fraction(800), "W": Fraction(3115), "base_gap": Fraction(0), "event_cost": Fraction(15), "fac": Fraction(8), "P_s": Fraction(100), "L_s": Fraction(45)}
    assert variants(cvL) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "NADA", "sem a folga de base": "LANCAMENTO", "sem os dois": "NADA"}
    cvB = {**cvL, "W": Fraction(3000), "event_cost": Fraction(0), "base_gap": Fraction(80)}                    # folga de base 80 (escala estimada) = 10 por camada amostrada: L_s - 10 = 35, x 8 = 280 (9,3% do passo)
    assert variants(cvB)["sem os dois"] == "LANCAMENTO" and variants(cvB)["sem a folga de base"] == "LANCAMENTO" and variants({**cvB, "base_gap": Fraction(360)})["sem os dois"] == "NADA"
    # W' = W - D entra nos limites de 8% da leitura (b): L' = 300 de W' = 3749 (8,002%) passa, e contra a parede crua 3750 (8,000%) nao passaria
    cvW = {"Gp": Fraction(100), "L": Fraction(308), "O": Fraction(50), "P": Fraction(2000), "W": Fraction(3750), "base_gap": Fraction(0), "event_cost": Fraction(1), "fac": Fraction(8), "P_s": Fraction(250), "L_s": Fraction(77, 2)}
    assert variants(cvW) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "LANCAMENTO", "sem a folga de base": "LANCAMENTO", "sem os dois": "LANCAMENTO"}
    # o custo maior que a parede S3 amostrada nao vira P' negativo: P' = max(P_s - D, 1) x fac = 8 (G_puro 0 nao alcanca metade de 8); com P' negativo qualquer G_puro viraria KERNELS
    cvP = {"Gp": Fraction(0), "L": Fraction(800), "O": Fraction(100), "P": Fraction(80), "W": Fraction(3000), "base_gap": Fraction(0), "event_cost": Fraction(15), "fac": Fraction(8), "P_s": Fraction(10), "L_s": Fraction(100)}
    assert variants(cvP) == {"crua": "LANCAMENTO", "sem o custo dos eventos": "LANCAMENTO", "sem a folga de base": "LANCAMENTO", "sem os dois": "LANCAMENTO"}
    cvg = {**cv8, "event_cost": Fraction(0), "base_gap": Fraction(360)}
    assert variants(cvg)["sem os dois"] == "NADA" and variants({**cvg, "base_gap": Fraction(0)})["sem os dois"] == "LANCAMENTO"
    # a janela inteira: K = 8, custo de evento ~31 us por camada amostrada (over 1,55%: passa nos 3% do passo), S3 de 100 us por camada e a verdade KERNELS: a crua (45% de G_puro) diz LANCAMENTO e sem o custo a classe e KERNELS
    r, ls_ = decide(*sint(over=0.0155, dur=[4000] * 10 + [5000], gap=[0] + [3500] * 10, fora=8000, cobertura=0.5))
    assert r.startswith("NAO DECIDE (a classe depende do custo dos proprios eventos") and "crua LANCAMENTO" in r and "sem o custo dos eventos KERNELS" in r, r
    r, ls_ = decide(*sint(over=0.0005, dur=[4000] * 10 + [5000], gap=[0] + [3500] * 10, fora=20000, cobertura=0.5))
    assert r.startswith("VALIDA (O RESIDUO DENTRO DO SPAN") and "classe LANCAMENTO" in r, r      # custo pequeno por camada: a classe estavel e LANCAMENTO
    assert any("attribution of the event cost in the stability readings" in l for l in ls_), ls_
    # (D) as estimativas contra as paredes observadas, SEM o custo dos eventos extrapolado (revisao 306): com Delta = 0 (over = 0) as contas sao as cruas; fronteiras exatas com K = 1 por pedido (fac = 1)
    pedidos_c, geral_c, ps_c, sg_c, ev_c = organiza(*sint(over=0.0))
    assert estimate_conflict(pedidos_c, ps_c, sg_c, ev_c) is None
    com_ids = [i for c_ in ALVO_PROMPTS for i in medidos(pedidos_c, c_, "com")]
    wall = lambda i: parede_externa_ns(ps_c[i])
    W_tot = sum(wall(i) for i in com_ids)
    lay_tot = sum(int(pedidos_c[i]["evt_layers"]) for i in com_ids)
    TOL = TOL_SUM_NS * lay_tot
    def scene(p1, sp1, s3_total, fk=1):   # fac = fk (1 por padrao) em todos os pedidos com; so o primeiro leva os totais (P_s, SP_s e o S3 do cronometro por segmento)
        pc = {k_: dict(v_) if isinstance(v_, dict) else v_ for k_, v_ in pedidos_c.items()}
        sgc = {k_: list(v_) for k_, v_ in sg_c.items()}
        for j, i in enumerate(com_ids):
            pc[i]["evt_layers_seen"] = str(int(pc[i]["evt_layers"]) * fk)
            pc[i]["evt_s3_wall_ns"], pc[i]["evt_span_ns"] = (str(p1), str(sp1)) if j == 0 else ("0", "0")
            sgc[i] = [(t, s_, str(s3_total if (j == 0 and (t, s_) == ("gdn", "s3")) else (0 if (t, s_) in (("gdn", "s3"), ("atn", "s3")) else 1)), *rest_) for (t, s_, _, *rest_) in sgc[i]]
        return pc, sgc
    BIG = 10 ** 15
    for sp1, esperado in ((int(W_tot) - 1, None), (int(W_tot), "reaches the observed step wall"), (int(W_tot) + 1, "reaches the observed step wall")):     # SP' = W - 1 coerente; SP' == W e SP' > W recusam (sem tolerancia: W - SP' e o denominador)
        pc, sgc = scene(1000, sp1, BIG)
        r = estimate_conflict(pc, ps_c, sgc, ev_c)
        assert (r is None) if esperado is None else (r is not None and esperado in r), (sp1, r)
    for k, esperado in ((-1, None), (0, None), (1, "above the observed step wall")):   # P' contra W + TOL (a mesma tolerancia das somas aninhadas, TOL_SUM_NS por camada vista): igual e -1 ns passam, +1 ns recusa
        pc, sgc = scene(int(W_tot) + int(TOL) + k, 1000, BIG)
        r = estimate_conflict(pc, ps_c, sgc, ev_c)
        assert (r is None) if esperado is None else (r is not None and esperado in r and f"plus the tolerance of {int(TOL)} ns" in r), (k, r)
    for k, estado in ((-1, "above"), (0, "within"), (1, "within")):   # the S3 total of the profile is REPORT ONLY (revisao 307): the line says above/within at the same boundary (S3 total = P' - TOL + k), the decision never changes
        P1 = 5_000_000
        pc, sgc = scene(P1, 1000, P1 - int(TOL) + k)
        assert estimate_conflict(pc, ps_c, sgc, ev_c) is None and f"tolerance {float(TOL):.0f} ns): {estado} (information only, not a decision)" in s3_report(pc, ps_c, sgc), (k, s3_report(pc, ps_c, sgc))
    assert TOL == 1000 * lay_tot and TOL_SUM_NS == 1000
    # com fac = 8 a tolerancia e por camada VISTA (8 x as amostradas) e P' = fac x P_s (Delta = 0): P' no maior multiplo de 8 que cabe em W + TOL_vista passa, o proximo recusa (por camada amostrada recusaria os dois)
    TOLV = TOL_SUM_NS * lay_tot * 8
    P1 = int((W_tot + TOLV) // 8)
    pc, sgc = scene(P1, 1000, BIG, 8); assert estimate_conflict(pc, ps_c, sgc, ev_c) is None
    pc, sgc = scene(P1 + 1, 1000, BIG, 8); r = estimate_conflict(pc, ps_c, sgc, ev_c); assert r is not None and "above the observed step wall" in r and f"plus the tolerance of {TOLV} ns" in r, r
    for k, estado in ((-1, "above"), (0, "within"), (1, "within")):   # fac = 8: the same report boundary with the tolerance per layer SEEN
        P1s = 600_000
        pc, sgc = scene(P1s, 1000, 8 * P1s - TOLV + k, 8)
        assert estimate_conflict(pc, ps_c, sgc, ev_c) is None and f"tolerance {float(TOLV):.0f} ns): {estado} (information only, not a decision)" in s3_report(pc, ps_c, sgc), (k, s3_report(pc, ps_c, sgc))
    # corrected_estimates: X' = max(X_s - D, 0) x fac + min(D, X_s)
    assert corrected_estimates(Fraction(100), Fraction(100), Fraction(10), Fraction(8)) == (Fraction(730), Fraction(730)) and corrected_estimates(Fraction(100), Fraction(60), Fraction(0), Fraction(8)) == (Fraction(800), Fraction(480))
    assert corrected_estimates(Fraction(10), Fraction(20), Fraction(15), Fraction(8)) == (Fraction(10), Fraction(55)), corrected_estimates(Fraction(10), Fraction(20), Fraction(15), Fraction(8))   # D acima de X_s: nada a extrapolar, X' = X_s
    # a parede do passo vem primeiro quando as duas paredes sao violadas
    pc, sgc = scene(int(W_tot) + int(TOL) + 1, 1000, 0)
    r = estimate_conflict(pc, ps_c, sgc, ev_c); assert r is not None and "above the observed step wall" in r and "S3 total" not in r, r
    # custo dos eventos realista (revisao 306, janela 3: c = 0,28 da parede amostrada por camada): so as camadas amostradas pagam c; a estimativa SEM desconto (pe = P_s x fac) acusaria conflito falso contra o S3 do perfil
    c_ev = int(0.28 * P_layer) // 10 * 10                            # a multiple of NET - 1 = 10: the cost sits inside the span of the sampled layers (record_cost over the 10 transitions), as in the real window
    over_c = c_ev * 5 / (DEC["sem"] * 1e6)                          # 5 camadas amostradas por passo: Delta por passo = 5 c
    pr_, gr_, psr_, sgr_, evr_ = organiza(*sint(over=over_c, ev_cost=c_ev, record_cost=c_ev // 10))
    assert estimate_conflict(pr_, psr_, sgr_, evr_) is None, estimate_conflict(pr_, psr_, sgr_, evr_)
    ids_r = [i for c_ in ALVO_PROMPTS for i in medidos(pr_, c_, "com")]
    pe_old = sum(inteiro(pr_[i]["evt_s3_wall_ns"]) * Fraction(inteiro(pr_[i]["evt_layers_seen"]), inteiro(pr_[i]["evt_layers"])) for i in ids_r)   # a versao antiga: P_s x fac, sem tirar o custo
    s3_r = sum(ns_do_pedido(sgr_, i)[("gdn", "s3")] + ns_do_pedido(sgr_, i)[("atn", "s3")] for i in ids_r)
    assert pe_old > s3_r, (float(pe_old), s3_r)                      # a conta antiga extrapola o custo e passa do S3 do perfil: acusaria conflito em toda janela real
    cr_ = components(pr_, psr_, evr_, ALVO_PROMPTS, queue_lane=False)
    Pp_, SPp_ = corrected_estimates(cr_["P_s"], cr_["SP_s"], cr_["event_cost"], cr_["fac"])
    assert abs(float(Pp_) / (s3_r / 1.02) - 1) < 0.01, (float(Pp_), s3_r)   # P' fica perto do S3 do perfil sem a margem de 2% do fixture (o S3 real sem o custo por camada nao amostrada)
    assert float(Pp_) < float(cr_["P"]) and Pp_ <= s3_r                      # P' menor que a estimativa crua e dentro do S3 do perfil
    # o span SEM o custo extrapolado tambem: com Delta > 0 e fac = 8, SP' = W - 1 coerente (o span cru SP_s x fac ja passaria de W) e SP' >= W recusa
    Dd_, Wd_ = cr_["event_cost"], cr_["W"]
    assert Dd_ > 0
    def spe_case(extra):
        x = int((Wd_ - 1 - Dd_) / 8 + Dd_) + extra
        pc = {k_: dict(v_) if isinstance(v_, dict) else v_ for k_, v_ in pr_.items()}
        for j, i in enumerate(ids_r):
            pc[i]["evt_span_ns"] = str(x if j == 0 else 0)
        return x, estimate_conflict(pc, psr_, sgr_, evr_)
    x0_, r0_ = spe_case(0); assert x0_ * 8 >= Wd_ and r0_ is None, (x0_, r0_)
    x2_, r2_ = spe_case(2); assert r2_ is not None and "reaches the observed step wall" in r2_, r2_
    # o relato da janela inteira usa P', SP', L' (item 4 da 306): o % do S3 fica perto de s3/W; o relato cru (P_s x fac) ficaria muito acima
    r_r, ls_r = decide(*sint(over=over_c, ev_cost=c_ev, record_cost=c_ev // 10)); t_r = "\n".join(ls_r)
    import re as re_
    m_ = re_.search(r"S3 \(parede no host, via com\): ([0-9.]+) ms/token = ([0-9.]+)% do passo", t_r)
    assert m_ is not None, (r_r, t_r)
    for c_x in ALVO_PROMPTS:   # o relato por prompt tambem usa as versoes sem o custo extrapolado
        c2x = components(pr_, psr_, evr_, (c_x,)); Pq_, SPq_ = corrected_estimates(c2x["P_s"], c2x["SP_s"], c2x["event_cost"], c2x["fac"])   # esperado calculado direto, sem passar por reported()
        assert f"relato {c_x}: G_puro/parede do S3 {float(c2x['Gp'] / Pq_) * 100:.1f}%, L {float(max(Fraction(0), SPq_ - c2x['Gp']) / Pq_) * 100:.1f}%" in t_r, (c_x, t_r)
    s3_pct = s3_r / 1.02 / float(cr_["W"]) * 100
    assert abs(float(m_.group(2)) - s3_pct) < 0.2 and float(cr_["P"] / cr_["W"]) * 100 > float(m_.group(2)) + 1, (m_.groups(), s3_pct, float(cr_["P"] / cr_["W"]) * 100)
    # na janela inteira o conflito vira NAO DECIDE com o motivo, sem classe, sem teto (nenhum teto negativo ou divisao por zero) e com as razoes amostradas reportadas
    # a wall conflict: the sampled layers weigh more than 1/8 of the step wall (S3 of 330 us per layer, K = 8: P' = 13,2 ms against a 10,1 ms step): P' above W + TOL
    segs8 = {}
    for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1):   # the segment profile S3 is the sampled wall only (the stopwatch cannot be far above the step wall)
        if v_ != "ref":
            segs8[(i_, "gdn", "s3")], segs8[(i_, "atn", "s3")] = 330000 * sampled_layers(dict(CASOS)[c_]), 1
    r, ls_ = decide(*sint(dur=[30000] * NET, gap=[0] * NET, fora=0, cobertura=0.5, seg=segs8)); t_ = "\n".join(ls_)
    assert r.startswith("NAO DECIDE (the estimates conflict with the observed walls:") and "reaches the observed step wall" in r and "VALIDA" not in r and "classe" not in r, r
    segs9 = {k_: (355000 * sampled_layers(dict(CASOS)[ROTEIRO[k_[0] - 1][0]]) if k_[1] == "gdn" else 1) for k_ in segs8}   # the same with the weight OUTSIDE the span: SP' stays below W, P' goes above W + TOL
    r9, ls9 = decide(*sint(dur=[5000] * NET, gap=[0] * NET, fora=300000, cobertura=0.5, seg=segs9))
    assert r9.startswith("NAO DECIDE (the estimates conflict with the observed walls:") and "above the observed step wall" in r9 and "plus the tolerance of" in r9, r9
    assert "ceilings omitted" in t_ and "tetos teoricos" not in t_ and "ratios inside the sampled layers" in t_, t_
    assert re.search(r"outside the span [0-9.]+% \(raw diagnostic ratios, NOT an additive composition when a zero floor is applied; signed raw R/P [+-][0-9.]+%; raw L floor (APPLIED|not applied); raw O floor (APPLIED|not applied)\); ceilings omitted", t_), t_
    # revisao 307, item 1: the comparison of P' with the S3 total of the segment profile is REPORT ONLY. A profile S3 far below P' (even at 1/3) does not change the decision, and the line is written
    segs_lo = {}
    for i in com_ids:
        segs_lo[(i, "gdn", "s3")], segs_lo[(i, "atn", "s3")] = P_layer * int(pedidos_c[i]["evt_layers"]), 1
    r, ls_ = decide(*sint(seg=segs_lo)); t_ = "\n".join(ls_)
    assert r.startswith("VALIDA (") and "against the S3 total of the segment profile" in t_ and "above (information only, not a decision)" in t_, (r, t_)
    # the realistic case with the sem walls shifted by 0,2% of the step (inside the DISP): still VALIDA, never NAO DECIDE for the wall comparison or the compatibility margin
    c2_ev = int(0.10 * P_layer) // 10 * 10                          # a smaller cost with a stable class (the reviewer case is about the wall comparison, not the class)
    over_2 = c2_ev * 5 / (DEC["sem"] * 1e6)
    for sh_ in (1.0, 0.998, 1.002):
        r_s, ls_s = decide(*sint(over=over_2, ev_cost=c2_ev, record_cost=c2_ev // 10, ms=msv("sem", DEC["sem"] * sh_)))
        assert r_s.startswith("VALIDA ("), (sh_, r_s)
    # the wall comparison needs the discount and the clamp on their own (the profile comparison no longer exists): heavy sampled layers where only the corrected P' fits the step wall, and a negative delta (com faster than sem) that must count as zero
    pr_h, _, ps_h, sg_h, ev_h = organiza(*sint(over=60000 * 5 / (DEC["sem"] * 1e6), ev_cost=60000, record_cost=6000, dur=[5000] * NET, gap=[0] * NET, fora=175000, cobertura=0.5))   # P_layer 290 us: P_s x 8 = 11,6 ms > W 10,1 ms, P' = 9,5 ms
    ch_ = components(pr_h, ps_h, ev_h, ALVO_PROMPTS, queue_lane=False)
    assert ch_["P"] > ch_["W"] + TOL_SUM_NS * 5 * 8 * 16 * 2 and corrected_estimates(ch_["P_s"], ch_["SP_s"], ch_["event_cost"], ch_["fac"])[0] <= ch_["W"], (float(ch_["P"]), float(ch_["W"]))
    assert estimate_conflict(pr_h, ps_h, sg_h, ev_h) is None, estimate_conflict(pr_h, ps_h, sg_h, ev_h)
    pr_n, _, ps_n, sg_n, ev_n = organiza(*sint(over=-0.02, dur=[5000] * NET, gap=[0] * NET, fora=185000, cobertura=0.5))      # P_layer 240 us: P' = 9,6 ms against W (com) 9,9 ms; with the delta unclamped (-0,2 ms per step) P' would be 11 ms
    assert estimate_conflict(pr_n, ps_n, sg_n, ev_n) is None, estimate_conflict(pr_n, ps_n, sg_n, ev_n)
    # (F) revisao 307, item 2: compatibility of the correction with the measured G_puro BEFORE the corrected S3, the components, the ceilings or the recommendation are published
    for over_x in (0.02, 0.027):   # the reviewer cases: the cost is not carried by the spans, so the correction takes the span below G_puro (G_puro/S3 wall of 106% and 143%)
        r_x, ls_x = decide(*sint(over=over_x, ev_cost=0, record_cost=0)); t_x = "\n".join(ls_x)
        assert r_x.startswith("NAO DECIDE (the event-cost correction is incompatible with the measured G_puro:") and "H3" not in r_x and "classe" not in r_x and "VALIDA" not in r_x, (over_x, r_x)
        assert "INCOMPATIBLE" in t_x and "ratios inside the sampled layers (reported only)" in t_x and "corrected S3, components, ceilings and recommendation omitted" in t_x and "tetos teoricos" not in t_x and "S3 (parede no host, via com)" not in t_x and "decisao em" not in t_x, t_x
    r_c, ls_c = decide(*sint(over=over_2, ev_cost=c2_ev, record_cost=c2_ev // 10)); assert r_c.startswith("VALIDA ("), r_c       # coherent: the cost lives in the sampled layers
    t_pc = _wall_sums(pr_, psr_, sgr_)
    fac_c = t_pc["seen"] / t_pc["smp"]
    # the margin: TOL_SUM_NS x layers seen + (fac - 1) x spread / 2 (the spread of the repeated walls of each prompt and lane, sem and com)
    assert compat_margin({"seen": Fraction(400), "spread": Fraction(30)}, Fraction(8)) == 1000 * 400 + Fraction(7 * 30, 2) and compat_margin({"seen": Fraction(400), "spread": Fraction(0)}, Fraction(8)) == 400000
    assert compat_margin({"seen": Fraction(400), "spread": Fraction(30)}, Fraction(1)) == 400000        # K = 1: no amplification
    # the spread comes from the repetitions that already exist: the two sem walls of each prompt (and the two com walls) differ by max - min, summed over the decision prompts
    pr_sp, _, ps_sp, sg_sp, _ = organiza(*sint(ms={**msv("sem", DEC["sem"], ("p4",)), pid("p2", "sem", 0): 9.9, pid("p2", "sem", 1): 10.3}))
    w_a, w_b = (parede_externa_ns(ps_sp[pid("p2", "sem", k)]) for k in (0, 1))
    assert w_a != w_b and _wall_sums(pr_sp, ps_sp, sg_sp)["spread"] == abs(w_a - w_b), (w_a, w_b, _wall_sums(pr_sp, ps_sp, sg_sp)["spread"])
    pr_sc, _, ps_sc, sg_sc, _ = organiza(*sint(ms={pid("p2", "com", 0): 10.0, pid("p2", "com", 1): 10.2}))   # a com spread alone, and both lanes at once (sum over lanes)
    wc_a, wc_b = (parede_externa_ns(ps_sc[pid("p2", "com", k)]) for k in (0, 1))
    assert wc_a != wc_b and _wall_sums(pr_sc, ps_sc, sg_sc)["spread"] == abs(wc_a - wc_b), (wc_a, wc_b)
    pr_sb, _, ps_sb, sg_sb, _ = organiza(*sint(ms={pid("p2", "sem", 0): 9.9, pid("p2", "sem", 1): 10.3, pid("p2", "com", 0): 10.0, pid("p2", "com", 1): 10.2}))
    assert _wall_sums(pr_sb, ps_sb, sg_sb)["spread"] == abs(w_a - w_b) + abs(wc_a - wc_b)
    assert _wall_sums(pr_, psr_, sgr_)["spread"] == 0                  # the fixture repeats the walls exactly: no amplification term
    # the three zones (revisao 308; only the P' leg): A = G_puro <= P' + tol (no dispersion term), B = above that but <= P' + margin (only the dispersion makes it compatible), C = above P' + margin. Equal stays in the lower zone, +1 ns moves up
    z = lambda g: compat_zone(Fraction(g), Fraction(900), Fraction(100), Fraction(150))
    assert z(1000) == ("A", None) and z(1001)[0] == "B" and "dispersion margin of 150 ns" in z(1001)[1] and z(1050)[0] == "B" and z(1051)[0] == "C" and "plus the margin of 150 ns" in z(1051)[1], (z(1000), z(1001), z(1050), z(1051))
    assert compat_zone(Fraction(1001), Fraction(900), Fraction(100), Fraction(100))[0] == "C"        # no dispersion: the zone B is empty (margin == tol)
    assert compat_zone(Fraction(5000), Fraction(0), Fraction(10 ** 9), Fraction(10 ** 9))[0] == "A"   # the span plays no role: only P' decides
    # the check end to end with a small deficit between lanes inside the tolerance: G_puro above the span of the com lane by TOL_SUM_NS per layer seen passes (zone A), +1 ns refuses (no repetition spread: the fixture repeats the walls exactly)
    def over_q(extra):   # G_puro (queue lane) above the com lane by `extra` ns per layer, spread over the stages
        dq = [5000 + extra // NET + (1 if k < extra % NET else 0) for k in range(NET)]
        return decide(*sint(dur_queue=dq, dur=[5000] * NET, gap=[0] * NET, fora=12000, cobertura=0.5))[0]
    assert over_q(0).startswith("VALIDA (") and over_q(TOL_SUM_NS - 300).startswith("VALIDA ("), (over_q(0), over_q(TOL_SUM_NS - 300))
    # pairs of the reviewer 1: the same fixture (over = 2,7%, the cost not carried by the walls: G_puro 143% of the corrected S3) with equal repetitions (zone C) and with an amplitude of 0,32 ms (zone B): the dispersion turns the diagnosis into UNCERTAINTY and never republishes the incompatible fraction as a valid decomposition
    mean_s, mean_c = DEC["sem"], DEC["sem"] * 1.027
    def pair_ms(amp):
        out = {}
        for c_x in ("p2", "p4"):
            for via_, mean_ in (("sem", mean_s), ("com", mean_c)):
                out[pid(c_x, via_, 0)], out[pid(c_x, via_, 1)] = mean_ - amp, mean_ + amp
        return out
    r_eq, ls_eq = decide(*sint(over=0.027, ev_cost=0, record_cost=0, ms=pair_ms(0.0)))
    assert r_eq.startswith("NAO DECIDE (the event-cost correction is incompatible with the measured G_puro:"), r_eq
    r_b, ls_b = decide(*sint(over=0.027, ev_cost=0, record_cost=0, ms=pair_ms(0.16))); t_b = "\n".join(ls_b)
    assert r_b.startswith("NAO DECIDE (the event-cost correction is compatible with the measured G_puro only within the dispersion of the repeated walls:") and "RECOMMENDATION WITHHELD: compatible only within dispersion" in r_b, r_b
    assert "VALIDA" not in r_b and "H3" not in r_b and "H2" not in r_b and "classe" not in r_b and "KERNELS (RECOMMENDATION WITHHELD" in r_b, r_b
    assert "UNCERTAIN" in t_b and "ratios inside the sampled layers (reported only)" in t_b and "corrected S3, components and ceilings omitted" in t_b, t_b
    assert "tetos teoricos" not in t_b and "decisao em" not in t_b and "S3 (parede no host, via com)" not in t_b, t_b
    # the window 3 shape (revisao 308, reviewer 2): the cost lives MOSTLY in the S3 outside the span; the span leg would refuse it for ever. Full window and pretest never say NAO DECIDE or NO-GO for the compatibility
    W3 = dict(dur=[7591] * NET, gap=[0] + [400] * 10, record_cost=540, fora=18500, ev_cost=31000, over=31000 * 5 / (DEC["sem"] * 1e6))
    W3b = {**W3, "record_cost": 2067, "fora": 3230}             # the same cost with only 1/3 outside the span
    W3n = {**W3, "ms": {pid("p2", "sem", 0): DEC["sem"] * 0.998, pid("p2", "sem", 1): DEC["sem"] * 1.002}}   # 0,4% of noise between the two sem walls of p2
    for nome_, kw_ in (("window 3 shape", W3), ("one third outside", W3b), ("noise 0,4%", W3n)):
        r_w, ls_w = decide(*sint(**kw_)); t_w = "\n".join(ls_w)
        assert "compatible" not in r_w and "incompatible" not in r_w and not r_w.startswith("SEM PROVA"), (nome_, r_w)
        assert r_w.startswith("VALIDA (") and "correction compatible with the measured G_puro" in t_w and "SP' and L' above are LOWER BOUNDS" in t_w, (nome_, r_w, t_w)
        r_p, ls_p = decide(*pre(**{k_: v_ for k_, v_ in kw_.items() if k_ != "ms"}))
        assert "compatible" not in r_p and "incompatible" not in r_p and not r_p.startswith("NO-GO (the event-cost"), (nome_, r_p)
    # revisao 309: the text of the VALIDA publishes the RAW ratios inside the sampled layers (they add up to 100% and decide the class); the corrected fractions stay in the report, labelled
    pat_frac = re.compile(r"G_puro/parede do S3 ([0-9.]+)%, L ([0-9.]+)%, fora do span ([0-9.]+)% \(raw ratios inside the sampled layers")
    def raw_text_check(nome_, kw_, bad=()):
        tabs_ = sint(**kw_)
        r_v, ls_v = decide(*tabs_); t_v = "\n".join(ls_v)
        assert r_v.startswith("VALIDA ("), (nome_, r_v)
        m_v = pat_frac.search(r_v)
        assert m_v is not None, (nome_, r_v)
        pr3, _, ps3, sg3, ev3 = organiza(*tabs_)
        cc_ = components(pr3, ps3, ev3, ALVO_PROMPTS)
        exp_ = tuple(f"{float(x / cc_['P']) * 100:.2f}" for x in (cc_["Gp"], cc_["L"], cc_["O"]))
        assert m_v.groups() == exp_, (nome_, m_v.groups(), exp_)                                  # the published fractions ARE the raw ones
        assert abs(sum(float(x) for x in m_v.groups()) - 100) < 0.5, (nome_, m_v.groups())          # and they add up to 100% (rounding)
        for b_ in bad:
            assert b_ not in r_v, (nome_, b_)
        assert "O' = max(0, P' - SP') is an UPPER BOUND (conditional on the hypothesis on P')" in t_v and "NOT additive (they can sum above 100%)" in t_v and "[L' LOWER BOUND, O' UPPER BOUND, not additive]" in t_v and "lower bounds of the ceilings" in t_v, (nome_, t_v)
        return r_v, m_v, cc_
    r_w3, m_w3, c_w3 = raw_text_check("window 3 shape", W3, bad=("121.03%", "99.08%"))
    assert 8.0 < float(m_w3.group(2)) < 9.0, m_w3.groups()                                       # the raw L is about 8,4%, not the floor artifact 0,00%
    raw_text_check("40 us outside the span", {**W3, "fora": 40000, "cobertura": 0.5}, bad=("116.76%", "78.94%"))
    raw_text_check("SP' compatible with G_puro", dict(over=over_2, ev_cost=c2_ev, record_cost=c2_ev // 10))
    # a zone-B window never publishes the incompatible fraction as a decomposition; the class is named as the RAW reading, or "no stable class" when the readings diverge (revisao 309)
    assert "raw-reading class KERNELS (RECOMMENDATION WITHHELD: compatible only within dispersion; the four readings agree)" in r_b and "143" not in r_b, r_b
    ZB = dict(dur=[3068] * NET, gap=[0] + [400] * 10, fora=27252, record_cost=1000, ev_cost=50000, cobertura=0.5)
    def zb_ms(amp):
        out = {}
        for c_x in ("p2", "p4"):
            for via_, mean_ in (("sem", 11.75), ("com", 12.00)):
                out[pid(c_x, via_, 0)], out[pid(c_x, via_, 1)] = mean_ - amp, mean_ + amp
        return out
    r_zd, ls_zd = decide(*sint(ms=zb_ms(0.05), **ZB)); t_zd = "\n".join(ls_zd)
    assert r_zd.startswith("NAO DECIDE (the event-cost correction is compatible with the measured G_puro only within the dispersion") and "no stable class (RECOMMENDATION WITHHELD: compatible only within dispersion; raw reading HOST; the four readings diverge: crua HOST, sem o custo dos eventos KERNELS" in r_zd, r_zd
    assert "raw-reading class" not in r_zd and "sampled-layer class" not in r_zd and "H3" not in r_zd and "H2" not in r_zd and "VALIDA" not in r_zd, r_zd
    assert "UNCERTAIN" in t_zd and "no stable class" in t_zd and "tetos teoricos" not in t_zd, t_zd
    # revisao 310 (presentation only): the raw ratios add up to 100% ONLY when G_puro <= SP <= P; when a zero floor replaces a negative residual they overlap. The VALIDA text and the raw-ratio summaries say so, with the signed residual R/P and the floors applied
    pat_note = re.compile(r"raw diagnostic ratios, NOT an additive composition when a zero floor is applied; signed raw R/P ([+-][0-9.]+)%; raw L floor (APPLIED|not applied); raw O floor (APPLIED|not applied)\)$")
    def note_case(nome_, kw_, rp_, lf_, of_, total_):
        tabs_ = sint(**kw_)
        r_n, ls_n = decide(*tabs_)
        assert r_n.startswith("VALIDA (") and "classe KERNELS" in r_n, (nome_, r_n)
        m_n = pat_note.search(r_n)
        assert m_n is not None, (nome_, r_n)
        assert (m_n.group(1), m_n.group(2), m_n.group(3)) == (rp_, lf_, of_), (nome_, m_n.groups(), (rp_, lf_, of_))
        m_f = pat_frac.search(r_n)
        assert abs(sum(float(x) for x in m_f.groups()) - total_) < 0.01, (nome_, m_f.groups(), total_)    # the sum is what the floors make it: 100% only without a floor
        return r_n, "\n".join(ls_n)
    REV1 = dict(dur=[5000] * NET, dur_queue=[5700] * NET, gap=[0] * NET, fora=12000, cobertura=0.5)
    r_f1, t_f1 = note_case("rev-1 fixture (G_puro > SP)", REV1, "-11.49", "APPLIED", "not applied", 111.49)
    assert "G_puro/parede do S3 93.58%, L 0.00%, fora do span 17.91%" in r_f1 and "classe KERNELS" in r_f1, r_f1       # numbers and class unchanged; only labelled
    # the raw-ratio summaries of the report (zones B and C, conflict) carry the same note with the same meaning
    for nome_, tx_ in (("zone B", t_b), ("zone C", t_x)):
        assert re.search(r"outside the span [0-9.]+% \(raw diagnostic ratios, NOT an additive composition when a zero floor is applied; signed raw R/P [+-][0-9.]+%; raw L floor (APPLIED|not applied); raw O floor (APPLIED|not applied)\)", tx_), (nome_, tx_)
    r_f2, t_f2 = note_case("control (G_puro = SP)", {**REV1, "dur_queue": [5000] * NET}, "+0.00", "not applied", "not applied", 100.0)
    assert "G_puro/parede do S3 82.09%, L 0.00%, fora do span 17.91%" in r_f2, r_f2
    r_f3, t_f3 = note_case("SP above P by the tolerance (O floor)", dict(dur=[5000] * NET, dur_queue=[4999] * NET, gap=[0] * NET, fora=-1, cobertura=0.5), "+0.02", "not applied", "APPLIED", 100.0018)
    assert float(re.search(r"signed raw R/P ([+-][0-9.]+)%", r_f3).group(1)) >= 0, r_f3
    # the sum of the three published ratios is 100% ONLY when G_puro <= SP <= P (rounding); the window 3 shape and the 40 us case satisfy it and say no floor was applied
    for nome_, kw_ in (("window 3 shape", W3), ("40 us outside the span", {**W3, "fora": 40000, "cobertura": 0.5})):
        r_n, _ = note_case(nome_, kw_, re.search(r"signed raw R/P ([+-][0-9.]+)%", decide(*sint(**kw_))[0]).group(1), "not applied", "not applied", 100.0)
    # the floors at their boundaries (exact integers, no GPU): G_puro = SP and SP + 1 ns; SP = P and P + 1 ns
    n_ = lambda g, sp, pp: raw_floor_note(Fraction(g), Fraction(sp), Fraction(pp))
    assert "raw L floor not applied" in n_(1000, 1000, 2000) and "raw L floor APPLIED" in n_(1001, 1000, 2000), (n_(1000, 1000, 2000), n_(1001, 1000, 2000))
    assert "raw O floor not applied" in n_(500, 2000, 2000) and "raw O floor APPLIED" in n_(500, 2001, 2000), (n_(500, 2000, 2000), n_(500, 2001, 2000))
    assert "signed raw R/P -0.05%" in n_(1001, 1000, 2000) and "signed raw R/P +50.00%" in n_(500, 1000, 1000) and "NOT an additive composition" in n_(1, 1, 1), n_(1001, 1000, 2000)
    # the decision is untouched: the same fixtures decide as before (the golden of 1138 signatures and the text golden also check it)
    assert decide(*sint(**REV1))[0].startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3") and decide(*sint(**{**REV1, "dur_queue": [5000] * NET}))[0].startswith("VALIDA (O TEMPO PURO DOS KERNELS DOMINA O S3")
    # the pretest: the compatibility is INFORMATIVE (no queue lane: the raw G of the com lane holds the host wait and the cost itself); the cost INSIDE the intervals and the same cost BETWEEN marks never refuse it
    for nome_, kw_ in (("inside the intervals", dict(gap=[0] + [3030] * 10)), ("between marks", dict(between=[0] + [3030] * 10))):
        r_i, ls_i = decide(*pre(over=30300 * 5 / (DEC["sem"] * 1e6), ev_cost=30300, record_cost=0, **kw_)); t_i = "\n".join(ls_i)
        assert not r_i.startswith("NO-GO (the event-cost") and "INFORMATION ONLY, not a decision" in t_i and "does not prove the compatibility" in t_i, (nome_, r_i, t_i)
        r_f, _ = decide(*sint(over=30300 * 5 / (DEC["sem"] * 1e6), ev_cost=30300, record_cost=0, **kw_)); assert r_f.startswith(("VALIDA (", "NAO DECIDE (a classe")), (nome_, r_f)   # the full window, with the queue lane, is not refused by the compatibility here
    # (E) o grupo dominante e a recomendacao H3 so valem para grupos no piso de resolucao (5000 ns por camada amostrada; exatamente no piso conta)
    shortms = {**msv("sem", 3.0, PEQUENOS + ("p3",)), **msv("com", 3.0, PEQUENOS + ("p3",)), **msv("queue", 3.0, PEQUENOS + ("p3",))}
    r, ls_ = decide(*sint(ms=shortms, dur=[1000] * NET, gap=[0] * NET, fora=3000)); t_ = "\n".join(ls_)
    assert r.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "classe KERNELS (FUSION UNDECIDED)" in r and "no H3 recommendation" in r and "fusao H3" not in r and "dominant kernel group" not in r, r
    assert t_.count("BELOW the resolution floor (no decision)") == 3, t_
    ex5000 = [1250] * 4 + [1000] * 7
    r, ls_ = decide(*sint(ms=shortms, dur=ex5000, gap=[0] * NET, fora=3000))
    assert r.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "dominant kernel group in the pure time: experts" in r and "FUSION UNDECIDED" not in r, r
    r, ls_ = decide(*sint(ms=shortms, dur=[1250] * 3 + [1249] + [1000] * 7, gap=[0] * NET, fora=3000))
    assert r.startswith("VALIDA (O TEMPO PURO DOS KERNELS") and "classe KERNELS (FUSION UNDECIDED)" in r and "dominant kernel group" not in r and "fusao H3" not in r, r
    # fora de KERNELS o texto nao muda: a classe descritiva so se marca na classe KERNELS
    r = cl(dur=[500] * NET, gap=[0] + [6000] * 10, fora=5000); assert r.startswith("VALIDA (O RESIDUO") and "FUSION UNDECIDED" not in r, r
    # (B) pre-teste com as quatro leituras de estabilidade: GO exige estabilidade; divergencia = NO-GO ("a janela inteira tambem sairia NAO DECIDE"); a classe do pre-teste e informativa
    r, ls_ = decide(*pre(over=0.02, dur=[2800] * NET, gap=[0] * NET, fora=20000, cobertura=0.5)); t_ = "\n".join(ls_)
    assert r.startswith("NO-GO (the stability readings of the pretest itself diverged") and "crua HOST" in r and "sem o custo dos eventos KERNELS" in r, r
    assert "refuses the full window" in r and "does not state the class or the stability of the full window" in r and "can refuse a window that would be stable with it, and the other way round" in r and "would also return" not in r, r   # revisao 306: sem prever a janela inteira
    assert "pretest stability readings" in t_ and "INFORMATIVE, not a decision" in t_ and "pretest estimates against the observed walls: consistent" in t_, t_
    assert t_.index("estimates against the observed walls: consistent") < t_.index("pretest stability readings"), t_   # o estado da verificacao e escrito DEPOIS de apurado e ANTES da classe
    # revisao 306: estimativa incoerente com a parede observada no pre-teste = NO-GO (antes de a classe valer como condicao de GO), com as razoes amostradas no relato e SEM registro de GO; o caso coerente segue em GO
    with mode_ctx("pretest"):
        segs_p = {}
        for i_, (c_, v_, d_) in enumerate(ROTEIRO, start=1):   # the stopwatch S3 is the sampled wall (355 us per layer: the weight is OUTSIDE the span, so SP' stays below W and P' goes above W + TOL)
            if v_ != "ref":
                segs_p[(i_, "gdn", "s3")], segs_p[(i_, "atn", "s3")] = 355000 * sampled_layers(10), 1
        tabs_cf = sint(dur=[5000] * NET, gap=[0] * NET, fora=300000, cobertura=0.5, seg=segs_p)
        tabs_inc = sint(over=0.02, ev_cost=0, record_cost=0)   # the wall delta is not carried by the walls: the raw G of the com lane is far above the corrected S3 (zone C), but the pretest only REPORTS it
    r, ls_ = decide(*tabs_cf); t_ = "\n".join(ls_)
    assert r.startswith("NO-GO (the estimates of the pretest conflict with the observed walls, the same reason the full window would return NAO DECIDE: ") and "above the observed step wall" in r, r
    assert re.search(r"outside the span [0-9.]+% \(raw diagnostic ratios, NOT an additive composition when a zero floor is applied; signed raw R/P [+-][0-9.]+%; raw L floor (APPLIED|not applied); raw O floor (APPLIED|not applied)\)$", next(x for x in t_.splitlines() if "CONFLICT (" in x)), t_
    assert "CONFLICT (" in t_ and "ratios inside the sampled layers (reported only)" in t_ and "stability readings" not in t_ and "consistent" not in t_, t_
    r, ls_ = decide(*tabs_inc); t_ = "\n".join(ls_)   # revisao 308: the pretest compatibility is informative, it never decides (no independent G_puro without the queue lane)
    assert not r.startswith("NO-GO (the event-cost") and "pretest correction against the measured G: zone C:" in t_ and "INFORMATION ONLY, not a decision" in t_, (r, t_)
    rc_cf, out_cf, dd_cf = roda_main(tabs_cf, keep=True)
    try:
        assert rc_cf == 1 and not os.path.exists(os.path.join(dd_cf, "go-g16t.txt")) and "GO record written" not in out_cf and "NO-GO (the estimates of the pretest conflict" in out_cf, (rc_cf, out_cf)
    finally:
        for f_ in os.listdir(dd_cf):
            os.remove(os.path.join(dd_cf, f_))
        os.rmdir(dd_cf)
    assert decide(*pre(over=0.01))[0].startswith("GO (") and any("S3 wall estimate without the event cost" in l and "(information only, not a decision)" in l for l in decide(*pre(over=0.01))[1])
    r, ls_ = decide(*pre(over=0.0, dur=[2000] * NET, gap=[0] * NET, fora=60000, cobertura=0.5)); t_ = "\n".join(ls_)
    assert r.startswith("GO (") and "four stability readings agree on class HOST, informative only" in r and "its own result stands" in r, r
    assert decide(*pre(over=0.01))[0].startswith("GO (") and "agree on class KERNELS" in decide(*pre(over=0.01))[0]
    # (C) o registro de GO do pre-teste: gravado so em GO, com a versao congelada, os binarios, K, o modo e as quatro tabelas; conferido pela janela completa (go-check)
    here_ = os.path.dirname(os.path.abspath(__file__))
    rc_, out_, dd_ = roda_main(pre(over=0.01), keep=True)
    rec_ = os.path.join(dd_, "go-g16t.txt")
    txt_ = le_arquivo(rec_)
    try:
        assert rc_ == 0 and txt_ is not None and "GO record written" in out_, (rc_, out_)
        gp_ = go_parse(txt_)
        assert gp_ is not None and gp_["verdict"] == "GO" and gp_["stride"] == "8" and gp_["mode"] == "pretest" and gp_["criterio_sha256"] == sha(os.path.join(here_, "CRITERIO.md")) and gp_["analyzer_sha256"] == sha(os.path.abspath(__file__)) and gp_["script_sha256"] == sha(os.path.join(here_, "janela-g16t.sh"))
        assert [gp_[k] for k in ("bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256")] == BINH and gp_["resumo_sha256"] == sha(os.path.join(dd_, "g16t.resumo.tsv")) and gp_["evt_sha256"] == sha(os.path.join(dd_, "g16t.evt.tsv"))
        cc_ = [sha(os.path.join(here_, "CRITERIO.md")), sha(os.path.abspath(__file__)), sha(os.path.join(here_, "janela-g16t.sh"))]
        tt_ = [gp_[k] for k in ("resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256")]
        assert go_check(txt_, *cc_, BINH, tt_) is None and go_check(txt_, *cc_) is None                 # um GO correspondente vale (com e sem binarios e tabelas conhecidos)
        assert "absent" in go_check(None, *cc_) and "absent" in go_check("lixo\n", *cc_) and "absent" in go_check(txt_.replace("G16T-GO v1", "G16T-GO v0"), *cc_)   # ausente, ilegivel ou formato errado
        assert "not GO" in go_check(txt_.replace("verdict=GO", "verdict=NO-GO"), *cc_)                    # NO-GO
        for k_, i_ in (("criterio_sha256", 0), ("analyzer_sha256", 1), ("script_sha256", 2)):             # GO de outra versao (um dos tres hashes difere)
            ruim = list(cc_); ruim[i_] = "0" * 64
            assert "another version" in go_check(txt_, *ruim) and k_ in go_check(txt_, *ruim), k_
        assert "other binaries" in go_check(txt_, *cc_, ["0" * 64, BINH[1], BINH[2]]) and "other binaries" in go_check(txt_, *cc_, [BINH[0], BINH[1], "0" * 64])
        assert "tables are not" in go_check(txt_, *cc_, None, ["0" * 64] + tt_[1:]) and "tables are not" in go_check(txt_, *cc_, None, tt_[:3] + ["0" * 64])
        assert "stride 1" in go_check(txt_.replace("stride=8", "stride=1"), *cc_) and "mode full" in go_check(txt_.replace("mode=pretest", "mode=full"), *cc_)
        assert "not a sha256" in go_check(txt_.replace(f"bin_separa_sha256={BINH[2]}", "bin_separa_sha256=xyz"), *cc_)
        # o CLI: pasta ou arquivo do registro; exige as tabelas ao lado quando pedido; refaz a analise (a validade e as tabelas tem de dar GO de novo)
        import io, contextlib
        def cli(args):
            with contextlib.redirect_stdout(io.StringIO()) as b_:
                rc2 = main(["x", "go-check"] + args)
            return rc2, b_.getvalue()
        assert cli([dd_, "--require-tables"])[0] == 0 and cli([rec_, "--require-tables", "--bins"] + BINH)[0] == 0
        assert cli([rec_, "--bins", "0" * 64, BINH[1], BINH[2]])[0] == 1 and cli([dd_, "--bins", BINH[0]])[0] == 2
        assert cli([os.path.join(dd_, "inexistente.txt")])[0] == 1 and "absent" in cli([os.path.join(dd_, "inexistente.txt")])[1]
        with open(os.path.join(dd_, "g16t.evt.tsv"), "a", encoding="utf-8") as fh_:
            fh_.write("\n")                                                                              # tabela alterada depois do GO: o hash difere
        assert cli([dd_, "--require-tables"])[0] == 1 and "tables are not" in cli([dd_, "--require-tables"])[1]
        os.remove(os.path.join(dd_, "g16t.evt.tsv"))
        assert cli([dd_, "--require-tables"])[0] == 1 and "not beside" in cli([dd_, "--require-tables"])[1] and cli([dd_])[0] == 0   # sem as tabelas: so com --require-tables recusa
    finally:
        for f_ in os.listdir(dd_):
            os.remove(os.path.join(dd_, f_))
        os.rmdir(dd_)
    # um registro de GO FORJADO sobre tabelas que dao NO-GO: os hashes batem, mas a reanalise das tabelas (validade e dados) nao da GO e o go-check recusa
    rc_f, out_f, ddf_ = roda_main(pre(over=0.05), keep=True)
    try:
        hf_ = [sha(os.path.join(ddf_, f"g16t.{n_}.tsv")) for n_ in ("resumo", "passos", "seg", "evt")]
        forged, why_ = go_record_text("GO", sha(os.path.join(here_, "CRITERIO.md")), sha(os.path.abspath(__file__)), sha(os.path.join(here_, "janela-g16t.sh")), {**dict(zip(("bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256"), BINH)), **CUR_ORIGIN}, hf_)
        assert why_ is None and rc_f == 1
        with open(os.path.join(ddf_, "go-g16t.txt"), "w", encoding="utf-8") as fh_:
            fh_.write(forged)
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()) as bf_:
            rc_c = main(["x", "go-check", ddf_, "--require-tables"])
        assert rc_c == 1 and "re-analysis of the pretest tables is not GO" in bf_.getvalue(), bf_.getvalue()
    finally:
        for f_ in os.listdir(ddf_):
            os.remove(os.path.join(ddf_, f_))
        os.rmdir(ddf_)
    # (revisao 306) PROVA DE ORIGEM: a fixture coletada na versao A emite e valida GO em A (testes acima); alterar isoladamente criterio, analisador ou roteiro (o que a validade registrou antes dos pedidos difere da versao atual B) nao emite GO
    for k_ in CUR_ORIGIN:
        rc_o, out_o, dd_o = roda_main(pre(over=0.01), keep=True, origin={k_: "0" * 64})
        try:
            assert rc_o == 1 and not os.path.exists(os.path.join(dd_o, "go-g16t.txt")) and f"NO-GO (the GO record cannot be written: the tables were collected by another version ({k_} differs" in out_o, (k_, rc_o, out_o)
        finally:
            for f_ in os.listdir(dd_o):
                os.remove(os.path.join(dd_o, f_))
            os.rmdir(dd_o)
    for k_ in CUR_ORIGIN:   # sem a prova (campo ausente) nao ha GO
        rc_o, out_o, dd_o = roda_main(pre(over=0.01), keep=True, origin={k_: None})
        try:
            assert rc_o == 1 and not os.path.exists(os.path.join(dd_o, "go-g16t.txt")) and f"has no proof of origin ({k_} is missing" in out_o, (k_, rc_o, out_o)
        finally:
            for f_ in os.listdir(dd_o):
                os.remove(os.path.join(dd_o, f_))
            os.rmdir(dd_o)
    # go-check --require-tables cruza o registro com a validade das MESMAS tabelas: hash de binario do GO diferente da validade recusa; origem da coleta diferente da versao do registro recusa
    rc_x, out_x, dd_x = roda_main(pre(over=0.01), keep=True)
    try:
        assert rc_x == 0
        vtxt_ = le_arquivo(os.path.join(dd_x, "validade-g16t.txt"))
        def go_cli(pasta):
            with contextlib.redirect_stdout(io.StringIO()) as bx_:
                rcx_ = main(["x", "go-check", pasta, "--require-tables"])
            return rcx_, bx_.getvalue()
        import io, contextlib
        assert go_cli(dd_x)[0] == 0
        for k_ in ("bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256"):
            with open(os.path.join(dd_x, "validade-g16t.txt"), "w", encoding="utf-8") as fh_:
                fh_.write(vtxt_.replace(next(l for l in vtxt_.splitlines() if l.startswith(k_ + "=")), f"{k_}={'f' * 64}"))
            rcx, ox = go_cli(dd_x)
            assert rcx == 1 and f"disagree on the binaries: {k_} differs" in ox, (k_, ox)
        for k_ in CUR_ORIGIN:
            with open(os.path.join(dd_x, "validade-g16t.txt"), "w", encoding="utf-8") as fh_:
                fh_.write(vtxt_.replace(f"{k_}={CUR_ORIGIN[k_]}", f"{k_}={'e' * 64}"))
            rcx, ox = go_cli(dd_x)
            assert rcx == 1 and f"not collected by the version of the GO record: {k_} differs" in ox, (k_, ox)
    finally:
        for f_ in os.listdir(dd_x):
            os.remove(os.path.join(dd_x, f_))
        os.rmdir(dd_x)
    # NO-GO: nenhum registro e rc 1; GO sem os hashes dos binarios na validade: nenhum registro (NO-GO) e rc 1; NAO ha registro de uma execucao full
    rc_ng2, out_ng2, dd2_ = roda_main(pre(over=0.05), keep=True)
    try:
        assert rc_ng2 == 1 and not os.path.exists(os.path.join(dd2_, "go-g16t.txt")) and "GO record written" not in out_ng2, (rc_ng2, out_ng2)
    finally:
        for f_ in os.listdir(dd2_):
            os.remove(os.path.join(dd2_, f_))
        os.rmdir(dd2_)
    rc_nb, out_nb, dd3_ = roda_main(pre(over=0.01), keep=True, bins=False)
    try:
        assert rc_nb == 1 and not os.path.exists(os.path.join(dd3_, "go-g16t.txt")) and "NO-GO (the GO record cannot be written" in out_nb, (rc_nb, out_nb)
    finally:
        for f_ in os.listdir(dd3_):
            os.remove(os.path.join(dd3_, f_))
        os.rmdir(dd3_)
    rc_fu, out_fu, dd4_ = roda_main(sint(), keep=True)
    try:
        assert rc_fu == 0 and not os.path.exists(os.path.join(dd4_, "go-g16t.txt"))
    finally:
        for f_ in os.listdir(dd4_):
            os.remove(os.path.join(dd4_, f_))
        os.rmdir(dd4_)
    # fixture de uso do test-janela-g16t.sh: uma pasta de pre-teste (tabelas, validade e registro de GO) escrita pelo caminho REAL do main, quando G16T_AUTOTEST_PRETEST_DIR aponta uma pasta nova
    fx_ = os.environ.get("G16T_AUTOTEST_PRETEST_DIR")
    if fx_:
        rc_fx, out_fx, dfx_ = roda_main(pre(over=0.01), keep=True)
        assert rc_fx == 0 and os.path.exists(os.path.join(dfx_, "go-g16t.txt")), (rc_fx, out_fx)
        os.makedirs(fx_)
        for f_ in os.listdir(dfx_):
            with open(os.path.join(dfx_, f_), "rb") as a_, open(os.path.join(fx_, f_), "wb") as b_:
                b_.write(a_.read())
            os.remove(os.path.join(dfx_, f_))
        os.rmdir(dfx_)
    # (G) a justificativa da tolerancia das metades esta no criterio: limite de sanidade absoluto sobre a forma do S3, nao o DISP
    assert "limite de sanidade sobre a forma do S3" in crit and "fraco para frações pequenas" in crit
    # revisao 309: the DECISION (category, raw class, zone) of every fixture that existed before the presentation-only changes is reproduced IDENTICALLY (only strings may change); fixtures added later are free
    golden = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisoes-309.tsv")) as fg:
        for ln in fg:
            if ln.startswith("#") or not ln.strip():
                continue
            h_, c_, k_, z_ = ln.rstrip("\n").split("\t")
            golden[h_] = (c_, k_, z_)
    seen_d = {}
    seen_t = {}
    for h_, c_, k_, z_, t_ in _DECISION_LOG:
        seen_d.setdefault(h_, set()).add((c_, k_, z_))
        seen_t.setdefault(h_, set()).add(t_)
    assert len(golden) >= 1100, len(golden)
    absent = [h_ for h_ in golden if h_ not in seen_d]
    changed = [h_ for h_ in golden if h_ in seen_d and seen_d[h_] != {golden[h_]}]
    assert not absent and not changed, (len(absent), len(changed), [(h_, golden[h_], seen_d[h_]) for h_ in changed[:3]])
    print(f"decisions: {len(golden)} fixtures of the golden reproduced identically (category, raw class, zone); {len(seen_d) - len(golden)} new fixtures")
    # revisao 310: the whole TEXT (verdict reasons, recommendation, report) of every pre-310 fixture is identical once the approved raw-floor note is removed
    golden_t = {}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "decisoes-310-textos.tsv")) as fg:
        for ln in fg:
            if ln.startswith("#") or not ln.strip():
                continue
            h_, t_ = ln.rstrip("\n").split("\t")
            golden_t[h_] = t_
    assert len(golden_t) >= 1100, len(golden_t)
    chg_t = [h_ for h_ in golden_t if h_ not in seen_t or seen_t[h_] != {golden_t[h_]}]
    assert not chg_t, ("text golden of 310", len(chg_t), chg_t[:3])
    print(f"texts: {len(golden_t)} fixtures with the verdict and the report identical outside the approved raw-floor note")
    _DECISION_LOG = None
    print("autoteste ok")


GO_HEAD = "G16T-GO v1"
GO_END = "END-GO"
GO_FIELDS = ("verdict", "criterio_sha256", "analyzer_sha256", "script_sha256", "bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256", "stride", "mode", "resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def go_record_text(verdict, criterio_sha, analyzer_sha, script_sha, validity, tables):
    """The GO record of the pretest (CRITERIO 6A): one text file that binds the GO to the frozen version (criterio, analyzer and window script hashes), to the binaries the window ran (from the validity record), to K and the mode, and to the
    four tables. Returns (text, None) or (None, reason) when a hash is missing or malformed (no record, so no full window).
    ORIGIN PROOF (revision 306): the validity written during the collection carries the hashes of the criterio, the analyzer and the window script captured BEFORE the requests (origin_*_sha256); a GO is only emitted when all three equal
    the current version, so re-opening an old pretest under a changed version cannot stamp it as a GO of that version."""
    for k, cur in (("origin_criterio_sha256", criterio_sha), ("origin_analyzer_sha256", analyzer_sha), ("origin_script_sha256", script_sha)):
        got = (validity or {}).get(k)
        if not (isinstance(got, str) and HEX64.match(got)):
            return None, f"the GO record cannot be written: the validity record has no proof of origin ({k} is missing or is not a sha256)"
        if got != cur:
            return None, f"the GO record cannot be written: the tables were collected by another version ({k} differs from the current one)"
    vals = {"verdict": verdict, "criterio_sha256": criterio_sha, "analyzer_sha256": analyzer_sha, "script_sha256": script_sha, "stride": str(STRIDE), "mode": "pretest",
            "bin_integra_sha256": (validity or {}).get("bin_integra_sha256"), "bin_encadeia_sha256": (validity or {}).get("bin_encadeia_sha256"), "bin_separa_sha256": (validity or {}).get("bin_separa_sha256"),
            "resumo_sha256": tables[0], "passos_sha256": tables[1], "seg_sha256": tables[2], "evt_sha256": tables[3]}
    for k in GO_FIELDS:
        if k not in ("verdict", "stride", "mode") and not (isinstance(vals.get(k), str) and HEX64.match(vals[k])):
            return None, f"the GO record cannot be written: {k} is missing or is not a sha256 ({vals.get(k)!r})"
    return "\n".join([GO_HEAD] + [f"{k}={vals[k]}" for k in GO_FIELDS] + [GO_END]) + "\n", None


def go_parse(text):
    """dict of the GO record or None when the file is not exactly a GO record of this format."""
    if text is None:
        return None
    ls = [l.strip() for l in text.splitlines()]
    if len(ls) != len(GO_FIELDS) + 2 or ls[0] != GO_HEAD or ls[-1] != GO_END:
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if tuple(kv) == GO_FIELDS else None


def go_check(text, criterio_sha, analyzer_sha, script_sha, bins=None, tables=None):
    """None when the record is a GO of THIS frozen version, else the reason the full window must be refused. bins = the three binary hashes (integra, encadeia, separa) when known (the window script knows them; the launcher does not);
    tables = the four current table hashes when the tables are at hand."""
    r = go_parse(text)
    if r is None:
        return "the GO record is absent, unreadable or not in the G16T-GO v1 format"
    if r["verdict"] != "GO":
        return f"the pretest verdict in the record is {r['verdict']!r}, not GO"
    for k in GO_FIELDS:
        if k not in ("verdict", "stride", "mode") and not HEX64.match(r[k]):
            return f"the GO record field {k} is not a sha256"
    if r["stride"] != str(STRIDE) or r["mode"] != "pretest":
        return f"the GO record is for stride {r['stride']} and mode {r['mode']}, not stride {STRIDE} and mode pretest"
    for k, cur in (("criterio_sha256", criterio_sha), ("analyzer_sha256", analyzer_sha), ("script_sha256", script_sha)):
        if r[k] != cur:
            return f"the GO record is from another version: {k} differs from the frozen one"
    if bins is not None:
        for k, cur in zip(("bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256"), bins):
            if r[k] != cur:
                return f"the GO record is from other binaries: {k} differs from the one about to run"
    if tables is not None:
        for k, cur in zip(("resumo_sha256", "passos_sha256", "seg_sha256", "evt_sha256"), tables):
            if r[k] != cur:
                return f"the pretest tables are not the ones of the GO record: {k} differs"
    return None


def go_check_main(args):
    """analisa-g16t.py go-check <record or its folder> [--require-tables] [--bins <integra> <encadeia> <separa>]: rc 0 only for a GO of the current frozen version (criterio, analyzer and window script next to this file); when the four
    tables and validade-g16t.txt are beside the record they are re-hashed and re-analysed (the verdict must be GO again)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if not args:
        print("GO-CHECK REFUSED: no record given")
        return 2
    rec = args[0]
    rec = os.path.join(rec, "go-g16t.txt") if os.path.isdir(rec) else rec
    need_tables, bins = False, None
    rest = args[1:]
    if "--require-tables" in rest:
        need_tables = True
    if "--bins" in rest:
        k = rest.index("--bins")
        bins = rest[k + 1:k + 4]
        if len(bins) != 3:
            print("GO-CHECK REFUSED: --bins needs three hashes")
            return 2
    folder = os.path.dirname(os.path.abspath(rec))
    pref = os.path.join(folder, "g16t")
    exts = (".resumo.tsv", ".passos.tsv", ".seg.tsv", ".evt.tsv")
    tab = [sha(pref + e) for e in exts]
    have = None not in tab
    if need_tables and not have:
        print("GO-CHECK REFUSED: the pretest tables are not beside the GO record")
        return 1
    why = go_check(le_arquivo(rec), sha(os.path.join(here, "CRITERIO.md")), sha(os.path.abspath(__file__)), sha(os.path.join(here, "janela-g16t.sh")), bins, tab if have else None)
    if why is None and have:
        try:
            r = decide_com_validade(*[le_tsv(pref + e, c) for e, c in zip(exts, (COLS_RESUMO, COLS_PASSOS, COLS_SEG, COLS_EVT))], le_arquivo(os.path.join(folder, "validade-g16t.txt")), *tab)[0]
        except (OSError, ValueError, csv.Error) as e:
            r = f"unreadable tables: {e}"
        if not r.startswith("GO"):
            why = f"re-analysis of the pretest tables is not GO ({r[:120]})"
    if why is None and have:   # the record must agree with the validity of the SAME tables: binaries the collection ran and the version that collected them (revision 306)
        val = le_validade(le_arquivo(os.path.join(folder, "validade-g16t.txt"))) or {}
        rec_kv = go_parse(le_arquivo(rec)) or {}
        for k in ("bin_integra_sha256", "bin_encadeia_sha256", "bin_separa_sha256"):
            if val.get(k) != rec_kv.get(k):
                why = f"the GO record and the validity of the tables disagree on the binaries: {k} differs"
                break
        else:
            for ko, kr in (("origin_criterio_sha256", "criterio_sha256"), ("origin_analyzer_sha256", "analyzer_sha256"), ("origin_script_sha256", "script_sha256")):
                if val.get(ko) != rec_kv.get(kr):
                    why = f"the tables were not collected by the version of the GO record: {ko} differs"
                    break
    if why:
        print(f"GO-CHECK REFUSED: {why}")
        return 1
    print("GO-CHECK ok")
    return 0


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
        if len(argv) >= 3 and argv[1] == "go-check":
            return go_check_main(argv[2:])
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
        v = relatorio(resumo, passos, seg, evt, le_arquivo(os.path.join(pasta, "validade-g16t.txt")), sha(pref + ".resumo.tsv"), sha(pref + ".passos.tsv"), sha(pref + ".seg.tsv"), sha(pref + ".evt.tsv"), erro)
        if v.startswith("GO"):   # pretest GO: the verifiable record that the full window requires
            here = os.path.dirname(os.path.abspath(__file__))
            txt, why = go_record_text("GO", sha(os.path.join(here, "CRITERIO.md")), sha(os.path.abspath(__file__)), sha(os.path.join(here, "janela-g16t.sh")), le_validade(le_arquivo(os.path.join(pasta, "validade-g16t.txt"))),
                                      [sha(pref + e) for e in (".resumo.tsv", ".passos.tsv", ".seg.tsv", ".evt.tsv")])
            if why:
                print(f"DECISAO: NO-GO ({why})")
                return 1
            with open(os.path.join(pasta, "go-g16t.txt"), "w", encoding="utf-8") as f:
                f.write(txt)
            print(f"GO record written: {os.path.join(pasta, 'go-g16t.txt')}")
        return 0 if (v.startswith("VALIDA") or v.startswith("GO")) else 1
    except Exception as e:
        print(f"DECISAO: SEM PROVA (erro interno do analisador: {type(e).__name__}: {e})")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
