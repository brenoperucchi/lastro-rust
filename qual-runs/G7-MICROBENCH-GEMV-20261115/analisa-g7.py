#!/usr/bin/env python3
"""G7: aplica a regra de decisao CONGELADA (CRITERIO.md, secao 4) ao resumo do microbench. Uso:
  analisa-g7.py <prefixo>      (le <prefixo>.resumo.tsv e, na MESMA pasta, validade-g7.txt escrito pelo roteiro no fim da janela;
                               so aplica a regra numerica se a validade da mesma execucao for VALIDA e os hashes baterem)
  analisa-g7.py autoteste
So le o resumo; nenhuma constante da regra vem do dado."""
import sys, csv, os, hashlib

REPS = 9
LIM_LAT = 30.0        # % do pico: abaixo disto a forma e "L" (latencia)
LIM_PERTO = 60.0      # % do pico: a partir daqui a forma e "P" (perto do pico)
RAZAO_SYNC = 2.0      # b_frio / a_frio: "muito acima"
LIM_HOST = 0.8        # enfileiramento / tempo por operacao: a partir daqui a leitura (a) e limitada pelo host
LIM_DISP = 0.25       # (max - min) / mediana do a_frio: acima disto a forma e instavel
FAIXA_PICO = (0.6, 1.1)  # ref_copia_d2d / pico por consulta: fora disto o pico por consulta e suspeito
FORMAS = ["expert_gate_up", "expert_down", "gdn_qkv", "gdn_gate", "gdn_out", "atn_q", "atn_k", "atn_out", "shexp_gate_up", "shexp_down", "lm_head"]
# chamadas por token de decode (informativo, nao entra na regra): experts 8 usados x 40 camadas x (gate, up) / down; GDN 30 camadas; atencao 10 camadas; shared 40 camadas (gate e up); lm_head 1
CHAMADAS = {"expert_gate_up": 640, "expert_down": 320, "gdn_qkv": 30, "gdn_gate": 30, "gdn_out": 30, "atn_q": 10, "atn_k": 20, "atn_out": 10, "shexp_gate_up": 80, "shexp_down": 40, "lm_head": 1}


def le(prefixo):
    d = {}
    with open(prefixo + ".resumo.tsv") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d.setdefault(r["forma"], {})[r["chave"]] = r["valor"]
    return d


def num(d, forma, chave):
    try:
        return float(d[forma][chave])
    except (KeyError, ValueError):
        return None


def classifica(d, forma):
    """Devolve (classe, detalhe). L latencia, P perto do pico, M intermediaria, H limitada pelo host, N instavel/sem dado."""
    pct = num(d, forma, "a_frio_pct_pico_mediana")
    us = num(d, forma, "a_frio_us_op_mediana")
    mn, mx = num(d, forma, "a_frio_us_op_min"), num(d, forma, "a_frio_us_op_max")
    enq = num(d, forma, "a_frio_enq_us_op_mediana")
    b = num(d, forma, "b_frio_us_op_mediana")
    if None in (pct, us, mn, mx, enq, b) or us <= 0:
        return "N", "dado ausente"
    if num(d, forma, "a_frio_reps_medidas") != REPS or num(d, forma, "b_frio_reps_medidas") != REPS:
        return "N", "repeticoes incompletas"
    razao = b / us
    if (mx - mn) / us > LIM_DISP:
        return "N", f"instavel: dispersao {(mx - mn) / us:.2f} da mediana (limite {LIM_DISP})"
    if enq >= LIM_HOST * us:
        return "H", f"enfileiramento {enq:.2f} us/op >= {LIM_HOST} do tempo por operacao {us:.2f}: leitura limitada pelo host, nao mede o kernel (b/a = {razao:.2f})"
    c = "L" if pct < LIM_LAT else ("P" if pct >= LIM_PERTO else "M")
    return c, f"a_frio {pct:.1f}% do pico, {us:.2f} us/op; b/a = {razao:.2f}"


def decide(d):
    linhas = []
    g = d.get("_geral", {})
    p = d.get("_placa", {})
    if g.get("formas_equivalentes") != str(len(FORMAS)) or g.get("formas_planejadas") != str(len(FORMAS)):
        return "SEM PROVA", ["equivalencia ou conjunto de formas incompleto"]
    if any(d.get(f, {}).get("equivalencia") != "ok" for f in FORMAS):
        return "SEM PROVA", ["alguma forma sem equivalencia ok"]
    pico, ref = num(d, "_placa", "pico_gbs"), num(d, "_placa", "ref_copia_d2d_gbs")
    if not pico or not ref:
        return "SEM PROVA", ["pico ou referencia de copia ausente"]
    if not (FAIXA_PICO[0] <= ref / pico <= FAIXA_PICO[1]):
        linhas.append(f"pico por consulta suspeito: copia D2D medida {ref:.0f} GB/s = {ref / pico:.2f} do pico {pico:.0f} GB/s (faixa {FAIXA_PICO})")
        return "NAO DECIDE", linhas
    cls = {}
    for f in FORMAS:
        c, det = classifica(d, f)
        cls[f] = c
        linhas.append(f"{f:15s} {c}  {det}")
    n = {k: sum(1 for v in cls.values() if v == k) for k in "LPMHN"}
    ruins = [f"{f} ({cls[f]})" for f in FORMAS if cls[f] in "HN"]
    if ruins:
        return f"NAO DECIDE (forma sem leitura valida de kernel: {', '.join(ruins)}; L={n['L']} P={n['P']} M={n['M']} H={n['H']} N={n['N']})", linhas
    razoes_p = [num(d, f, "b_frio_us_op_mediana") / num(d, f, "a_frio_us_op_mediana") for f in FORMAS if cls[f] == "P"]
    if n["L"] == len(FORMAS):
        return "CONFIRMA latencia (a abaixo de 30% do pico em todas as formas): segue para um gemv_q8 v2", linhas
    if n["L"] == 0 and n["P"] >= 1 and all(r >= RAZAO_SYNC for r in razoes_p):
        return "INVERTE para lancamento/sync (a perto do pico e b muito acima de a nas formas P; nenhuma forma L)", linhas
    return f"NAO DECIDE (L={n['L']} P={n['P']} M={n['M']} H={n['H']} N={n['N']})", linhas


def le_validade(texto):
    """Interpreta validade-g7.txt (formato do roteiro). Devolve dict, ou None se malformado/incompleto."""
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != "G7-VALIDADE v1" or ls[-1] != "FIM-VALIDADE":
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if "estado" in kv else None


def decide_com_validade(d, texto_validade, sha_resumo):
    """Primeiro a validade da MESMA execucao; so entao a regra numerica. Sem evidencia, SEM PROVA, REPROVA ou falha final: nenhuma decisao."""
    v = le_validade(texto_validade)
    if v is None:
        return "SEM PROVA (evidencia de validade da janela ausente ou malformada: nenhuma decisao tecnica)", []
    # contrato do produtor: estado, rc e veredito SEMPRE presentes e coerentes (VALIDA exige rc=0 e veredito=VALIDO)
    for campo in ("estado", "rc", "veredito", "resumo_sha256"):
        if campo not in v:
            return f"SEM PROVA (registro de validade sem o campo {campo}: nenhuma decisao tecnica)", []
    if v["estado"] == "VALIDA" and (v["rc"] != "0" or v["veredito"] != "VALIDO"):
        return f"SEM PROVA (registro contraditorio: estado=VALIDA com rc={v['rc']} e veredito={v['veredito']}: nenhuma decisao tecnica)", []
    if v.get("estado") != "VALIDA":
        return f"SEM PROVA (janela {v.get('estado')}, rc={v.get('rc')}, veredito={v.get('veredito')}: nenhuma decisao tecnica)", []
    if v.get("resumo_sha256") != sha_resumo:
        return "SEM PROVA (o resumo lido nao e o da execucao validada: hash diferente)", []
    return decide(d)


def relatorio(d, texto_validade=None, sha_resumo=None):
    v, linhas = decide_com_validade(d, texto_validade, sha_resumo)
    pico = num(d, "_placa", "pico_gbs")
    print(f"pico por consulta: {pico} GB/s; copia D2D medida: {num(d, '_placa', 'ref_copia_d2d_gbs')} GB/s")
    for l in linhas:
        print(l)
    tot_a = tot_b = 0.0
    ok = not v.startswith("SEM PROVA")
    for f in FORMAS:
        a, b = num(d, f, "a_frio_us_op_mediana"), num(d, f, "b_frio_us_op_mediana")
        if a is None or b is None:
            ok = False
            break
        tot_a += CHAMADAS[f] * a
        tot_b += CHAMADAS[f] * b
    if ok:
        print(f"informativo (nao decide): gemv por token de decode = {tot_a / 1e3:.2f} ms (a_frio) a {tot_b / 1e3:.2f} ms (b_frio), pelas chamadas por token do criterio")
    print("DECISAO:", v)
    return v


def autoteste():
    def base(pct, razao=1.5, enq_frac=0.3, disp=0.05, us=10.0):
        d = {"_placa": {"pico_gbs": "1800", "ref_copia_d2d_gbs": "1500"}, "_geral": {"formas_equivalentes": "11", "formas_planejadas": "11"}}
        for f in FORMAS:
            d[f] = {"equivalencia": "ok", "a_frio_pct_pico_mediana": str(pct), "a_frio_us_op_mediana": str(us), "a_frio_us_op_min": str(us * (1 - disp / 2)),
                    "a_frio_us_op_max": str(us * (1 + disp / 2)), "a_frio_enq_us_op_mediana": str(us * enq_frac), "b_frio_us_op_mediana": str(us * razao),
                    "a_frio_reps_medidas": "9", "b_frio_reps_medidas": "9"}
        return d
    assert decide(base(10))[0].startswith("CONFIRMA")
    assert decide(base(29.9))[0].startswith("CONFIRMA")
    assert decide(base(30.0))[0].startswith("NAO DECIDE")          # 30% ja e intermediaria
    assert decide(base(45))[0].startswith("NAO DECIDE")
    assert decide(base(60, razao=2.0))[0].startswith("INVERTE")
    assert decide(base(75, razao=3.0))[0].startswith("INVERTE")
    assert decide(base(75, razao=1.9))[0].startswith("NAO DECIDE")  # perto do pico mas b nao e muito acima
    d = base(10); d["lm_head"]["a_frio_pct_pico_mediana"] = "75"
    assert decide(d)[0].startswith("NAO DECIDE")                    # misto
    d = base(10, enq_frac=0.8)
    assert decide(d)[0].startswith("NAO DECIDE")                    # host: nao confirma latencia
    assert decide(base(10, enq_frac=0.79))[0].startswith("CONFIRMA")
    assert decide(base(10, disp=0.26))[0].startswith("NAO DECIDE")  # instavel
    assert decide(base(10, disp=0.25))[0].startswith("CONFIRMA")
    d = base(10); d["gdn_qkv"]["b_frio_reps_medidas"] = "8"
    assert decide(d)[0].startswith("NAO DECIDE")
    d = base(10); d["_geral"]["formas_equivalentes"] = "10"
    assert decide(d)[0] == "SEM PROVA"
    d = base(10); d["atn_k"]["equivalencia"] = "falhou"
    assert decide(d)[0] == "SEM PROVA"
    d = base(10); d["_placa"]["ref_copia_d2d_gbs"] = "800"           # 0,44 do pico: pico por consulta suspeito
    assert decide(d)[0].startswith("NAO DECIDE")
    d = base(10); del d["lm_head"]["a_frio_us_op_mediana"]
    assert decide(d)[0].startswith("NAO DECIDE")                    # dado ausente = N, nunca confirma
    # --- rev-1 P2: H ou N em qualquer forma bloqueia CONFIRMA e INVERTE (a partir de 11 formas P validas) ---
    d = base(75, razao=3.0)
    assert decide(d)[0].startswith("INVERTE")
    d = base(75, razao=3.0); d["expert_gate_up"]["a_frio_enq_us_op_mediana"] = "8"       # enfileiramento 8 us (a = 10 us): H
    r = decide(d)[0]; assert r.startswith("NAO DECIDE") and "expert_gate_up (H)" in r, r
    d = base(75, razao=3.0); d["expert_gate_up"]["b_frio_reps_medidas"] = "8"             # 8 repeticoes de b: N
    r = decide(d)[0]; assert r.startswith("NAO DECIDE") and "expert_gate_up (N)" in r, r
    d = base(75, razao=3.0); d["expert_gate_up"]["a_frio_us_op_max"] = "20"; d["expert_gate_up"]["a_frio_us_op_min"] = "9.8"   # dispersao: N
    r = decide(d)[0]; assert r.startswith("NAO DECIDE") and "expert_gate_up (N)" in r, r
    d = base(10); d["gdn_out"]["a_frio_enq_us_op_mediana"] = "8"                          # um H entre 10 L: nao confirma
    assert decide(d)[0].startswith("NAO DECIDE")
    # --- rev-1 P2: validade da janela (mesmo resumo que decide, quatro estados) ---
    ok_v = "G7-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"
    i6 = "G7-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n"
    cleanup = "G7-VALIDADE v1\nestado=INVALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"
    for dd, esperado in [(base(10), "CONFIRMA"), (base(75, razao=3.0), "INVERTE")]:
        assert decide_com_validade(dd, ok_v, "abc")[0].startswith(esperado)
        for ruim in (i6, cleanup, None, "", "G7-VALIDADE v1\nestado=VALIDA\n"):               # I6 ausente, falha de cleanup, registro ausente, vazio, truncado
            assert decide_com_validade(dd, ruim, "abc")[0].startswith("SEM PROVA"), ruim
        assert decide_com_validade(dd, ok_v, "outro")[0].startswith("SEM PROVA")              # resumo de outra execucao
        # rev-1 (rodada 248): registros terminados, com hash certo, mas sem rc, sem veredito ou contraditorios
        sem_rc = "G7-VALIDADE v1\nestado=VALIDA\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"
        sem_ver = "G7-VALIDADE v1\nestado=VALIDA\nrc=0\nresumo_sha256=abc\nFIM-VALIDADE\n"
        sem_campos = "G7-VALIDADE v1\nestado=VALIDA\nresumo_sha256=abc\nFIM-VALIDADE\n"
        rc4 = "G7-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n"
        rc4_ok = "G7-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"
        rc0_ruim = "G7-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n"
        for ruim in (sem_rc, sem_ver, sem_campos, rc4, rc4_ok, rc0_ruim):
            assert decide_com_validade(dd, ruim, "abc")[0].startswith("SEM PROVA"), ruim
    print("autoteste ok")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        autoteste()
    elif len(sys.argv) == 2:
        pref = sys.argv[1]
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-g7.txt")) as f:
                val = f.read()
        except OSError:
            val = None
        with open(pref + ".resumo.tsv", "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        relatorio(le(pref), val, sha)
    else:
        print(__doc__)
        sys.exit(2)
