#!/usr/bin/env python3
"""G8: aplica a regra CONGELADA (CRITERIO.md, secao 4) ao resumo do microbench dos candidatos gemv_q8_v2. Uso:
  analisa-g8.py <prefixo>      (le <prefixo>.resumo.tsv e, na MESMA pasta, validade-g8.txt escrito pelo roteiro no fim da janela;
                               so aplica a regra se a validade da mesma execucao for VALIDA (estado, rc=0, veredito=VALIDO) e o hash do resumo bater)
  analisa-g8.py autoteste
Nenhuma constante da regra vem do dado."""
import sys, csv, os, hashlib

REPS = 9
CANDS = ["v2a", "v2b", "v2c"]          # ordem fixa (desempate declarado: a primeira desta lista)
FORMAS = ["expert_gate_up", "expert_down", "gdn_qkv", "gdn_gate", "gdn_out", "atn_q", "atn_k", "atn_out", "shexp_gate_up", "shexp_down", "lm_head"]
LENTAS = ["expert_gate_up", "atn_k", "shexp_gate_up"]                 # K = 2048 com 512 linhas: 20,3 us na G7
GRANDES = ["gdn_qkv", "gdn_gate", "gdn_out", "atn_q", "atn_out"]
G_LENTAS = 3.0        # S3: ganho minimo (us_atual / us_cand) nas formas lentas
PCT_GRANDES = 25.0    # S4: % do pico minimo nas formas grandes (a_frio)
PCT_LMHEAD = 20.0     # S4: % do pico minimo no lm_head
LAT_MAX = 1.05        # S2 (grandeza: LATENCIA): nenhuma forma fica mais de 5% mais lenta, isto e us_cand <= 1,05 x us_atual (ganho >= 1/1,05)
PARCIAL = 0.80        # PARCIAL: tempo de gemv por token <= 0,80 do atual
EMPATE = 0.02         # dois candidatos a menos de 2% no tempo por token: empate declarado
LIM_DISP = 0.25       # (max - min) / mediana do a_frio
FAIXA_PICO = (0.6, 1.1)
# chamadas por token de decode (a mesma tabela da G7)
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


def leitura(d, forma, k):
    """Mediana (us) do a_frio do kernel k, ou (None, motivo) se a leitura nao e estavel/completa."""
    us = num(d, forma, f"{k}_a_frio_us_op_mediana")
    mn, mx = num(d, forma, f"{k}_a_frio_us_op_min"), num(d, forma, f"{k}_a_frio_us_op_max")
    if None in (us, mn, mx) or us <= 0:
        return None, "dado ausente"
    if num(d, forma, f"{k}_a_frio_reps_medidas") != REPS:
        return None, "repeticoes incompletas"
    if (mx - mn) / us > LIM_DISP:
        return None, f"instavel: dispersao {(mx - mn) / us:.2f}"
    return us, ""


def avalia(d, c):
    """Classe de um candidato: REPROVADO, NAO DECIDE, SUCESSO, PARCIAL, NAO MELHORA. Devolve (classe, tempo_token_us, linhas)."""
    linhas = []
    ruins = [f for f in FORMAS if d.get(f, {}).get(f"{c}_equivalencia") != "ok"]
    if ruins:
        return "REPROVADO", None, [f"{c}: fora do limite D (ou sem equivalencia) em: {', '.join(ruins)}"]
    at, ca, g, pct = {}, {}, {}, {}
    sem = []
    for f in FORMAS:
        a, ma = leitura(d, f, "atual")
        b, mb = leitura(d, f, c)
        if a is None or b is None:
            sem.append(f"{f} ({'atual: ' + ma if a is None else c + ': ' + mb})")
            continue
        p = num(d, f, f"{c}_a_frio_pct_pico_mediana")
        if p is None:
            sem.append(f"{f} ({c}: porcentagem do pico ausente ou invalida)")
            continue
        at[f], ca[f], g[f], pct[f] = a, b, a / b, p
    if sem:
        return "NAO DECIDE", None, [f"{c}: formas sem leitura valida: {'; '.join(sem)}"]
    tok_a = sum(CHAMADAS[f] * at[f] for f in FORMAS)
    tok_c = sum(CHAMADAS[f] * ca[f] for f in FORMAS)
    for f in FORMAS:
        linhas.append(f"  {c} {f:15s} atual {at[f]:9.2f} us  cand {ca[f]:9.2f} us  ganho {g[f]:5.2f}x  {pct[f]:5.1f}% do pico")
    linhas.append(f"  {c} gemv por token (informativo): atual {tok_a / 1e3:.2f} ms, cand {tok_c / 1e3:.2f} ms ({tok_c / tok_a:.2f}x)")
    s2 = all(ca[f] <= LAT_MAX * at[f] for f in FORMAS)
    s3 = all(g[f] >= G_LENTAS for f in LENTAS)
    s4 = all(pct[f] is not None and pct[f] >= PCT_GRANDES for f in GRANDES) and pct["lm_head"] is not None and pct["lm_head"] >= PCT_LMHEAD
    if not s2:
        return "NAO MELHORA", tok_c, linhas + [f"  {c}: fica mais de 5% mais lento (latencia > 1,05 x a atual) em: {', '.join(f for f in FORMAS if ca[f] > LAT_MAX * at[f])}"]
    if s3 and s4:
        return "SUCESSO", tok_c, linhas
    if tok_c <= PARCIAL * tok_a:
        return "PARCIAL", tok_c, linhas + [f"  {c}: S3={'ok' if s3 else 'nao'} S4={'ok' if s4 else 'nao'}"]
    return "NAO MELHORA", tok_c, linhas


def decide(d):
    g = d.get("_geral", {})
    if g.get("formas_concluidas") != str(len(FORMAS)) or g.get("formas_planejadas") != str(len(FORMAS)):
        return "SEM PROVA (formas incompletas)", []
    if any(d.get(f, {}).get("atual_equivalencia") != "ok" for f in FORMAS):
        return "SEM PROVA (o kernel atual sem equivalencia ok)", []
    pico, ref = num(d, "_placa", "pico_gbs"), num(d, "_placa", "ref_copia_d2d_gbs")
    if not pico or not ref:
        return "SEM PROVA (pico ou referencia de copia ausente)", []
    if not (FAIXA_PICO[0] <= ref / pico <= FAIXA_PICO[1]):
        return "NAO DECIDE (pico por consulta suspeito)", []
    saida, res = [], {}
    for c in CANDS:
        cl, tok, ls = avalia(d, c)
        res[c] = (cl, tok)
        saida.append(f"{c}: {cl}")
        saida += ls
    if any(cl == "NAO DECIDE" for cl, _ in res.values()):
        return "NAO DECIDE (algum candidato sem leitura valida; nenhuma escolha)", saida
    for classe in ("SUCESSO", "PARCIAL"):
        bons = [c for c in CANDS if res[c][0] == classe]
        if bons:
            melhor = min(bons, key=lambda c: res[c][1])
            empatados = [c for c in bons if res[c][1] <= res[melhor][1] * (1 + EMPATE)]
            escolhido = empatados[0]  # a primeira da ordem fixa
            nota = f" (EMPATE declarado entre {', '.join(empatados)}; segue {escolhido} pela ordem fixa)" if len(empatados) > 1 else ""
            return f"ESCOLHA {escolhido}: {classe}{nota}", saida
    return "NENHUM CANDIDATO melhora o bastante (nenhuma escolha; a proxima unidade muda de estrategia)", saida


def le_validade(texto):
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != "G8-VALIDADE v1" or ls[-1] != "FIM-VALIDADE":
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if "estado" in kv else None


def decide_com_validade(d, texto_validade, sha_resumo):
    v = le_validade(texto_validade)
    if v is None:
        return "SEM PROVA (evidencia de validade da janela ausente ou malformada: nenhuma decisao tecnica)", []
    for campo in ("estado", "rc", "veredito", "resumo_sha256"):
        if campo not in v:
            return f"SEM PROVA (registro de validade sem o campo {campo}: nenhuma decisao tecnica)", []
    if v["estado"] == "VALIDA" and (v["rc"] != "0" or v["veredito"] != "VALIDO"):
        return f"SEM PROVA (registro contraditorio: estado=VALIDA com rc={v['rc']} e veredito={v['veredito']}: nenhuma decisao tecnica)", []
    if v["estado"] != "VALIDA":
        return f"SEM PROVA (janela {v['estado']}, rc={v['rc']}, veredito={v['veredito']}: nenhuma decisao tecnica)", []
    if v["resumo_sha256"] != sha_resumo:
        return "SEM PROVA (o resumo lido nao e o da execucao validada: hash diferente)", []
    return decide(d)


def relatorio(d, texto_validade=None, sha_resumo=None):
    v, linhas = decide_com_validade(d, texto_validade, sha_resumo)
    print(f"pico por consulta: {num(d, '_placa', 'pico_gbs')} GB/s; copia D2D medida: {num(d, '_placa', 'ref_copia_d2d_gbs')} GB/s")
    for l in linhas:
        print(l)
    print("DECISAO:", v)
    return v


def autoteste():
    def sint(us_atual=None, cand=None, equiv=None, pct=None):
        """Resumo sintetico: atual com os tempos da G7; cand = {nome: {forma: us}}; pct = {nome: {forma: %}}."""
        base_us = {"expert_gate_up": 20.27, "expert_down": 3.29, "gdn_qkv": 127.3, "gdn_gate": 73.0, "gdn_out": 86.8, "atn_q": 127.4, "atn_k": 20.27,
                   "atn_out": 86.8, "shexp_gate_up": 20.27, "shexp_down": 3.3, "lm_head": 3304.6}
        d = {"_placa": {"pico_gbs": "1792", "ref_copia_d2d_gbs": "1500"}, "_geral": {"formas_concluidas": "11", "formas_planejadas": "11"}}
        for f in FORMAS:
            d[f] = {"atual_equivalencia": "ok"}
            for k, us in [("atual", base_us[f])] + [(c, (cand or {}).get(c, {}).get(f, base_us[f])) for c in CANDS]:
                d[f].update({f"{k}_a_frio_us_op_mediana": str(us), f"{k}_a_frio_us_op_min": str(us * 0.99), f"{k}_a_frio_us_op_max": str(us * 1.01), f"{k}_a_frio_reps_medidas": "9"})
                if k != "atual":
                    peso = {"lm_head": 540_000_000}.get(f, 1_000_000)
                    d[f][f"{k}_a_frio_pct_pico_mediana"] = str((pct or {}).get(k, {}).get(f, 100.0 * 0 + 5.0))
                    d[f][f"{k}_equivalencia"] = (equiv or {}).get(k, {}).get(f, "ok")
        return d
    def bom(fator_lentas=5.0, fator_demais=2.0):
        t = {}
        for f in FORMAS:
            b = {"expert_gate_up": 20.27, "expert_down": 3.29, "gdn_qkv": 127.3, "gdn_gate": 73.0, "gdn_out": 86.8, "atn_q": 127.4, "atn_k": 20.27, "atn_out": 86.8,
                 "shexp_gate_up": 20.27, "shexp_down": 3.3, "lm_head": 3304.6}[f]
            t[f] = b / (fator_lentas if f in LENTAS else fator_demais)
        return t
    ok_pct = {f: 40.0 for f in FORMAS}
    # SUCESSO
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct})
    assert decide(d)[0].startswith("ESCOLHA v2a: SUCESSO"), decide(d)[0]
    # limites: ganho 3,0 nas lentas passa, 2,99 nao (cai para PARCIAL se o tempo por token melhorou 20%)
    d = sint(cand={"v2a": bom(fator_lentas=3.0)}, pct={"v2a": ok_pct}); assert decide(d)[0].startswith("ESCOLHA v2a: SUCESSO")
    d = sint(cand={"v2a": bom(fator_lentas=2.99)}, pct={"v2a": ok_pct}); assert decide(d)[0].startswith("ESCOLHA v2a: PARCIAL"), decide(d)[0]
    # S4: 25% passa, 24,9 nao; lm_head 20 / 19,9
    p = dict(ok_pct); p["gdn_qkv"] = 25.0; assert decide(sint(cand={"v2a": bom()}, pct={"v2a": p}))[0].startswith("ESCOLHA v2a: SUCESSO")
    p["gdn_qkv"] = 24.9; assert decide(sint(cand={"v2a": bom()}, pct={"v2a": p}))[0].startswith("ESCOLHA v2a: PARCIAL")
    p = dict(ok_pct); p["lm_head"] = 20.0; assert decide(sint(cand={"v2a": bom()}, pct={"v2a": p}))[0].startswith("ESCOLHA v2a: SUCESSO")
    p["lm_head"] = 19.9; assert decide(sint(cand={"v2a": bom()}, pct={"v2a": p}))[0].startswith("ESCOLHA v2a: PARCIAL")
    # regressao (LATENCIA): uma forma com 1,05 x o tempo atual passa, 1,0501 x nao
    t = bom(); t["expert_down"] = 3.29 * 1.05; assert decide(sint(cand={"v2a": t}, pct={"v2a": ok_pct}))[0].startswith("ESCOLHA v2a")
    t = bom(); t["expert_down"] = 3.29 * 1.0501; assert decide(sint(cand={"v2a": t}, pct={"v2a": ok_pct}))[0].startswith("NENHUM"), decide(sint(cand={"v2a": t}, pct={"v2a": ok_pct}))[0]
    # tempo por token: 0,80 passa, melhora menor nao
    t = {f: sint()[f]["atual_a_frio_us_op_mediana"] for f in FORMAS}
    t = {f: float(v) * 0.79 for f, v in t.items()}
    assert decide(sint(cand={"v2a": t}, pct={"v2a": {f: 1.0 for f in FORMAS}}))[0].startswith("ESCOLHA v2a: PARCIAL")
    t = {f: v / 0.79 * 0.81 for f, v in t.items()}
    assert decide(sint(cand={"v2a": t}, pct={"v2a": {f: 1.0 for f in FORMAS}}))[0].startswith("NENHUM")
    # equivalencia: um candidato fora do limite D e REPROVADO e nunca e escolhido, mesmo sendo o mais rapido
    d = sint(cand={"v2a": bom(10, 10), "v2b": bom(4, 2)}, pct={"v2a": ok_pct, "v2b": ok_pct}, equiv={"v2a": {"atn_k": "reprova_D: x"}})
    r = decide(d)[0]; assert r.startswith("ESCOLHA v2b: SUCESSO"), r
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct}, equiv={c: {"gdn_out": "reprova_D: x"} for c in CANDS}); assert decide(d)[0].startswith("NENHUM")
    # escolha: o mais rapido por token; empate a menos de 2%: primeira da ordem fixa, declarado
    d = sint(cand={"v2a": bom(5, 2), "v2b": bom(5, 3)}, pct={"v2a": ok_pct, "v2b": ok_pct}); assert decide(d)[0].startswith("ESCOLHA v2b: SUCESSO"), decide(d)[0]
    d = sint(cand={"v2a": bom(5, 2), "v2b": bom(5, 2.02)}, pct={"v2a": ok_pct, "v2b": ok_pct}); r = decide(d)[0]
    assert r.startswith("ESCOLHA v2a: SUCESSO") and "EMPATE" in r, r
    d = sint(cand={"v2a": bom(5, 2), "v2b": bom(5, 2.5)}, pct={"v2a": ok_pct, "v2b": ok_pct}); assert "EMPATE" not in decide(d)[0]
    # SUCESSO tem prioridade sobre PARCIAL mesmo se o PARCIAL for mais rapido por token? (nao: classe primeiro, depois tempo)
    d = sint(cand={"v2a": bom(5, 2), "v2b": bom(2.5, 20)}, pct={"v2a": ok_pct, "v2b": {f: 1.0 for f in FORMAS}}); assert decide(d)[0].startswith("ESCOLHA v2a: SUCESSO"), decide(d)[0]
    # leitura instavel, repeticoes incompletas, dado ausente: NAO DECIDE (nenhuma escolha)
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct}); d["gdn_qkv"]["v2a_a_frio_us_op_max"] = str(float(d["gdn_qkv"]["v2a_a_frio_us_op_mediana"]) * 1.3); assert decide(d)[0].startswith("NAO DECIDE")
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct}); d["gdn_qkv"]["v2b_a_frio_reps_medidas"] = "8"; assert decide(d)[0].startswith("NAO DECIDE")
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct}); del d["lm_head"]["atual_a_frio_us_op_mediana"]; assert decide(d)[0].startswith("NAO DECIDE")
    # porcentagem do pico ausente (forma pequena, grande e lm_head), por candidato: NAO DECIDE sem excecao; o resumo completo continua escolhendo
    for c in CANDS:
        for f in ("expert_down", "gdn_qkv", "lm_head"):
            d = sint(cand={x: bom() for x in CANDS}, pct={x: ok_pct for x in CANDS}); assert decide(d)[0].startswith("ESCOLHA"), decide(d)[0]
            del d[f][f"{c}_a_frio_pct_pico_mediana"]; assert decide(d)[0].startswith("NAO DECIDE"), (c, f, decide(d)[0])
            d[f][f"{c}_a_frio_pct_pico_mediana"] = "x"; assert decide(d)[0].startswith("NAO DECIDE"), (c, f)
    # kernel atual sem equivalencia, formas incompletas, pico suspeito
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct}); d["atn_q"]["atual_equivalencia"] = "x"; assert decide(d)[0].startswith("SEM PROVA")
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct}); d["_geral"]["formas_concluidas"] = "10"; assert decide(d)[0].startswith("SEM PROVA")
    d = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct}); d["_placa"]["ref_copia_d2d_gbs"] = "800"; assert decide(d)[0].startswith("NAO DECIDE")
    # validade da janela: so a valida e coerente decide
    dd = sint(cand={"v2a": bom()}, pct={"v2a": ok_pct})
    okv = "G8-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"
    assert decide_com_validade(dd, okv, "abc")[0].startswith("ESCOLHA")
    ruins = ["G8-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=INVALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=VALIDA\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=VALIDA\nrc=0\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nFIM-VALIDADE\n",
             "G8-VALIDADE v1\nestado=VALIDA\nrc=0\n", "", None, "G7-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"]
    for r in ruins:
        assert decide_com_validade(dd, r, "abc")[0].startswith("SEM PROVA"), r
    assert decide_com_validade(dd, okv, "outro")[0].startswith("SEM PROVA")
    print("autoteste ok")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        autoteste()
    elif len(sys.argv) == 2:
        pref = sys.argv[1]
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-g8.txt")) as f:
                val = f.read()
        except OSError:
            val = None
        with open(pref + ".resumo.tsv", "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        relatorio(le(pref), val, sha)
    else:
        print(__doc__)
        sys.exit(2)
