#!/usr/bin/env python3
"""G11: aplica a regra CONGELADA (CRITERIO.md, secao 4) ao resumo do microbench dos candidatos gemv_q8_expert_v2* (Ea, Eb, Ec). Uso:
  analisa-g11.py <prefixo>      (le <prefixo>.resumo.tsv e, na MESMA pasta, validade-g11.txt escrito pelo roteiro no fim da janela;
                               so aplica a regra se a validade da mesma execucao for VALIDA (estado, rc=0, veredito=VALIDO) e o hash do resumo bater)
  analisa-g11.py autoteste
Nenhuma constante da regra vem do dado."""
import sys, csv, os, hashlib

REPS = 9
CANDS = ["ea", "eb", "ec"]             # ordem fixa (desempate declarado: o primeiro desta lista)
FORMAS = ["expert_gate", "expert_up", "expert_down"]
LAT_MAX = 1.05        # S2 (LATENCIA): nenhuma matriz fica mais de 5% mais lenta (a_frio), nem a cadeia assincrona (cadeia8 a)
R_SUCESSO = 0.65      # SUCESSO: tempo por token dos 8 experts (cadeia8 b, um sync por lancamento como o motor) <= 0,65 do atual
R_PARCIAL = 0.85      # PARCIAL: <= 0,85 do atual
EMPATE = 0.02         # dois candidatos a menos de 2% no tempo da cadeia b: empate declarado
LIM_DISP = 0.25       # (max - min) / mediana
FAIXA_PICO = (0.6, 1.1)
CAMADAS = 40          # so para a conta informativa por passo de decode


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


def leitura(d, forma, prefixo, sufixo):
    """Mediana (us) de `<prefixo>_us_<sufixo>_mediana` ou (None, motivo) se a leitura nao e estavel/completa."""
    us = num(d, forma, f"{prefixo}_{sufixo}_mediana")
    mn, mx = num(d, forma, f"{prefixo}_{sufixo}_min"), num(d, forma, f"{prefixo}_{sufixo}_max")
    if None in (us, mn, mx) or us <= 0:
        return None, "dado ausente"
    if num(d, forma, f"{prefixo}_reps_medidas") != REPS:
        return None, "repeticoes incompletas"
    if (mx - mn) / us > LIM_DISP:
        return None, f"instavel: dispersao {(mx - mn) / us:.2f}"
    return us, ""


def avalia(d, c):
    """Classe de um candidato: REPROVADO, NAO DECIDE, SUCESSO, PARCIAL, NAO MELHORA. Devolve (classe, tempo_cadeia_b_us, linhas)."""
    linhas = []
    eq = {f: d.get(f, {}).get(f"{c}_equivalencia") for f in FORMAS}
    # o produtor (microbench_g11.rs) grava "ok" ou "reprova_D: <motivo>"; ausente ou qualquer outro valor NAO e evidencia de S1 nem de reprovacao
    reprovadas = [f for f in FORMAS if isinstance(eq[f], str) and eq[f].startswith("reprova_D:")]
    if reprovadas:
        return "REPROVADO", None, [f"{c}: fora do limite D em: {', '.join(reprovadas)}"]
    sem_eq = [f for f in FORMAS if eq[f] != "ok"]
    if sem_eq:
        return "NAO DECIDE", None, [f"{c}: equivalencia ausente ou com estado desconhecido em: {', '.join(sem_eq)}"]
    sem, at, ca = [], {}, {}
    for f in FORMAS:
        a, ma = leitura(d, f, "atual_a_frio", "us_op")
        b, mb = leitura(d, f, f"{c}_a_frio", "us_op")
        if a is None or b is None:
            sem.append(f"{f} ({'atual: ' + ma if a is None else c + ': ' + mb})")
        else:
            at[f], ca[f] = a, b
    ab, mab = leitura(d, "cadeia8", "atual_b", "us_token")
    cb, mcb = leitura(d, "cadeia8", f"{c}_b", "us_token")
    aa, maa = leitura(d, "cadeia8", "atual_a", "us_token")
    ca_, mca = leitura(d, "cadeia8", f"{c}_a", "us_token")
    for nome, v, m in [("cadeia8 b atual", ab, mab), (f"cadeia8 b {c}", cb, mcb), ("cadeia8 a atual", aa, maa), (f"cadeia8 a {c}", ca_, mca)]:
        if v is None:
            sem.append(f"{nome} ({m})")
    if sem:
        return "NAO DECIDE", None, [f"{c}: leituras sem validade: {'; '.join(sem)}"]
    for f in FORMAS:
        linhas.append(f"  {c} {f:12s} atual {at[f]:8.2f} us  cand {ca[f]:8.2f} us  ganho {at[f] / ca[f]:5.2f}x")
    r_b, r_a = cb / ab, ca_ / aa
    linhas.append(f"  {c} cadeia8 b (engine, sync por lancamento): atual {ab:9.1f} us/token  cand {cb:9.1f} us/token  razao {r_b:.3f}  (x{CAMADAS} camadas: {ab * CAMADAS / 1e3:.2f} -> {cb * CAMADAS / 1e3:.2f} ms/passo, informativo)")
    linhas.append(f"  {c} cadeia8 a (encadeado):                  atual {aa:9.1f} us/token  cand {ca_:9.1f} us/token  razao {r_a:.3f}")
    lentas = [f for f in FORMAS if ca[f] > LAT_MAX * at[f]]
    if lentas or r_a > LAT_MAX:
        motivo = []
        if lentas:
            motivo.append(f"matrizes mais de 5% mais lentas: {', '.join(lentas)}")
        if r_a > LAT_MAX:
            motivo.append("cadeia assincrona mais de 5% mais lenta")
        return "NAO MELHORA", cb, linhas + [f"  {c}: S2 falha ({'; '.join(motivo)})"]
    if r_b <= R_SUCESSO:
        return "SUCESSO", cb, linhas
    if r_b <= R_PARCIAL:
        return "PARCIAL", cb, linhas
    return "NAO MELHORA", cb, linhas


def decide(d):
    g = d.get("_geral", {})
    if g.get("formas_concluidas") != str(len(FORMAS)) or g.get("formas_planejadas") != str(len(FORMAS)) or g.get("cadeia_concluida") != "1":
        return "SEM PROVA (formas ou cenario cadeia8 incompletos)", []
    if any(d.get(f, {}).get("atual_equivalencia") != "ok" for f in FORMAS):
        return "SEM PROVA (o kernel atual sem equivalencia ok)", []
    pico, ref = num(d, "_placa", "pico_gbs"), num(d, "_placa", "ref_copia_d2d_gbs")
    if not pico or not ref:
        return "SEM PROVA (pico ou referencia de copia ausente)", []
    if not (FAIXA_PICO[0] <= ref / pico <= FAIXA_PICO[1]):
        return "NAO DECIDE (pico por consulta suspeito)", []
    saida, res = [], {}
    for c in CANDS:
        cl, tempo, ls = avalia(d, c)
        res[c] = (cl, tempo)
        saida.append(f"{c}: {cl}")
        saida += ls
    if any(cl == "NAO DECIDE" for cl, _ in res.values()):
        return "NAO DECIDE (algum candidato sem leitura valida; nenhuma escolha)", saida
    for classe in ("SUCESSO", "PARCIAL"):
        bons = [c for c in CANDS if res[c][0] == classe]
        if bons:
            melhor = min(bons, key=lambda c: res[c][1])
            empatados = [c for c in bons if c == melhor or res[c][1] < res[melhor][1] * (1 + EMPATE)]   # estrito: menos de 2%
            escolhido = empatados[0]
            nota = f" (EMPATE declarado entre {', '.join(empatados)}; segue {escolhido} pela ordem fixa)" if len(empatados) > 1 else ""
            return f"ESCOLHA {escolhido}: {classe}{nota}", saida
    return "NENHUM CANDIDATO melhora o bastante (nenhuma escolha; a proxima unidade muda de estrategia)", saida


def le_validade(texto):
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != "G11-VALIDADE v1" or ls[-1] != "FIM-VALIDADE":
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
    BASE = {"expert_gate": 20.27, "expert_up": 20.27, "expert_down": 3.29}
    CAD = {"atual_b": 580.0, "atual_a": 360.0}

    def sint(cand=None, equiv=None):
        """cand = {nome: {"gate": x, "up": y, "down": z (us), "b": us/token, "a": us/token}}; padrao: igual ao atual."""
        d = {"_placa": {"pico_gbs": "1792", "ref_copia_d2d_gbs": "1500"}, "_geral": {"formas_concluidas": "3", "formas_planejadas": "3", "cadeia_concluida": "1"}, "cadeia8": {}}
        for f in FORMAS:
            d[f] = {"atual_equivalencia": "ok"}
            for k in ["atual"] + CANDS:
                us = BASE[f] if k == "atual" else (cand or {}).get(k, {}).get(f, BASE[f])
                d[f].update({f"{k}_a_frio_us_op_mediana": str(us), f"{k}_a_frio_us_op_min": str(us * 0.99), f"{k}_a_frio_us_op_max": str(us * 1.01), f"{k}_a_frio_reps_medidas": "9"})
                if k != "atual":
                    d[f][f"{k}_equivalencia"] = (equiv or {}).get(k, {}).get(f, "ok")
        for k in ["atual"] + CANDS:
            for m in ("a", "b"):
                us = CAD[f"atual_{m}"] if k == "atual" else (cand or {}).get(k, {}).get(m, CAD[f"atual_{m}"])
                d["cadeia8"].update({f"{k}_{m}_us_token_mediana": str(us), f"{k}_{m}_us_token_min": str(us * 0.99), f"{k}_{m}_us_token_max": str(us * 1.01), f"{k}_{m}_reps_medidas": "9"})
        return d

    def bom(rb, ra=None, gate=None, up=None, down=None):
        return {"b": CAD["atual_b"] * rb, "a": CAD["atual_a"] * (ra if ra is not None else rb), "expert_gate": gate or 5.0, "expert_up": up or 5.0, "expert_down": down or 3.0}

    # SUCESSO: razao 0,65 passa, 0,6501 cai para PARCIAL
    assert decide(sint(cand={"ea": bom(0.65)}))[0].startswith("ESCOLHA ea: SUCESSO"), decide(sint(cand={"ea": bom(0.65)}))[0]
    assert decide(sint(cand={"ea": bom(0.6501)}))[0].startswith("ESCOLHA ea: PARCIAL")
    assert decide(sint(cand={"ea": bom(0.85)}))[0].startswith("ESCOLHA ea: PARCIAL")
    assert decide(sint(cand={"ea": bom(0.8501)}))[0].startswith("NENHUM")
    # S2 por matriz: 1,05x passa, 1,0501x nao (mesmo com a cadeia excelente)
    assert decide(sint(cand={"ea": bom(0.5, down=3.29 * 1.05)}))[0].startswith("ESCOLHA ea: SUCESSO")
    r = decide(sint(cand={"ea": bom(0.5, down=3.29 * 1.0501)}))[0]; assert r.startswith("NENHUM"), r
    # S2 da cadeia assincrona: 1,05 passa, 1,0501 nao
    assert decide(sint(cand={"ea": bom(0.5, ra=1.05)}))[0].startswith("ESCOLHA ea: SUCESSO")
    assert decide(sint(cand={"ea": bom(0.5, ra=1.0501)}))[0].startswith("NENHUM")
    # equivalencia: fora do limite D e REPROVADO e nunca e escolhido, mesmo sendo o mais rapido
    d = sint(cand={"ea": bom(0.4), "eb": bom(0.6)}, equiv={"ea": {"expert_up": "reprova_D: x"}}); r = decide(d)[0]; assert r.startswith("ESCOLHA eb: SUCESSO"), r
    d = sint(cand={c: bom(0.5) for c in CANDS}, equiv={c: {"expert_gate": "reprova_D: x"} for c in CANDS}); assert decide(d)[0].startswith("NENHUM")
    # escolha pelo menor tempo da cadeia b; empate a menos de 2%: o primeiro da ordem fixa, declarado
    d = sint(cand={"ea": bom(0.6), "eb": bom(0.5)}); assert decide(d)[0].startswith("ESCOLHA eb: SUCESSO"), decide(d)[0]
    d = sint(cand={"ea": bom(0.5), "eb": bom(0.509)}); r = decide(d)[0]; assert r.startswith("ESCOLHA ea: SUCESSO") and "EMPATE" in r, r
    d = sint(cand={"ea": bom(0.5), "eb": bom(0.52)}); assert "EMPATE" not in decide(d)[0]
    d = sint(cand={"ea": bom(0.5125), "eb": bom(0.5)}); assert "EMPATE" not in decide(d)[0] and decide(d)[0].startswith("ESCOLHA eb"), decide(d)[0]
    d = sint(cand={"ea": bom(0.5), "eb": bom(0.5 * 1.025)}); assert "EMPATE" not in decide(d)[0]
    # empate ESTRITO (menos de 2%): 102,0 contra 100,0 us e 295,8 contra 290,0 us NAO empatam; abaixo da fronteira empata
    for hi, lo in [(102.0, 100.0), (295.8, 290.0), (296.0, 290.0)]:
        d = sint(cand={"ea": dict(bom(0.5), b=hi), "eb": dict(bom(0.5), b=lo)}); r = decide(d)[0]; assert r.startswith("ESCOLHA eb") and "EMPATE" not in r, (hi, lo, r)
    d = sint(cand={"ea": dict(bom(0.5), b=101.99), "eb": dict(bom(0.5), b=100.0)}); r = decide(d)[0]; assert r.startswith("ESCOLHA ea") and "EMPATE" in r, r
    d = sint(cand={"ea": dict(bom(0.5), b=295.0), "eb": dict(bom(0.5), b=290.0)}); r = decide(d)[0]; assert r.startswith("ESCOLHA ea") and "EMPATE" in r, r
    # equivalencia ausente ou desconhecida: NAO DECIDE do candidato e NENHUMA escolha (mesmo com outro candidato bom); reprova_D explicita exclui so aquele
    for c in CANDS:
        for f in FORMAS:
            d = sint(cand={x: bom(0.5) for x in CANDS}); assert decide(d)[0].startswith("ESCOLHA")
            del d[f][f"{c}_equivalencia"]; r = decide(d)[0]; assert r.startswith("NAO DECIDE") and "ESCOLHA" not in r, (c, f, r)
            d[f][f"{c}_equivalencia"] = "talvez"; r = decide(d)[0]; assert r.startswith("NAO DECIDE") and "ESCOLHA" not in r, (c, f, r)
            d[f][f"{c}_equivalencia"] = ""; assert decide(d)[0].startswith("NAO DECIDE")
            d[f][f"{c}_equivalencia"] = "reprova_D: x"; r = decide(d)[0]; assert r.startswith("ESCOLHA") and not r.startswith(f"ESCOLHA {c}"), (c, f, r)
    # reprova explicita num candidato e ausencia em outro: nenhuma escolha
    d = sint(cand={x: bom(0.5) for x in CANDS}); d["expert_up"]["ea_equivalencia"] = "reprova_D: x"; del d["expert_gate"]["eb_equivalencia"]; assert decide(d)[0].startswith("NAO DECIDE")
    # classe antes do tempo: SUCESSO mais lento que um PARCIAL mais rapido nao existe por construcao (0,65 < 0,85); PARCIAL nunca ganha de SUCESSO
    d = sint(cand={"ea": bom(0.64), "eb": bom(0.8)}); assert decide(d)[0].startswith("ESCOLHA ea: SUCESSO")
    d = sint(cand={"ea": bom(0.9), "eb": bom(0.8)}); assert decide(d)[0].startswith("ESCOLHA eb: PARCIAL")
    # leitura instavel, repeticoes incompletas, dado ausente: NAO DECIDE (nenhuma escolha)
    d = sint(cand={"ea": bom(0.5)}); d["cadeia8"]["ea_b_us_token_max"] = str(float(d["cadeia8"]["ea_b_us_token_mediana"]) * 1.3); assert decide(d)[0].startswith("NAO DECIDE")
    d = sint(cand={"ea": bom(0.5)}); d["expert_up"]["ea_a_frio_us_op_max"] = str(float(d["expert_up"]["ea_a_frio_us_op_mediana"]) * 1.2501); d["expert_up"]["ea_a_frio_us_op_min"] = d["expert_up"]["ea_a_frio_us_op_mediana"]; assert decide(d)[0].startswith("NAO DECIDE")
    d = sint(cand={"ea": bom(0.5)}); d["expert_up"]["ea_a_frio_us_op_max"] = str(float(d["expert_up"]["ea_a_frio_us_op_mediana"]) * 1.2499); d["expert_up"]["ea_a_frio_us_op_min"] = d["expert_up"]["ea_a_frio_us_op_mediana"]; assert not decide(d)[0].startswith("NAO DECIDE")
    d = sint(cand={"ea": bom(0.5)}); d["expert_up"]["eb_a_frio_reps_medidas"] = "8"; assert decide(d)[0].startswith("NAO DECIDE")
    d = sint(cand={"ea": bom(0.5)}); del d["cadeia8"]["atual_b_us_token_mediana"]; assert decide(d)[0].startswith("NAO DECIDE")
    d = sint(cand={"ea": bom(0.5)}); d["cadeia8"]["ec_a_reps_medidas"] = "10"; assert decide(d)[0].startswith("NAO DECIDE")
    # kernel atual sem equivalencia, formas/cadeia incompletas, pico suspeito
    d = sint(cand={"ea": bom(0.5)}); d["expert_down"]["atual_equivalencia"] = "x"; assert decide(d)[0].startswith("SEM PROVA")
    d = sint(cand={"ea": bom(0.5)}); d["_geral"]["formas_concluidas"] = "2"; assert decide(d)[0].startswith("SEM PROVA")
    d = sint(cand={"ea": bom(0.5)}); d["_geral"]["cadeia_concluida"] = "0"; assert decide(d)[0].startswith("SEM PROVA")
    d = sint(cand={"ea": bom(0.5)}); del d["_geral"]["cadeia_concluida"]; assert decide(d)[0].startswith("SEM PROVA")
    d = sint(cand={"ea": bom(0.5)}); d["_placa"]["ref_copia_d2d_gbs"] = "800"; assert decide(d)[0].startswith("NAO DECIDE")
    # validade da janela
    dd = sint(cand={"ea": bom(0.5)})
    okv = "G11-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"
    assert decide_com_validade(dd, okv, "abc")[0].startswith("ESCOLHA")
    ruins = ["G11-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=INVALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=VALIDA\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=VALIDA\nrc=0\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=SEM PROVA\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nFIM-VALIDADE\n",
             "G11-VALIDADE v1\nestado=VALIDA\nrc=0\n", "", None, "G8-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=abc\nFIM-VALIDADE\n"]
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
            with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-g11.txt")) as f:
                val = f.read()
        except OSError:
            val = None
        with open(pref + ".resumo.tsv", "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        relatorio(le(pref), val, sha)
    else:
        print(__doc__)
        sys.exit(2)
