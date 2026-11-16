#!/usr/bin/env python3
"""G12: aplica a regra CONGELADA (CRITERIO.md, secao 3) as tabelas do teste g12_integra (chave dos EXPERTS v1 e v2a=ea no modelo completo; o gemv denso fica em v2a nos dois modos). Uso:
  analisa-g12.py <prefixo>      (le <prefixo>.resumo.tsv e <prefixo>.passos.tsv e, na MESMA pasta, validade-g12.txt escrito pelo roteiro no fim da janela;
                               so decide se a validade da mesma execucao for coerente e os hashes das duas tabelas baterem)
  analisa-g12.py autoteste
Nenhuma constante da regra vem do dado: os limites do teste (lim_cruzado_*) sao conferidos contra as constantes abaixo."""
import sys, csv, os, hashlib, statistics

CHAVES = ("v1", "v2a")
ROTEIRO = [("v1", 1), ("v2a", 1), ("v1", 0), ("v2a", 0), ("v2a", 0), ("v1", 0)]   # (chave, descartado) na ordem do pedido 1 a 6
X_GANHO = 1.18        # SUCESSO: ms por passo de decode com experts v1 / com experts v2a (ea) >= 1,18 (o passo cai pelo menos cerca de 15%)
DISP = 0.05           # as duas medianas de uma chave (pedidos medidos) diferem entre si ate 5% da media; senao NAO DECIDE
EMPATE = (0.95, 1.05)  # ganho dentro desta faixa e rotulado EMPATE (e NAO MELHORA)
CRUZ_L2 = 2.0e-6      # limite cruzado v2a x v1, L2 relativo (2 x max(ATOL 1e-6, calibracao f64 8,8e-7))
CRUZ_ABS = 2.8371810914e-05   # limite cruzado v2a x v1, abs (2 x max(ATOL_LOGIT 1e-5, calibracao f64 1,4185905457e-05))
FORCADOS = 5
PASSOS = 16
TETO_NOMINAL = 12 * 1024 ** 3


def le_tsv(caminho, esperado):
    with open(caminho) as f:
        r = csv.DictReader(f, delimiter="\t")
        if r.fieldnames != esperado:
            raise ValueError(f"cabecalho inesperado em {caminho}")
        return list(r)


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float("inf"), float("-inf")) else None


def organiza(resumo, passos):
    """{pedido: {campo: valor}} com chave e descartado, e {pedido: [(passo, ms, id, margem)]}; erro se faltar algo."""
    pedidos, geral = {}, {}
    for r in resumo:
        p = int(r["pedido"])
        if p == 0:
            geral[r["campo"]] = r["valor"]
        else:
            d = pedidos.setdefault(p, {"_chave": r["chave"], "_desc": int(r["descartado"])})
            if d["_chave"] != r["chave"] or d["_desc"] != int(r["descartado"]):
                raise ValueError(f"pedido {p} com chave ou descartado inconsistente")
            d[r["campo"]] = r["valor"]
    ps = {}
    for r in passos:
        ps.setdefault(int(r["pedido"]), []).append((int(r["passo"]), r["ms"], int(r["id"]), num(r["margem"])))
    return pedidos, geral, ps


def mediana_passos(pl):
    ms = [num(m) for (p, m, _, _) in pl if p >= 1]
    return None if len(ms) != PASSOS or None in ms else statistics.median(ms)


def valida_estrutura(pedidos, geral, ps):
    """Devolve None se o roteiro e as tabelas estao completos e coerentes; senao o motivo (vira SEM PROVA)."""
    if sorted(pedidos) != list(range(1, len(ROTEIRO) + 1)):
        return "pedidos diferentes do roteiro congelado"
    for i, (c, desc) in enumerate(ROTEIRO, start=1):
        if pedidos[i]["_chave"] != c or pedidos[i]["_desc"] != desc:
            return f"pedido {i} fora do roteiro (esperado {c}, descartado={desc})"
        for k in ("decode_mediana_ms", "ids_gerados", "cruzado_l2_max", "cruzado_abs_max", "falhas", "div_passo", "div_gap"):
            if k not in pedidos[i]:
                return f"pedido {i} sem o campo {k}"
        pl = ps.get(i, [])
        if sorted(p for (p, _, _, _) in pl) != list(range(PASSOS + 1)):
            return f"pedido {i}: passos incompletos"
        md = mediana_passos(pl)
        rm = num(pedidos[i]["decode_mediana_ms"])
        if md is None or rm is None or md <= 0 or abs(md - rm) > 1e-3 * md + 1e-4:
            return f"pedido {i}: mediana do resumo diferente da recalculada dos passos"
        ids = pedidos[i]["ids_gerados"].split(",")
        if len(ids) != PASSOS + 1 or any(not x.isdigit() for x in ids) or [str(i2) for (p, _, i2, _) in sorted(pl)] != ids:
            return f"pedido {i}: ids do resumo diferentes dos da tabela de passos"
    for k, ref in (("lim_cruzado_l2", CRUZ_L2), ("lim_cruzado_abs", CRUZ_ABS)):
        v = num(geral.get(k))
        if v is None or abs(v - ref) > 1e-9 * ref + 1e-15:
            return f"{k} do teste diferente do congelado"
    teto, pico = num(geral.get("vram_teto_nominal")), num(geral.get("vram_pico_processo"))
    if teto != TETO_NOMINAL or pico is None:
        return "teto nominal ou pico de VRAM ausente"
    return None


def corretude(pedidos, ps):
    """(ok, motivos): regra de corretude do critério para os pedidos v2a (e falhas contra o dump em todos).
    C3: os ids sao validados ATE o primeiro id divergente da referencia (pedido 1) INCLUSIVE; o primeiro desvio so e aceito se for em passo livre (>= 5)
    e o gap (logit maximo da referencia menos o logit que a referencia da ao id escolhido, gravado pelo teste no mesmo contexto) <= 2 x CRUZ_ABS.
    O sufixo depois do primeiro desvio NAO e comparado (prefixos autorregressivos diferentes)."""
    motivos = []
    ref_ids = [i2 for (p, _, i2, _) in sorted(ps[1])]
    for i in sorted(pedidos):
        d = pedidos[i]
        if num(d["falhas"]) != 0:
            motivos.append(f"pedido {i} ({d['_chave']}): falhas={d['falhas']} no teste (limite D contra o dump)")
        if d["_chave"] != "v2a":
            continue
        l2, ab = num(d["cruzado_l2_max"]), num(d["cruzado_abs_max"])
        if l2 is None or ab is None or l2 > CRUZ_L2 or ab > CRUZ_ABS:
            motivos.append(f"pedido {i} (v2a): diferenca de logits contra o v1 fora do limite (L2 {d['cruzado_l2_max']}, abs {d['cruzado_abs_max']})")
        ids = [i2 for (p, _, i2, _) in sorted(ps[i])]
        div = next((k for k, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), None)
        if str(div if div is not None else "-") != d["div_passo"]:
            motivos.append(f"pedido {i} (v2a): primeiro desvio de id {div} diferente do registrado pelo teste ({d['div_passo']})")
        elif div is not None:
            gap = num(d["div_gap"])
            if not (div >= FORCADOS and gap is not None and gap <= 2 * CRUZ_ABS):
                motivos.append(f"pedido {i} (v2a): primeiro id diferente do v1 no passo {div} (gap {d['div_gap']}): nao e empate de logits")
        elif d["div_gap"] != "-":
            motivos.append(f"pedido {i} (v2a): sem desvio mas com div_gap registrado")
    return (not motivos), motivos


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
    # o ea tem de mostrar efeito: em CADA pedido v2a, o hash dos logits do prefill difere do do pedido 1 (v1) ou o cruzado L2 e > 0; senao o caminho do ea pode nao ter rodado
    h1 = pedidos[1].get("logits_prefill_hash")
    for i, (c, _) in enumerate(ROTEIRO, start=1):
        if c != "v2a":
            continue
        hi, l2 = pedidos[i].get("logits_prefill_hash"), num(pedidos[i]["cruzado_l2_max"])
        if not ((hi is not None and h1 is not None and hi != h1) or (l2 is not None and l2 > 0)):
            return f"SEM PROVA (caminho do ea nao mostrou efeito no pedido {i}: logits_prefill_hash igual ao do v1 e cruzado_l2_max = 0)", linhas
    med = {}
    for c in CHAVES:
        ms = [num(pedidos[i]["decode_mediana_ms"]) for i, (k, d) in enumerate(ROTEIRO, start=1) if k == c and d == 0]
        if len(ms) != 2 or None in ms:
            return "SEM PROVA (faltam as duas medidas de uma chave)", linhas
        media = sum(ms) / 2
        if abs(ms[0] - ms[1]) / media > DISP:
            return f"NAO DECIDE (as duas medidas de {c} diferem {abs(ms[0] - ms[1]) / media:.3f} da media; limite {DISP})", linhas + [f"  {c}: {ms[0]:.3f} e {ms[1]:.3f} ms"]
        med[c] = media
    v1_ids = [tuple(i2 for (p, _, i2, _) in sorted(ps[i])) for i, (k, _) in enumerate(ROTEIRO, start=1) if k == "v1"]
    if geral.get("v1_ids_iguais") != "true" or len(set(v1_ids)) != 1:
        return "NAO DECIDE (os pedidos v1 nao deram os mesmos ids entre si: a referencia nao e reprodutivel)", linhas
    ganho = med["v1"] / med["v2a"]
    linhas.append(f"  decode: v1 {med['v1']:.3f} ms/passo ({1000 / med['v1']:.2f} tok/s), v2a {med['v2a']:.3f} ms/passo ({1000 / med['v2a']:.2f} tok/s), ganho {ganho:.3f}x")
    if ganho >= X_GANHO:
        return f"SUCESSO (corretude ok; ganho de decode {ganho:.3f}x >= {X_GANHO})", linhas
    rot = "EMPATE" if EMPATE[0] <= ganho <= EMPATE[1] else ("PIOR" if ganho < EMPATE[0] else "ABAIXO DA META")
    return f"NAO MELHORA ({rot}: ganho de decode {ganho:.3f}x < {X_GANHO}; corretude ok)", linhas


def le_validade(texto):
    if texto is None:
        return None
    ls = [l.strip() for l in texto.splitlines()]
    if not ls or ls[0] != "G12-VALIDADE v1" or ls[-1] != "FIM-VALIDADE":
        return None
    kv = dict(l.split("=", 1) for l in ls[1:-1] if "=" in l)
    return kv if "estado" in kv else None


def decide_com_validade(resumo, passos, texto_validade, sha_resumo, sha_passos):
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
        return decide(resumo, passos)
    if v["veredito"] == "REPROVA":
        r, ls = decide(resumo, passos)
        return f"REPROVA (veredito do teste na janela: REPROVA, rc={v['rc']}; analise das tabelas: {r})", ls
    return f"SEM PROVA (janela {v['estado']}, rc={v['rc']}, veredito={v['veredito']}: nenhuma decisao)", []


def relatorio(resumo, passos, texto_validade, sha_resumo, sha_passos):
    v, linhas = decide_com_validade(resumo, passos, texto_validade, sha_resumo, sha_passos)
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
    ids_ref = list(range(100, 117))
    gap_ref = {}   # passo -> gap gravado pelo teste (padrao: gap largo)

    def sint(ms=None, divs=None, cruz=None, falhas=None, v1_ids="true", pico=7 * 1024 ** 3, lims=None, hashes=None):
        """ms = {pedido: ms por passo}; divs = {pedido: {passo: id, ...}} (o primeiro passo e o do primeiro desvio); cruz = {pedido: (l2, abs)}; falhas = {pedido: n}."""
        base = {1: 53.0, 2: 29.0, 3: 53.0, 4: 29.0, 5: 29.0, 6: 53.0}
        base.update(ms or {})
        res, pas = [], []
        for i, (c, d) in enumerate(ROTEIRO, start=1):
            ids = list(ids_ref)
            if divs and i in divs:
                for pp, vv in divs[i].items():
                    ids[pp] = vv
            l2, ab = (cruz or {}).get(i, (1e-7, 1e-6) if c == "v2a" else (0.0, 0.0))
            campos = {"decode_mediana_ms": f"{base[i]:.4f}", "ids_gerados": ",".join(map(str, ids)), "cruzado_l2_max": rust_e(l2), "cruzado_abs_max": rust_e(ab),
                      "falhas": str((falhas or {}).get(i, 0)), "div_passo": "-", "div_gap": "-", "logits_prefill_hash": (hashes or {}).get(i, "hv1")}
            if divs and i in divs:
                campos["div_passo"] = str(min(divs[i]))
                campos["div_gap"] = rust_e(gap_ref.get(min(divs[i]), 5.0))
            for k, v in campos.items():
                res.append({"pedido": str(i), "chave": c, "descartado": str(d), "campo": k, "valor": v})
            for p in range(17):
                pas.append({"pedido": str(i), "chave": c, "descartado": str(d), "passo": str(p), "ms": "n/d" if p == 0 else f"{base[i]:.4f}", "id": str(ids[p]), "margem": rust_e(5.0)})
        l = lims or (CRUZ_L2, CRUZ_ABS)
        for k, v in [("lim_cruzado_l2", l[0] if isinstance(l[0], str) else rust_e(l[0])), ("lim_cruzado_abs", l[1] if isinstance(l[1], str) else rust_e(l[1])), ("vram_teto_nominal", str(TETO_NOMINAL)), ("vram_pico_processo", str(pico)),
                     ("v1_ids_iguais", v1_ids)]:
            res.append({"pedido": "0", "chave": "geral", "descartado": "0", "campo": k, "valor": v})
        return res, pas
    def cl(**kw):
        return decide(*sint(**kw))[0]
    # SUCESSO e fronteira do ganho (v1 53,0 ms): 44,9 -> 1,1804 passa; 45,0 -> 1,1778 nao
    assert cl().startswith("SUCESSO"), cl()
    assert cl(ms={2: 44.9, 4: 44.9, 5: 44.9}).startswith("SUCESSO"), cl(ms={2: 44.9, 4: 44.9, 5: 44.9})
    assert cl(ms={2: 45.0, 4: 45.0, 5: 45.0}).startswith("NAO MELHORA"), cl(ms={2: 45.0, 4: 45.0, 5: 45.0})
    # empate e pior
    assert "EMPATE" in cl(ms={2: 53.0, 4: 53.0, 5: 53.0})
    assert "PIOR" in cl(ms={2: 60.0, 4: 60.0, 5: 60.0})
    # fronteira exata: 59,0 / 50,0 = 1,18 passa (>=); 59,0 / 50,01 nao
    assert cl(ms={3: 59.0, 6: 59.0, 4: 50.0, 5: 50.0}).startswith("SUCESSO"), cl(ms={3: 59.0, 6: 59.0, 4: 50.0, 5: 50.0})
    assert cl(ms={3: 59.0, 6: 59.0, 4: 50.01, 5: 50.01}).startswith("NAO MELHORA")
    # efeito do ea (CRITERIO secao 3): v2a com hash igual ao do v1 e cruzado 0 em qualquer pedido v2a = SEM PROVA; hash diferente OU cruzado > 0 basta
    zero = (0.0, 0.0)
    assert cl(cruz={2: zero, 4: zero, 5: zero}).startswith("SEM PROVA"), cl(cruz={2: zero, 4: zero, 5: zero})
    assert cl(cruz={5: zero}).startswith("SEM PROVA")
    assert cl(cruz={2: zero, 4: zero, 5: zero}, hashes={2: "hv2", 4: "hv2", 5: "hv2"}).startswith("SUCESSO")
    assert cl(cruz={2: zero, 4: zero, 5: zero}, hashes={2: "hv2", 4: "hv2"}).startswith("SEM PROVA")
    assert cl(hashes={2: "hv1", 4: "hv1", 5: "hv1"}).startswith("SUCESSO")   # cruzado > 0 basta
    assert cl(cruz={2: zero, 4: zero, 5: zero}, pico=13 * 1024 ** 3).startswith("REPROVA")   # VRAM reprova antes do efeito
    # mediana ausente: SEM PROVA (e nao NAO DECIDE)
    r, p = sint(); r = [x for x in r if not (x["pedido"] == "3" and x["campo"] == "decode_mediana_ms")]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(valor="n/d") for x in r if x["pedido"] == "3" and x["campo"] == "decode_mediana_ms"]; assert decide(r, p)[0].startswith("SEM PROVA")
    # CLI: tabelas ausentes ou ilegiveis = SEM PROVA, sem traceback
    import tempfile, io, contextlib
    with tempfile.TemporaryDirectory() as td:
        def cli(pref):
            b = io.StringIO()
            with contextlib.redirect_stdout(b):
                rc = executa(pref)
            return rc, b.getvalue()
        pref = os.path.join(td, "g12")
        rc, o = cli(pref); assert rc == 0 and o.startswith("DECISAO: SEM PROVA"), o
        open(pref + ".resumo.tsv", "w").write("pedido\tchave\tdescartado\tcampo\tvalor\n")
        rc, o = cli(pref); assert rc == 0 and o.startswith("DECISAO: SEM PROVA"), o
        open(pref + ".passos.tsv", "w").write("lixo\n")
        rc, o = cli(pref); assert o.startswith("DECISAO: SEM PROVA"), o
        os.remove(pref + ".passos.tsv"); os.mkdir(pref + ".passos.tsv")   # erro de leitura (diretorio no lugar do arquivo)
        rc, o = cli(pref); assert o.startswith("DECISAO: SEM PROVA"), o
    # descartados nao entram na decisao
    assert cl(ms={1: 400.0, 2: 400.0}).startswith("SUCESSO")
    # dispersao entre as duas medidas da mesma chave: 5,0% passa (51,75 e 54,25 de media 53), 5,7% nao
    assert cl(ms={3: 51.75, 6: 54.25}).startswith("SUCESSO"), cl(ms={3: 51.75, 6: 54.25})
    assert cl(ms={3: 51.0, 6: 54.0}).startswith("NAO DECIDE")
    assert cl(ms={4: 26.0, 5: 29.0}).startswith("NAO DECIDE")
    # v1 nao reprodutivel entre si: NAO DECIDE
    assert cl(v1_ids="false").startswith("NAO DECIDE")
    # corretude: logits cruzados no limite passam, acima reprovam (L2, abs), em qualquer pedido v2a
    assert cl(cruz={2: (CRUZ_L2, CRUZ_ABS)}).startswith("SUCESSO")
    assert cl(cruz={4: (CRUZ_L2 * 1.01, 1e-6)}).startswith("REPROVA")
    assert cl(cruz={5: (1e-7, CRUZ_ABS * 1.01)}).startswith("REPROVA")
    assert cl(cruz={2: (1e-7, 1e-6)}, falhas={3: 1}).startswith("REPROVA")      # falha contra o dump em v1 tambem reprova
    # ids (C3): o primeiro desvio so vale em passo livre com gap <= 2 x CRUZ_ABS (no limite exato passa, 1% acima reprova); passo forcado nunca
    assert cl(divs={4: {3: 999}}).startswith("REPROVA")
    assert cl(divs={4: {9: 999}}).startswith("REPROVA")                       # gap largo (5,0)
    gap_ref[9] = 2 * CRUZ_ABS
    assert cl(divs={4: {9: 999}}).startswith("SUCESSO"), cl(divs={4: {9: 999}})
    gap_ref[9] = 2 * CRUZ_ABS * 1.01
    assert cl(divs={4: {9: 999}}).startswith("REPROVA")
    gap_ref[9] = 2 * CRUZ_ABS
    gap_ref[3] = 0.0
    assert cl(divs={4: {3: 999}}).startswith("REPROVA"), "passo forcado nunca e empate"
    # duas divergencias no mesmo pedido: so o primeiro desvio conta (o sufixo e ignorado), nos dois sentidos
    gap_ref[10] = 5.0
    assert cl(divs={4: {9: 999, 10: 998}}).startswith("SUCESSO"), cl(divs={4: {9: 999, 10: 998}})   # 1o empate valido, 2o ignorado
    gap_ref[9], gap_ref[10] = 5.0, 0.0
    assert cl(divs={4: {9: 999, 10: 998}}).startswith("REPROVA")                                      # 1o invalido, 2o empate
    gap_ref.clear()
    # o desvio registrado pelo teste tem de ser o que as tabelas mostram
    r_, p_ = sint(divs={4: {9: 999}}); [x.update(valor="12") for x in r_ if x["pedido"] == "4" and x["campo"] == "div_passo"]
    assert decide(r_, p_)[0].startswith("REPROVA")
    r_, p_ = sint(); [x.update(valor="1e-9") for x in r_ if x["pedido"] == "4" and x["campo"] == "div_gap"]
    assert decide(r_, p_)[0].startswith("REPROVA")                                                    # gap registrado sem desvio
    # ids do v1 diferentes entre si, mesmo com a bandeira verdadeira: NAO DECIDE (recalculado das tabelas)
    assert cl(divs={6: {9: 999}}).startswith("NAO DECIDE")
    # formato do Rust: a linha exata passa; o formato antigo de 6 casas e SEM PROVA (contrato produtor/consumidor)
    assert cl(lims=("2e-6", "2.8371810914e-5")).startswith("SUCESSO")
    assert cl(lims=("2e-6", "2.837181e-5")).startswith("SEM PROVA")
    assert cl(lims=("2.000000e-6", "2.8371810914e-5")).startswith("SUCESSO")                          # mesmo valor, outra grafia
    # VRAM acima do teto de 12 GiB reprova
    assert cl(pico=TETO_NOMINAL + 1).startswith("REPROVA")
    # limites do teste diferentes dos congelados, roteiro trocado, passos incompletos, mediana inconsistente: SEM PROVA
    assert cl(lims=(CRUZ_L2 * 2, CRUZ_ABS)).startswith("SEM PROVA")
    r, p = sint(); p = [x for x in p if not (x["pedido"] == "3" and x["passo"] == "7")]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); r = [x for x in r if x["pedido"] != "6"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); r[0]["chave"] = "v2a"; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(ms="99.0") for x in p if x["pedido"] == "3" and x["passo"] != "0"]; assert decide(r, p)[0].startswith("SEM PROVA")
    r, p = sint(); [x.update(id="1") for x in p if x["pedido"] == "3" and x["passo"] == "4"]; assert decide(r, p)[0].startswith("SEM PROVA")
    # validade da janela: so a valida e coerente decide; REPROVA do teste vira REPROVA; o resto e SEM PROVA
    r, p = sint()
    okv = "G12-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n"
    assert decide_com_validade(r, p, okv, "a", "b")[0].startswith("SUCESSO")
    assert decide_com_validade(r, p, okv, "x", "b")[0].startswith("SEM PROVA")
    assert decide_com_validade(r, p, okv, "a", "x")[0].startswith("SEM PROVA")
    rep = "G12-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=REPROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n"
    assert decide_com_validade(r, p, rep, "a", "b")[0].startswith("REPROVA")
    ruins = ["G12-VALIDADE v1\nestado=INVALIDA\nrc=3\nveredito=SEM PROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "G12-VALIDADE v1\nestado=INVALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "G12-VALIDADE v1\nestado=VALIDA\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "G12-VALIDADE v1\nestado=VALIDA\nrc=0\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "G12-VALIDADE v1\nestado=VALIDA\nrc=4\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "G12-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=SEM PROVA\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n",
             "G12-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\nFIM-VALIDADE\n",
             "G12-VALIDADE v1\nestado=VALIDA\nrc=0\n", "", None, "G8-VALIDADE v1\nestado=VALIDA\nrc=0\nveredito=VALIDO\nresumo_sha256=a\npassos_sha256=b\nFIM-VALIDADE\n"]
    for t in ruins:
        assert decide_com_validade(r, p, t, "a", "b")[0].startswith("SEM PROVA"), t
    print("autoteste ok")


def executa(pref):
    """CLI: le as duas tabelas (e a validade ao lado), calcula os hashes e imprime a decisao. Tabela ausente ou ilegivel (inclusive na hora do hash) = SEM PROVA, sem traceback."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(pref)), "validade-g12.txt")) as f:
            val = f.read()
    except OSError:
        val = None
    try:
        hs = []
        for suf in (".resumo.tsv", ".passos.tsv"):
            with open(pref + suf, "rb") as f:
                hs.append(hashlib.sha256(f.read()).hexdigest())
        resumo = le_tsv(pref + ".resumo.tsv", ["pedido", "chave", "descartado", "campo", "valor"])
        passos = le_tsv(pref + ".passos.tsv", ["pedido", "chave", "descartado", "passo", "ms", "id", "margem"])
    except (ValueError, OSError) as e:
        print("DECISAO: SEM PROVA (tabela ausente ou ilegivel:", e, ")")
        return 0
    relatorio(resumo, passos, val, hs[0], hs[1])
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
