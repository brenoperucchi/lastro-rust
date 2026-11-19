#!/usr/bin/env python3
"""Analisador da G16, JANELA 1 (microbench de lancamento, encadeamento e grafo CUDA). Criterio: CRITERIO.md ao lado (congelado por sha256 ANTES dos dados).
Uso: analisa-g16.py analisar <pasta-de-saida-da-janela>   |   analisa-g16.py autoteste
Falha fechada: qualquer excecao, arquivo faltando, formato fora do esperado ou validade diferente do exato vira SEM PROVA (rc 3), nunca uma decisao.
Todas as constantes abaixo repetem o CRITERIO.md; o autoteste (e os mutantes) as sabotam."""
import csv
import hashlib
import math
import os
import re
import subprocess
import sys

# --- constantes do CRITERIO.md ---
PASSO_REF_MS = 14.69
G_MIN = 1.91            # F_MIN 13,04% x 14,69 ms
G_FRACASSO = 0.95
MARGEM = 1.5
DISP = 0.05
H2_MARGINAL_MIN = 0.44
REALIZAVEL = 0.5
REPS = 9
DESCARTE = 1
CAMADAS, CAMADAS_GDN, CAMADAS_ATN = 40, 30, 10
SMS = 170
EPS = 1e-9
ESTAGIOS = ("isolados", "gdn", "cauda", "token")
CENAS = {
    "isolados": ("alfabeta", "norma", "roteador", "porta", "shared", "experts", "gdn_proj"),
    "gdn": ("gdn",), "cauda": ("cauda",), "token": ("token",),
}
N_UNID = {"alfabeta": 64, "norma": 64, "roteador": 64, "porta": 64, "shared": 64, "experts": 64, "gdn_proj": 64, "gdn": 30, "cauda": 40, "token": 16}
KERN_S1_GDN, COP_S1_GDN, KERN_S2, KERN_S3, KERN_A1, COP_A1, COP_TAB = 11, 5, 2, 11, 12, 6, 1
KERN_TOKEN = CAMADAS_GDN * (KERN_S1_GDN + KERN_S2 + KERN_S3) + CAMADAS_ATN * (KERN_A1 + KERN_S2 + KERN_S3)
COP_TOKEN = CAMADAS_GDN * (COP_S1_GDN + COP_TAB) + CAMADAS_ATN * (COP_A1 + COP_TAB)
KERN = {"alfabeta": 2, "norma": 1, "roteador": 1, "porta": 1, "shared": 6, "experts": 4, "gdn_proj": 5, "gdn": KERN_S1_GDN, "cauda": KERN_S3, "token": KERN_TOKEN}
COP = {"alfabeta": 0, "norma": 0, "roteador": 0, "porta": 0, "shared": 0, "experts": COP_TAB, "gdn_proj": 0, "gdn": COP_S1_GDN, "cauda": COP_TAB, "token": COP_TOKEN}
# modo G: (kernels diretos, copias diretas, replays) por unidade
G_CONT = {"gdn": (0, 0, 1), "cauda": (0, COP_TAB, 1), "token": (CAMADAS_ATN * KERN_A1, CAMADAS * COP_TAB + CAMADAS_ATN * COP_A1, 3 * CAMADAS_GDN + 2 * CAMADAS_ATN)}
GRAFO_CENAS = ("gdn", "cauda", "token")
# nos gravados no primeiro grafo de cada segmento (S1 kernels, S1 copias, S2 kernels, S3 kernels) e segmentos por estagio
NOS = {"gdn": (KERN_S1_GDN, COP_S1_GDN, 0, 0), "cauda": (0, 0, 0, KERN_S3), "token": (KERN_S1_GDN, COP_S1_GDN, KERN_S2, KERN_S3)}
SEGS = {"gdn": 1, "cauda": 1, "token": 3}
CABECALHO_TSV = "cenario\tmodo\trep\tdescartado\tordem\tn_unid\ttempo_ms\tus_unid\tevento_ms"
CHAVES_VALIDADE = ["estado", "rc", "chaves_ambiente", "veredito_isolados", "veredito_gdn", "veredito_cauda", "veredito_token"] + \
    [("%s_%s_sha256" % (e, t)) for e in ESTAGIOS for t in ("tsv", "resumo")]


class ErroAnalise(Exception):
    pass


def falha(msg):
    raise ErroAnalise(msg)


def sha_arquivo(c):
    with open(c, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def mediana(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def dispersao(v):
    n = len(v)
    if n < 2:
        return 0.0
    m = sum(v) / n
    if m == 0:
        return float("nan")
    return math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) / m


def perto(a, b, rel=1e-3, abs_=1e-3):
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def positivo(x):
    return x is not None and math.isfinite(x) and x > 0


def num(s):
    try:
        x = float(s)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# --- leitura ---
def le_validade(pasta):
    cam = os.path.join(pasta, "validade-g16.txt")
    if not os.path.isfile(cam):
        falha("validade-g16.txt ausente (a janela nao terminou)")
    linhas = open(cam, encoding="utf-8").read().split("\n")
    if linhas and linhas[-1] == "":
        linhas.pop()
    if len(linhas) < 3 or linhas[0] != "G16-VALIDADE v1" or linhas[-1] != "FIM-VALIDADE":
        falha("validade: cabecalho ou FIM-VALIDADE fora do formato")
    kv = {}
    ordem = []
    for l in linhas[1:-1]:
        if "=" not in l:
            falha("validade: linha sem '=': %r" % l)
        k, v = l.split("=", 1)
        if k in kv:
            falha("validade: chave repetida %s" % k)
        kv[k] = v
        ordem.append(k)
    if ordem != CHAVES_VALIDADE:
        falha("validade: conjunto/ordem de chaves diferente do exato (faltam %s; sobram %s)" % (sorted(set(CHAVES_VALIDADE) - set(ordem)), sorted(set(ordem) - set(CHAVES_VALIDADE))))
    if kv["estado"] != "VALIDA":
        falha("validade: estado=%s (a janela nao foi valida)" % kv["estado"])
    if kv["rc"] != "0":
        falha("validade: rc=%s" % kv["rc"])
    if kv["chaves_ambiente"] != "limpo":
        falha("validade: chaves_ambiente=%s" % kv["chaves_ambiente"])
    for e in ESTAGIOS:
        if kv["veredito_" + e] != "VALIDO":
            falha("validade: veredito_%s=%s" % (e, kv["veredito_" + e]))
        for t in ("tsv", "resumo"):
            if not re.fullmatch(r"[0-9a-f]{64}", kv["%s_%s_sha256" % (e, t)]):
                falha("validade: hash de %s.%s invalido" % (e, t))
    return kv


def le_resumo(cam):
    with open(cam, encoding="utf-8", newline="") as f:
        linhas = f.read().split("\n")
    if linhas and linhas[-1] == "":
        linhas.pop()
    if not linhas or linhas[0] != "forma\tchave\tvalor":
        falha("resumo %s: cabecalho fora do formato" % os.path.basename(cam))
    d = {}
    for l in linhas[1:]:
        c = l.split("\t")
        if len(c) != 3:
            falha("resumo %s: linha com %d colunas" % (os.path.basename(cam), len(c)))
        k = (c[0], c[1])
        if k in d:
            falha("resumo %s: chave repetida %s/%s" % (os.path.basename(cam), c[0], c[1]))
        d[k] = c[2]
    return d


def le_tsv(cam):
    with open(cam, encoding="utf-8", newline="") as f:
        linhas = f.read().split("\n")
    if linhas and linhas[-1] == "":
        linhas.pop()
    if not linhas or linhas[0] != CABECALHO_TSV:
        falha("tsv %s: cabecalho fora do formato" % os.path.basename(cam))
    out = []
    for l in linhas[1:]:
        c = l.split("\t")
        if len(c) != 9:
            falha("tsv %s: linha com %d colunas" % (os.path.basename(cam), len(c)))
        try:
            out.append({"cenario": c[0], "modo": c[1], "rep": int(c[2]), "desc": int(c[3]), "ordem": int(c[4]), "n": int(c[5]),
                        "tempo": num(c[6]), "us": num(c[7]), "ev": c[8]})
        except ValueError:
            falha("tsv %s: numero ilegivel em %r" % (os.path.basename(cam), l))
    return out


def inteiro(r, forma, chave):
    v = r.get((forma, chave))
    x = num(v)
    if x is None or x != int(x):
        falha("resumo: %s/%s ausente ou nao inteiro (%r)" % (forma, chave, v))
    return int(x)


def real(r, forma, chave):
    x = num(r.get((forma, chave)))
    if x is None:
        falha("resumo: %s/%s ausente ou nao numerico" % (forma, chave))
    return x


def valida_estagio(est, pasta, kv):
    ctsv, cres = os.path.join(pasta, est + ".tsv"), os.path.join(pasta, est + ".resumo.tsv")
    for c, t in ((ctsv, "tsv"), (cres, "resumo")):
        if not os.path.isfile(c):
            falha("%s.%s ausente" % (est, t))
        if kv["%s_%s_sha256" % (est, t)] != sha_arquivo(c):
            falha("%s.%s: sha256 nao confere com a validade (tabela alterada depois da janela)" % (est, t))
    r, linhas = le_resumo(cres), le_tsv(ctsv)
    nome = r.get(("_placa", "nome"), "")
    if "RTX 5090" not in nome:
        falha("%s: placa %r nao e a RTX 5090" % (est, nome))
    if inteiro(r, "_placa", "sms") != SMS:
        falha("%s: SMs diferente de %d" % (est, SMS))
    if inteiro(r, "_placa", "reps") != REPS or inteiro(r, "_placa", "descarte") != DESCARTE:
        falha("%s: reps/descarte diferentes de %d/%d" % (est, REPS, DESCARTE))
    if r.get(("_placa", "estagio")) != est:
        falha("%s: o resumo e de outro estagio (%r)" % (est, r.get(("_placa", "estagio"))))
    if inteiro(r, "_geral", "estagio_concluido") != 1:
        falha("%s: estagio nao concluido" % est)
    n_conj = inteiro(r, "_plano", "conjuntos_de_pesos")
    if not 8 <= n_conj <= 16:
        falha("%s: conjuntos_de_pesos %d fora de 8..16" % (est, n_conj))
    # grafo
    tem_grafo = any(c in GRAFO_CENAS for c in CENAS[est])
    grafo = False
    if tem_grafo:
        disp = inteiro(r, "grafo", "disponivel")
        if disp not in (0, 1):
            falha("%s: grafo/disponivel = %d" % (est, disp))
        if disp == 1:
            for i, k in enumerate(("nos_s1_kernels", "nos_s1_copias", "nos_s2_kernels", "nos_s3_kernels")):
                if inteiro(r, "grafo", k) != NOS[est][i]:
                    falha("%s: grafo/%s = %d, esperado %d" % (est, k, inteiro(r, "grafo", k), NOS[est][i]))
            if inteiro(r, "grafo", "grafos_capturados") != SEGS[est] * n_conj:
                falha("%s: grafos_capturados %d, esperado %d" % (est, inteiro(r, "grafo", "grafos_capturados"), SEGS[est] * n_conj))
            grafo = True
        elif not r.get(("grafo", "motivo")):
            falha("%s: grafo indisponivel sem motivo registrado" % est)
    elif ("grafo", "disponivel") in r:
        falha("%s: estagio sem grafo registrou grafo/disponivel" % est)
    dados = {"grafo": grafo, "n_conj": n_conj, "cenas": {}, "motivo_grafo": r.get(("grafo", "motivo"))}
    for cena in CENAS[est]:
        n = N_UNID[cena]
        falha_replay = ("%s" % cena, "grafo_falha_no_replay") in r
        usa_g = cena in GRAFO_CENAS and grafo
        if usa_g and falha_replay:
            dados["motivo_grafo"] = r[(cena, "grafo_falha_no_replay")]
        modos_ordem = ["b", "a", "g"] if usa_g else ["b", "a"]
        modos = [m for m in modos_ordem if not (m == "g" and falha_replay)]
        if inteiro(r, cena, "n_unid") != n:
            falha("%s/%s: n_unid %d, esperado %d" % (est, cena, inteiro(r, cena, "n_unid"), n))
        if inteiro(r, cena, "kernels_por_unid_esperado") != KERN[cena] or inteiro(r, cena, "copias_por_unid_esperado") != COP[cena]:
            falha("%s/%s: contagens esperadas do microbench diferem do criterio" % (est, cena))
        # contadores efetivos
        for m in modos:
            if m == "g":
                ek, ec, er = G_CONT[cena]
                if real(r, cena, "replays_por_unid_g") != er:
                    falha("%s/%s: replays por unidade %s, esperado %d" % (est, cena, r[(cena, "replays_por_unid_g")], er))
            else:
                ek, ec = KERN[cena], COP[cena]
            if real(r, cena, "kernels_diretos_por_unid_" + m) != ek:
                falha("%s/%s modo %s: kernels diretos por unidade %s, esperado %d (caminho nao mostrou efeito)" % (est, cena, m, r[(cena, "kernels_diretos_por_unid_" + m)], ek))
            if real(r, cena, "copias_diretas_por_unid_" + m) != ec:
                falha("%s/%s modo %s: copias diretas por unidade %s, esperado %d" % (est, cena, m, r[(cena, "copias_diretas_por_unid_" + m)], ec))
        if inteiro(r, cena, "observacao_floats") < 1:
            falha("%s/%s: sem observacao de saida" % (est, cena))
        # equivalencia
        igual = {}
        for m in ("a", "g"):
            k = "igual_b_" + m
            if (cena, k) in r:
                v = inteiro(r, cena, k)
                p = inteiro(r, cena, "pos_diferentes_b_" + m)
                if v not in (0, 1) or (v == 1) != (p == 0):
                    falha("%s/%s: igual_b_%s e pos_diferentes_b_%s incoerentes" % (est, cena, m, m))
                igual[m] = v == 1
        if "a" not in igual:
            falha("%s/%s: sem igual_b_a" % (est, cena))
        if usa_g and not falha_replay and "g" not in igual:
            falha("%s/%s: sem igual_b_g" % (est, cena))
        if est == "isolados" and not igual["a"]:
            falha("%s/%s: saida do modo a difere do modo b (isolado: conjunto invalido)" % (est, cena))
        # linhas do tsv
        for x in linhas:
            if x["modo"] not in (("b", "a", "g") if x["cenario"] in GRAFO_CENAS else ("b", "a")):
                falha("%s: linha com modo %r fora do conjunto permitido do cenario %r" % (est, x["modo"], x["cenario"]))
        por_modo = {m: sorted([x for x in linhas if x["cenario"] == cena and x["modo"] == m], key=lambda x: x["rep"]) for m in ("b", "a", "g")}
        for x in linhas:
            if x["cenario"] not in CENAS[est]:
                falha("%s: linha de cenario %r que nao e do estagio" % (est, x["cenario"]))
        if por_modo["g"] and "g" not in modos:
            falha("%s/%s: linhas do modo g sem grafo disponivel" % (est, cena))
        medidas = {}
        for m in modos:
            ls = por_modo[m]
            if [x["rep"] for x in ls] != list(range(REPS + DESCARTE)):
                falha("%s/%s modo %s: repeticoes %s, esperado 0..%d" % (est, cena, m, [x["rep"] for x in ls], REPS + DESCARTE - 1))
            for x in ls:
                if x["desc"] != (1 if x["rep"] < DESCARTE else 0):
                    falha("%s/%s modo %s rep %d: descartado=%d fora da regra" % (est, cena, m, x["rep"], x["desc"]))
                if x["n"] != n:
                    falha("%s/%s modo %s rep %d: n_unid %d" % (est, cena, m, x["rep"], x["n"]))
                if not positivo(x["tempo"]) or not positivo(x["us"]):
                    falha("%s/%s modo %s rep %d: tempo ausente, nao finito ou nao positivo" % (est, cena, m, x["rep"]))
                if not perto(x["us"], x["tempo"] * 1000.0 / n):
                    falha("%s/%s modo %s rep %d: us_unid nao e tempo_ms x 1000 / n_unid" % (est, cena, m, x["rep"]))
                no = len(modos_ordem)
                if modos_ordem[(x["ordem"] + x["rep"]) % no] != m:
                    falha("%s/%s modo %s rep %d: ordem %d nao e a rotacao entrelacada declarada" % (est, cena, m, x["rep"], x["ordem"]))
                if m == "b":
                    if x["ev"] != "NA":
                        falha("%s/%s modo b rep %d: evento deveria ser NA" % (est, cena, x["rep"]))
                elif not positivo(num(x["ev"])):
                    falha("%s/%s modo %s rep %d: evento ausente ou invalido" % (est, cena, m, x["rep"]))
            if inteiro(r, cena, m + "_reps_medidas") != REPS:
                falha("%s/%s modo %s: reps_medidas diferente de %d" % (est, cena, m, REPS))
            us = [x["us"] for x in ls if x["rep"] >= DESCARTE]
            med, dis = mediana(us), dispersao(us)
            if not perto(real(r, cena, m + "_us_unid_mediana"), med):
                falha("%s/%s modo %s: mediana do resumo difere da recomputada do TSV" % (est, cena, m))
            if abs(real(r, cena, m + "_dispersao") - dis) > 2e-4:
                falha("%s/%s modo %s: dispersao do resumo difere da recomputada do TSV" % (est, cena, m))
            if not perto(real(r, cena, m + "_us_unid_min"), min(us)) or not perto(real(r, cena, m + "_us_unid_max"), max(us)):
                falha("%s/%s modo %s: minimo/maximo do resumo diferem do TSV" % (est, cena, m))
            medidas[m] = {"med": med, "disp": dis}
        dados["cenas"][cena] = {"modos": medidas, "igual": igual}
        if usa_g and falha_replay:
            dados["grafo"] = False
    return dados


# --- decisao ---
def classe_ganho(g, disp):
    if disp is None or not math.isfinite(disp) or disp > DISP + EPS:
        return "SEM PROVA"
    if g >= G_MIN - EPS:
        return "SUCESSO"
    if g < G_FRACASSO - EPS:
        return "FRACASSO"
    return "MARGINAL"


def h4_estimativa(iso):
    return REALIZAVEL * (CAMADAS * iso["experts"] + CAMADAS_GDN * iso["gdn_proj"] + CAMADAS * iso["shared"]) / 1000.0


def avalia(tok, igual, grafo_ok, iso_a):
    """tok: {modo: (mediana us por token, dispersao)}; igual: {'a': bool, 'g': bool|None}; iso_a: {cenario: mediana A (us/unid)}.
    Devolve (frentes, veredito, texto)."""
    tb, ta = tok["b"][0] / 1000.0, tok["a"][0] / 1000.0
    f = {}
    d1 = max(tok["b"][1], tok["a"][1])
    g1 = tb - ta
    if not igual["a"]:
        f["H1"] = ("REPROVA", g1, "saida do modo a difere do ref (B)")
    else:
        f["H1"] = (classe_ganho(g1, d1), g1, "dispersao %.4f" % d1)
    if not grafo_ok or "g" not in tok:
        f["H2"] = ("SEM PROVA", None, "grafo-indisponivel")
    else:
        tg = tok["g"][0] / 1000.0
        g2 = tb - tg
        d2 = max(tok["b"][1], tok["a"][1], tok["g"][1])
        marg = ta - tg
        if not igual.get("g"):
            f["H2"] = ("REPROVA", g2, "saida do modo g difere do ref (B)")
        elif not (marg > H2_MARGINAL_MIN + EPS):
            c = classe_ganho(g2, d2)
            f["H2"] = ("SEM PROVA" if c == "SEM PROVA" else "NAO PAGA SOBRE H1", g2, "margem sobre H1 %.4f ms <= %.2f ms" % (marg, H2_MARGINAL_MIN))
        else:
            f["H2"] = (classe_ganho(g2, d2), g2, "dispersao %.4f, margem sobre H1 %.4f ms" % (d2, marg))
    h4 = h4_estimativa(iso_a)
    if f["H1"][0] in ("SEM PROVA", "REPROVA"):
        return f, "SEM PROVA", "H1 (a base, modos B e A) esta %s: %s; nao ha decisao" % (f["H1"][0], f["H1"][2])
    cont = {k: v[1] for k, v in f.items() if v[0] == "SUCESSO"}
    if not cont:
        return f, "NENHUMA CONTENDE", "nenhuma de H1 e H2 passa %.2f ms (H4, so relato e nao medida: %.2f ms): combinar H1+H3 ou parar" % (G_MIN, h4)
    lider = max(sorted(cont), key=lambda k: cont[k])
    if all(lider == k or cont[lider] >= MARGEM * cont[k] - EPS for k in cont):
        return f, lider, "%s vence (g %.3f ms)" % (lider, cont[lider])
    return f, "SEM ORDEM", "as frentes %s contendem sem uma ser %.1fx a outra: vai ao coordenador com os numeros" % (sorted(cont), MARGEM)


def analisa(pasta):
    kv = le_validade(pasta)
    dados = {e: valida_estagio(e, pasta, kv) for e in ESTAGIOS}
    grafo_ok = all(dados[e]["grafo"] for e in ("gdn", "cauda", "token"))
    motivo = next((dados[e]["motivo_grafo"] for e in ("gdn", "cauda", "token") if dados[e]["motivo_grafo"]), None)
    tok_c = dados["token"]["cenas"]["token"]
    tok = {m: (v["med"], v["disp"]) for m, v in tok_c["modos"].items()}
    igual = {"a": tok_c["igual"]["a"], "g": tok_c["igual"].get("g")}
    for e in ("gdn", "cauda"):
        c = dados[e]["cenas"][e]
        if not c["igual"]["a"]:
            igual["a"] = False
        if grafo_ok and not c["igual"].get("g"):
            igual["g"] = False
    iso_a = {c: dados["isolados"]["cenas"][c]["modos"]["a"]["med"] for c in ("experts", "gdn_proj", "shared")}
    f, ver, txt = avalia(tok, igual, grafo_ok and "g" in tok, iso_a)
    out = ["G16 JANELA 1: analise (microbench; teto da integracao, nao previsao)"]
    out.append("grafo: %s" % ("disponivel" if grafo_ok else "grafo-indisponivel (%s)" % motivo))
    for e in ESTAGIOS:
        for cena, c in dados[e]["cenas"].items():
            lin = ["%s" % cena] + ["%s=%.2f us/unid (disp %.3f)" % (m, v["med"], v["disp"]) for m, v in c["modos"].items()]
            lin.append("igual ao ref: " + ", ".join("%s=%s" % (m, "sim" if x else "NAO") for m, x in sorted(c["igual"].items())))
            out.append("  " + "; ".join(lin))
    tb = tok["b"][0] / 1000.0
    out.append("token: B %.3f ms, A %.3f ms%s; B/passo de referencia %.3f" % (tb, tok["a"][0] / 1000.0, (", G %.3f ms" % (tok["g"][0] / 1000.0)) if "g" in tok else "", tb / PASSO_REF_MS))
    for e, n in (("gdn", CAMADAS_GDN), ("cauda", CAMADAS)):
        m = dados[e]["cenas"][e]["modos"]
        out.append("  %s por token (x%d): ganho H1 %.3f ms%s" % (e, n, (m["b"]["med"] - m["a"]["med"]) * n / 1000.0, (", ganho H2 %.3f ms" % ((m["b"]["med"] - m["g"]["med"]) * n / 1000.0)) if "g" in m else ""))
    for k in ("H1", "H2"):
        c, g, why = f[k]
        out.append("%s: %s%s (%s)" % (k, c, "" if g is None else ", ganho %.3f ms" % g, why))
    out.append("H3: fora do escopo da unidade")
    out.append("H4 (estimativa, nao medida): %.3f ms" % h4_estimativa(iso_a))
    out.append("VEREDITO: %s (%s)" % (ver, txt))
    return ver, "\n".join(out)


def main_analisar(pasta):
    try:
        ver, rel = analisa(pasta)
    except ErroAnalise as e:
        print("SEM PROVA: %s" % e)
        return 3
    except Exception as e:  # falha fechada: nada vira numero
        print("SEM PROVA: erro inesperado na analise (%s: %s)" % (type(e).__name__, e))
        return 3
    print(rel)
    return 3 if ver == "SEM PROVA" else 0


# --- autoteste ---
def autoteste():
    import tempfile
    aqui = os.path.dirname(os.path.abspath(__file__))
    base = tempfile.mkdtemp(prefix="g16-auto-")
    if base.startswith(("/tmp/", "/dev/shm/")) and not os.environ.get("G16_PERMITE_TMP"):
        print("RECUSADO: o autoteste nao trabalha em /tmp (RAM); defina TMPDIR (ex.: via qual-runs/roda-autoteste.sh)", file=sys.stderr)
        os.rmdir(base)
        return 2

    def apaga(d):  # so a pasta que o mkdtemp acabou de criar (nome g16-auto-*); sem rm recursivo de shell
        if not os.path.basename(d).startswith("g16-auto-"):
            return
        for raiz, pastas, arqs in os.walk(d, topdown=False):
            for a in arqs:
                os.remove(os.path.join(raiz, a))
            for q in pastas:
                os.rmdir(os.path.join(raiz, q))
        os.rmdir(d)
    n_ok = [0]

    def ok(c, m):
        assert c, "FALHA: " + m
        n_ok[0] += 1

    def decide(tb, ta, tg, db=0.01, da=0.01, dg=0.01, ia=True, ig=True, h4=None):
        tok = {"b": (tb, db), "a": (ta, da)}
        if tg is not None:
            tok["g"] = (tg, dg)
        iso = {"experts": 44.0, "gdn_proj": 60.0, "shared": 25.0} if h4 is None else h4
        return avalia(tok, {"a": ia, "g": ig if tg is not None else None}, tg is not None, iso)

    try:
        # constantes (sabotagem de qualquer uma delas tem de aparecer aqui)
        ok((PASSO_REF_MS, G_MIN, G_FRACASSO, MARGEM, DISP, H2_MARGINAL_MIN, REALIZAVEL, REPS, DESCARTE, SMS) == (14.69, 1.91, 0.95, 1.5, 0.05, 0.44, 0.5, 9, 1, 170), "constantes do criterio")
        ok((CAMADAS, CAMADAS_GDN, CAMADAS_ATN, KERN_TOKEN, COP_TOKEN) == (40, 30, 10, 970, 250), "camadas e contagens do token")
        ok(G_CONT["token"] == (120, 100, 110) and NOS["token"] == (11, 5, 2, 11), "contadores do modo G")
        ok(KERN == {"alfabeta": 2, "norma": 1, "roteador": 1, "porta": 1, "shared": 6, "experts": 4, "gdn_proj": 5, "gdn": 11, "cauda": 11, "token": 970}, "tabela de kernels por cenario")
        ok(COP == {"alfabeta": 0, "norma": 0, "roteador": 0, "porta": 0, "shared": 0, "experts": 1, "gdn_proj": 0, "gdn": 5, "cauda": 1, "token": 250}, "tabela de copias por cenario")
        ok(N_UNID == {"alfabeta": 64, "norma": 64, "roteador": 64, "porta": 64, "shared": 64, "experts": 64, "gdn_proj": 64, "gdn": 30, "cauda": 40, "token": 16}, "tabela de unidades por cenario")
        ok(G_CONT["gdn"] == (0, 0, 1) and G_CONT["cauda"] == (0, 1, 1) and NOS["gdn"] == (11, 5, 0, 0) and NOS["cauda"] == (0, 0, 0, 11) and SEGS == {"gdn": 1, "cauda": 1, "token": 3}, "contadores de gdn e cauda no modo G")
        # decisao: limiares
        f, v, _ = decide(10000, 8000, 7000)           # H1 2,000; H2 3,000 e margem 1,0: 3,0 >= 1,5 x 2,0 -> H2
        ok(f["H1"][0] == "SUCESSO" and f["H2"][0] == "SUCESSO" and v == "H2", "H2 vence na margem exata de 1,5x: %s %s" % (f, v))
        f, v, _ = decide(10000, 7900, 7000)           # H1 2,1; H2 3,0: 3,0 < 3,15 -> SEM ORDEM
        ok(v == "SEM ORDEM", "SEM ORDEM abaixo da margem: " + v)
        f, v, _ = decide(10000, 8090, 8000)           # H1 1,91 SUCESSO (limiar), H2 g 2,0 mas margem 0,09 -> nao paga
        ok(f["H1"][0] == "SUCESSO" and f["H2"][0] == "NAO PAGA SOBRE H1" and v == "H1", "limiar G_MIN inclusivo e H2 sem margem: %s %s" % (f, v))
        f, v, _ = decide(10000, 8091, None)           # 1,909: marginal
        ok(f["H1"][0] == "MARGINAL", "1,909 e MARGINAL")
        ok(v == "NENHUMA CONTENDE", "frente MARGINAL nao contende (H4 e so relato): " + v)
        f, v, _ = decide(10000, 9050, None)           # 0,95 marginal (limite do fracasso e inclusivo)
        ok(f["H1"][0] == "MARGINAL", "0,95 e MARGINAL: %s" % (f,))
        f, v, _ = decide(10000, 9051, None)           # 0,949 fracasso
        ok(f["H1"][0] == "FRACASSO", "0,949 e FRACASSO")
        f, v, _ = decide(10000, 8000, 7560)           # H2 margem 0,44: nao passa estritamente
        ok(f["H2"][0] == "NAO PAGA SOBRE H1", "margem 0,44 nao basta (estrito): %s" % (f["H2"],))
        f, v, _ = decide(10000, 8000, 7559)           # margem 0,441
        ok(f["H2"][0] == "SUCESSO", "margem 0,441 basta")
        # limiares exatos (ta = 0 e tg = 0 dao ganhos exatos em ms, sem erro de ponto flutuante)
        f, v, _ = decide(1910, 0, None)
        ok(f["H1"][0] == "SUCESSO", "ganho exato de 1,91 ms e SUCESSO (limiar inclusivo)")
        f, v, _ = decide(950, 0, None)
        ok(f["H1"][0] == "MARGINAL", "ganho exato de 0,95 ms e MARGINAL (limiar do fracasso inclusivo)")
        f, v, _ = decide(10000, 440, 0)
        ok(f["H2"][0] == "NAO PAGA SOBRE H1", "margem exata de 0,44 ms nao basta (estrito)")
        # dispersao
        f, v, _ = decide(10000, 7000, None, da=0.0501)
        ok(f["H1"][0] == "SEM PROVA" and v == "SEM PROVA", "dispersao de A 5,01% = SEM PROVA")
        f, v, _ = decide(10000, 7000, None, db=0.0501)
        ok(f["H1"][0] == "SEM PROVA", "dispersao de B 5,01% = SEM PROVA")
        f, v, _ = decide(10000, 7000, None, da=0.05, db=0.05)
        ok(f["H1"][0] == "SUCESSO", "dispersao de 5% exata passa")
        f, v, _ = decide(10000, 8000, 7000, dg=0.0501)
        ok(f["H2"][0] == "SEM PROVA" and v == "H1", "dispersao so do G: H2 SEM PROVA, H1 vence sem derrubar")
        # igualdade
        f, v, _ = decide(10000, 7000, None, ia=False)
        ok(f["H1"][0] == "REPROVA" and v == "SEM PROVA", "saida de A diferente: REPROVA e sem decisao")
        f, v, _ = decide(10000, 8000, 7000, ig=False)
        ok(f["H2"][0] == "REPROVA" and v == "H1", "saida de G diferente: H2 REPROVA, H1 vence")
        # grafo indisponivel
        f, v, _ = decide(10000, 7000, None)
        ok(f["H2"][0] == "SEM PROVA" and f["H2"][2] == "grafo-indisponivel" and v == "H1", "grafo indisponivel: H2 SEM PROVA sem derrubar H1")
        # nenhuma contende, H4
        f, v, txt = decide(10000, 9500, None, h4={"experts": 44.0, "gdn_proj": 60.0, "shared": 25.0})
        ok(v == "NENHUMA CONTENDE" and "2.28" in txt, "nenhuma contende: H4 (2,28) nunca vira veredito, so e anexado: %s | %s" % (v, txt))
        f, v, txt = decide(10000, 9500, None, h4={"experts": 44.0, "gdn_proj": 50.0, "shared": 14.0})
        ok(v == "NENHUMA CONTENDE" and "1.91" in txt, "H4 estimado 1,91 (no piso) tambem e so relato: %s | %s" % (v, txt))
        f, v, _ = decide(10000, 9500, None, h4={"experts": 10.0, "gdn_proj": 10.0, "shared": 10.0})
        ok(v == "NENHUMA CONTENDE", "nenhuma contende e H4 baixo: " + v)
        ok(abs(h4_estimativa({"experts": 44.0, "gdn_proj": 60.0, "shared": 25.0}) - 2.28) < 1e-9, "H4: 0,5 x (40x44 + 30x60 + 40x25)")
        ok(abs(h4_estimativa({"experts": 10.0, "gdn_proj": 20.0, "shared": 30.0}) - 0.5 * (400 + 600 + 1200) / 1000) < 1e-9, "H4 usa cada alvo com sua contagem")
        # SEM ORDEM so entre as que contendem; lider = maior ganho
        f, v, _ = decide(10000, 7500, 6000)           # H1 2,5; H2 4,0 (>= 3,75) -> H2
        ok(v == "H2", "lider pelo maior ganho: " + v)
        # estatisticas
        ok(mediana([3, 1, 2]) == 2 and mediana([4, 1, 2, 3]) == 2.5 and math.isnan(mediana([])), "mediana")
        ok(abs(dispersao([1.0, 3.0]) - math.sqrt(2) / 2) < 1e-12 and dispersao([2.0]) == 0.0, "dispersao amostral sobre a media")

        # --- fixture completo (o produtor da validade e o REAL: a funcao escreve_validade de janela-g16.sh, via bash) ---
        janela = os.path.join(aqui, "janela-g16.sh")
        funcs = os.path.join(base, "funcs.sh")
        txt = open(janela, encoding="utf-8").read()
        m = re.search(r"^#FUNC-INICIO\n(.*?)^#FUNC-FIM", txt, re.S | re.M)
        ok(m is not None, "janela-g16.sh tem o bloco #FUNC-INICIO/#FUNC-FIM")
        open(funcs, "w").write(m.group(1))

        BASE_US = {"alfabeta": (20, 12, None), "norma": (8, 3, None), "roteador": (9, 4, None), "porta": (8, 3, None), "shared": (60, 25, None), "experts": (70, 44, None),
                   "gdn_proj": (90, 60, None), "gdn": (150, 100, 90), "cauda": (200, 130, 120), "token": (10000, 7500, 6000)}
        OFS = [-0.02, -0.01, -0.005, 0.0, 0.0, 0.0, 0.005, 0.01, 0.02]   # mediana 0, dispersao ~1%

        def fixture(nome, mut=None, grafo=True, falha_replay=False, nconj=10, sem_grafo_em=()):
            pasta = os.path.join(base, nome)
            os.mkdir(pasta)
            tsvs, ress = {}, {}
            for e in ESTAGIOS:
                tem_g = grafo and e not in sem_grafo_em and any(c in GRAFO_CENAS for c in CENAS[e])
                res = [("_placa", "nome", "NVIDIA GeForce RTX 5090"), ("_placa", "sms", "170"), ("_placa", "l2_bytes", "100663296"), ("_placa", "reps", "9"), ("_placa", "descarte", "1"), ("_placa", "estagio", e),
                       ("_plano", "conjuntos_de_pesos", str(nconj)), ("_plano", "copias_anel_slots", "16"), ("_plano", "tabelas", "2"), ("_plano", "slot_bytes", "3342336")]
                if any(c in GRAFO_CENAS for c in CENAS[e]):
                    if tem_g:
                        nos = NOS[e]
                        res += [("grafo", "disponivel", "1"), ("grafo", "nos_s1_kernels", str(nos[0])), ("grafo", "nos_s1_copias", str(nos[1])), ("grafo", "nos_s2_kernels", str(nos[2])), ("grafo", "nos_s3_kernels", str(nos[3])),
                                ("grafo", "grafos_capturados", str(SEGS[e] * nconj))]
                    else:
                        res += [("grafo", "disponivel", "0"), ("grafo", "motivo", "captura: erro de teste")]
                tsv = []
                for cena in CENAS[e]:
                    n = N_UNID[cena]
                    usa_g = tem_g and cena in GRAFO_CENAS
                    ordem_modos = ["b", "a", "g"] if usa_g else ["b", "a"]
                    modos = [x for x in ordem_modos if not (x == "g" and falha_replay)]
                    res += [(cena, "n_unid", str(n)), (cena, "kernels_por_unid_esperado", str(KERN[cena])), (cena, "copias_por_unid_esperado", str(COP[cena])), (cena, "bytes_por_unid", "1")]
                    for mo in modos:
                        if mo == "g":
                            ek, ec, er = G_CONT[cena]
                            res += [(cena, "replays_por_unid_g", str(float(er)))]
                        else:
                            ek, ec = KERN[cena], COP[cena]
                        res += [(cena, "kernels_diretos_por_unid_" + mo, str(float(ek))), (cena, "copias_diretas_por_unid_" + mo, str(float(ec)))]
                    for mo in ("a", "g"):
                        if mo in ordem_modos and not (mo == "g" and falha_replay == "pre"):
                            res += [(cena, "pos_diferentes_b_" + mo, "0"), (cena, "igual_b_" + mo, "1")]
                    res += [(cena, "observacao_floats", "2048")]
                    if falha_replay and usa_g:
                        res += [(cena, "grafo_falha_no_replay", "replay: erro de teste")]
                    for mo in modos:
                        med = BASE_US[cena]["bag".index(mo)]
                        vals = []
                        for rep in range(REPS + DESCARTE):
                            o = OFS[rep - 1] if rep >= DESCARTE else 0.3
                            us = med * (1 + o)
                            ordem = (ordem_modos.index(mo) - rep) % len(ordem_modos)
                            tempo = us * n / 1000.0
                            ev = "NA" if mo == "b" else "%.4f" % (tempo * 0.97)
                            tsv.append("%s\t%s\t%d\t%d\t%d\t%d\t%.4f\t%.4f\t%s" % (cena, mo, rep, 1 if rep < DESCARTE else 0, ordem, n, tempo, tempo * 1000.0 / n, ev))
                            if rep >= DESCARTE:
                                vals.append(tempo * 1000.0 / n)
                        # o resumo usa os valores do TSV (4 casas), como o produtor real
                        vals = [float("%.4f" % (float("%.4f" % (v * n / 1000.0)) * 1000.0 / n)) for v in vals]
                        res += [(cena, mo + "_reps_medidas", "9"), (cena, mo + "_us_unid_mediana", "%.4f" % mediana(vals)), (cena, mo + "_us_unid_min", "%.4f" % min(vals)), (cena, mo + "_us_unid_max", "%.4f" % max(vals)),
                                (cena, mo + "_dispersao", "%.5f" % dispersao(vals))]
                res += [("_geral", "estagio_concluido", "1")]
                tsvs[e], ress[e] = tsv, res
            if mut:
                mut(tsvs, ress)
            for e in ESTAGIOS:
                open(os.path.join(pasta, e + ".tsv"), "w").write(CABECALHO_TSV + "\n" + "\n".join(tsvs[e]) + "\n")
                open(os.path.join(pasta, e + ".resumo.tsv"), "w").write("forma\tchave\tvalor\n" + "".join("%s\t%s\t%s\n" % x for x in ress[e]))
            return pasta

        def validade(pasta, estado="VALIDA", rc=0, chaves="limpo", vered=("VALIDO",) * 4):
            """Escreve a validade com a funcao REAL do roteiro (nao um formato imitado a mao)."""
            r = subprocess.run(["bash", "-c", 'set -u; source "$1"; escreve_validade "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9"', "x", funcs, pasta, estado, str(rc), chaves, *vered],
                               capture_output=True, text=True, timeout=60)
            ok(r.returncode == 0 and os.path.isfile(os.path.join(pasta, "validade-g16.txt")), "escreve_validade (produtor real) rodou: %s" % r.stderr[:200])

        def roda(pasta):
            try:
                v, rel = analisa(pasta)
                return v, rel
            except ErroAnalise as e:
                return "SEM PROVA", str(e)

        p = fixture("ok")
        validade(p)
        ver, rel = roda(p)
        # com B 10000, A 7500, G 6000: H1 2,5, H2 4,0 >= 3,75 -> H2 vence
        ok(ver == "H2", "fixture base: H2 vence: %s | %s" % (ver, rel))
        ok("grafo: disponivel" in rel and "token: B 10.000" in rel, "relatorio completo")

        # a validade real tem exatamente as chaves do analisador (defeito 6-vs-7 da G15)
        ks = [l.split("=", 1)[0] for l in open(os.path.join(p, "validade-g16.txt")).read().split("\n")[1:-2]]
        ok(ks == CHAVES_VALIDADE, "chaves da validade REAL = chaves do analisador: %s" % ks)

        def esperado_sem_prova(nome, trecho, mut=None, vkw=None, **fkw):
            q = fixture(nome, mut, **fkw)
            validade(q, **(vkw or {}))
            ver, rel = roda(q)
            ok(ver == "SEM PROVA" and trecho in rel, "%s: esperado SEM PROVA com '%s', obtido %s | %s" % (nome, trecho, ver, rel[-300:]))

        def tsv_mut(est, fn):
            def m(tsvs, ress):
                tsvs[est] = [fn(l) for l in tsvs[est]]
            return m

        def res_mut(est, chave, novo, forma=None):
            def m(tsvs, ress):
                ress[est] = [(f, k, novo if (k == chave and (forma is None or f == forma)) else v) for f, k, v in ress[est]]
            return m

        def res_del(est, chave, forma=None):
            def m(tsvs, ress):
                ress[est] = [x for x in ress[est] if not (x[1] == chave and (forma is None or x[0] == forma))]
            return m

        # validade
        esperado_sem_prova("v-estado", "estado=INVALIDA", vkw=dict(estado="INVALIDA"))
        esperado_sem_prova("v-rc", "rc=3", vkw=dict(rc=3))
        esperado_sem_prova("v-chaves", "chaves_ambiente=herdadas", vkw=dict(chaves="herdadas"))
        esperado_sem_prova("v-veredito", "veredito_cauda=SEM PROVA", vkw=dict(vered=("VALIDO", "VALIDO", "SEM PROVA", "VALIDO")))
        # validade ausente e adulterada
        q = fixture("v-ausente"); ver, rel = roda(q); ok(ver == "SEM PROVA" and "validade-g16.txt ausente" in rel, "sem validade = SEM PROVA")
        q = fixture("v-hash"); validade(q); open(os.path.join(q, "token.tsv"), "a").write("x\n"); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "sha256 nao confere" in rel, "tabela alterada depois da validade")
        q = fixture("v-formato"); validade(q); t = open(os.path.join(q, "validade-g16.txt")).read().replace("G16-VALIDADE v1", "G16-VALIDADE v2"); open(os.path.join(q, "validade-g16.txt"), "w").write(t); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "cabecalho" in rel, "cabecalho da validade")
        q = fixture("v-sem-chave"); validade(q); t = open(os.path.join(q, "validade-g16.txt")).read().replace("chaves_ambiente=limpo\n", ""); open(os.path.join(q, "validade-g16.txt"), "w").write(t); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "conjunto/ordem de chaves" in rel, "validade com chave a menos")
        q = fixture("v-chave-extra"); validade(q); t = open(os.path.join(q, "validade-g16.txt")).read().replace("FIM-VALIDADE", "extra=1\nFIM-VALIDADE"); open(os.path.join(q, "validade-g16.txt"), "w").write(t); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "conjunto/ordem de chaves" in rel, "validade com chave a mais")
        q = fixture("v-dup"); validade(q); t = open(os.path.join(q, "validade-g16.txt")).read().replace("rc=0\n", "rc=0\nrc=0\n"); open(os.path.join(q, "validade-g16.txt"), "w").write(t); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "repetida" in rel, "chave repetida na validade")
        q = fixture("v-hash-formato"); validade(q); t = open(os.path.join(q, "validade-g16.txt")).read().replace("isolados_tsv_sha256=", "isolados_tsv_sha256=zz"); open(os.path.join(q, "validade-g16.txt"), "w").write(t); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "hash de isolados.tsv invalido" in rel, "hash invalido")
        # resumo e placa
        esperado_sem_prova("r-placa", "nao e a RTX 5090", res_mut("gdn", "nome", "NVIDIA GeForce RTX 4090"))
        esperado_sem_prova("r-sms", "SMs diferente", res_mut("gdn", "sms", "128"))
        esperado_sem_prova("r-reps", "reps/descarte", res_mut("gdn", "reps", "5"))
        esperado_sem_prova("r-descarte", "reps/descarte", res_mut("gdn", "descarte", "0"))
        esperado_sem_prova("r-estagio", "outro estagio", res_mut("gdn", "estagio", "cauda", "_placa"))
        esperado_sem_prova("r-concluido", "nao concluido", res_mut("gdn", "estagio_concluido", "0"))
        esperado_sem_prova("r-sem-concluido", "estagio_concluido", res_del("gdn", "estagio_concluido"))
        esperado_sem_prova("r-conj", "fora de 8..16", res_mut("gdn", "conjuntos_de_pesos", "4"))
        esperado_sem_prova("r-nunid", "n_unid", res_mut("gdn", "n_unid", "31"))
        esperado_sem_prova("r-kern-esperado", "contagens esperadas", res_mut("gdn", "kernels_por_unid_esperado", "12"))
        esperado_sem_prova("r-cop-esperado", "contagens esperadas", res_mut("gdn", "copias_por_unid_esperado", "4"))
        esperado_sem_prova("r-observacao", "sem observacao de saida", res_mut("cauda", "observacao_floats", "0"))
        esperado_sem_prova("r-dup", "chave repetida", lambda t, r: r["gdn"].append(("gdn", "n_unid", "30")))
        # contadores
        esperado_sem_prova("c-kernels-b", "kernels diretos por unidade", res_mut("gdn", "kernels_diretos_por_unid_b", "10.0"))
        esperado_sem_prova("c-kernels-a", "kernels diretos por unidade", res_mut("cauda", "kernels_diretos_por_unid_a", "12.0"))
        esperado_sem_prova("c-copias-b", "copias diretas por unidade", res_mut("gdn", "copias_diretas_por_unid_b", "4.0"))
        esperado_sem_prova("c-kernels-g", "kernels diretos por unidade", res_mut("token", "kernels_diretos_por_unid_g", "0.0"))
        esperado_sem_prova("c-copias-g", "copias diretas por unidade", res_mut("token", "copias_diretas_por_unid_g", "40.0"))
        esperado_sem_prova("c-replays", "replays por unidade", res_mut("token", "replays_por_unid_g", "120.0"))
        esperado_sem_prova("c-token-970", "kernels diretos por unidade", res_mut("token", "kernels_diretos_por_unid_b", "972.0"))
        esperado_sem_prova("c-iso", "kernels diretos por unidade", res_mut("isolados", "kernels_diretos_por_unid_a", "5.0", "shared"))
        # grafo
        esperado_sem_prova("g-nos", "grafo/nos_s1_kernels", res_mut("gdn", "nos_s1_kernels", "10"))
        esperado_sem_prova("g-nos-copias", "grafo/nos_s1_copias", res_mut("token", "nos_s1_copias", "4"))
        esperado_sem_prova("g-nos-s2", "grafo/nos_s2_kernels", res_mut("token", "nos_s2_kernels", "3"))
        esperado_sem_prova("g-nos-s3", "grafo/nos_s3_kernels", res_mut("cauda", "nos_s3_kernels", "12"))
        esperado_sem_prova("g-capturados", "grafos_capturados", res_mut("token", "grafos_capturados", "10"))
        esperado_sem_prova("g-disp", "grafo/disponivel", res_mut("token", "disponivel", "2", "grafo"))
        esperado_sem_prova("g-sem-motivo", "sem motivo", lambda t, r: r.__setitem__("token", [x for x in r["token"] if x[1] != "motivo"]), grafo=False)
        esperado_sem_prova("g-no-isolados", "estagio sem grafo", lambda t, r: r["isolados"].append(("grafo", "disponivel", "1")))
        # tsv
        esperado_sem_prova("t-reps-faltando", "repeticoes", lambda t, r: t.__setitem__("token", t["token"][:-1]))
        esperado_sem_prova("t-descartado", "descartado=", tsv_mut("gdn", lambda l: l.replace("\t0\t1\t", "\t0\t0\t", 1) if l.startswith("gdn\tb\t0\t") else l))
        esperado_sem_prova("t-ordem", "rotacao entrelacada", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\ta\t3\t0\t)\d", r"\g<1>0", l)))
        esperado_sem_prova("t-n", "n_unid 29", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\tb\t2\t0\t\d\t)30", r"\g<1>29", l)))
        esperado_sem_prova("t-us", "us_unid nao e tempo_ms", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\tb\t4\t0\t\d\t30\t[0-9.]+\t)[0-9.]+", r"\g<1>1.0000", l)))
        esperado_sem_prova("t-tempo-nan", "nao finito ou nao positivo", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\tb\t4\t0\t\d\t30\t)[0-9.]+(\t)[0-9.]+", r"\g<1>nan\g<2>nan", l)))
        esperado_sem_prova("t-tempo-inf", "nao finito ou nao positivo", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\tb\t4\t0\t\d\t30\t)[0-9.]+(\t)[0-9.]+", r"\g<1>inf\g<2>inf", l)))
        esperado_sem_prova("t-tempo-zero", "nao finito ou nao positivo", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\tb\t4\t0\t\d\t30\t)[0-9.]+(\t)[0-9.]+", r"\g<1>0.0000\g<2>0.0000", l)))
        esperado_sem_prova("t-evento-b", "evento deveria ser NA", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\tb\t4\t0\t\d\t30\t[0-9.]+\t[0-9.]+\t)NA", r"\g<1>1.0000", l)))
        esperado_sem_prova("t-evento-a", "evento ausente", tsv_mut("gdn", lambda l: re.sub(r"^(gdn\ta\t4\t0\t\d\t30\t[0-9.]+\t[0-9.]+\t)[0-9.]+", r"\g<1>NA", l)))
        esperado_sem_prova("t-colunas", "colunas", tsv_mut("gdn", lambda l: l + "\t1" if l.startswith("gdn\tb\t4\t") else l))
        esperado_sem_prova("t-cenario-alheio", "que nao e do estagio", lambda t, r: t["gdn"].append(t["cauda"][0]))
        esperado_sem_prova("t-mediana", "mediana do resumo", res_mut("gdn", "b_us_unid_mediana", "999.0000"))
        esperado_sem_prova("t-dispersao", "dispersao do resumo", res_mut("gdn", "b_dispersao", "0.00000"))
        esperado_sem_prova("t-minimo", "minimo/maximo", res_mut("gdn", "a_us_unid_min", "1.0000"))
        esperado_sem_prova("t-maximo", "minimo/maximo", res_mut("gdn", "a_us_unid_max", "9999.0000"))
        esperado_sem_prova("t-reps-medidas", "reps_medidas", res_mut("gdn", "g_reps_medidas", "8"))
        esperado_sem_prova("t-sem-g", "repeticoes", lambda t, r: t.__setitem__("gdn", [l for l in t["gdn"] if not l.startswith("gdn\tg\t")]))
        esperado_sem_prova("t-g-sem-grafo", "sem grafo disponivel", lambda t, r: t["gdn"].append("gdn\tg\t0\t1\t2\t30\t1.0000\t33.3333\t1.0000"), grafo=False)
        # equivalencia
        def igual_mut(est, cena, m):
            def f(t, r):
                r[est] = [(a, b, ("1" if b == "pos_diferentes_b_" + m else "0") if (a == cena and b in ("pos_diferentes_b_" + m, "igual_b_" + m)) else v) for a, b, v in r[est]]
            return f
        q = fixture("e-token-a", igual_mut("token", "token", "a")); validade(q); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "H1 (a base" in rel, "token A diferente: sem decisao: %s" % ver)
        ok(main_analisar(q) == 3, "decisao SEM PROVA = rc 3")
        q = fixture("e-gdn-g", igual_mut("gdn", "gdn", "g")); validade(q); ver, rel = roda(q)
        ok(ver == "H1" and "H2: REPROVA" in rel, "gdn G diferente: H2 REPROVA e H1 vence: %s | %s" % (ver, rel))
        q = fixture("e-cauda-g", igual_mut("cauda", "cauda", "g")); validade(q); ver, rel = roda(q)
        ok(ver == "H1" and "H2: REPROVA" in rel, "cauda G diferente: H2 REPROVA: " + ver)
        q = fixture("e-cauda-a", igual_mut("cauda", "cauda", "a")); validade(q); ver, rel = roda(q)
        ok(ver == "SEM PROVA", "cauda A diferente: sem decisao")
        q = fixture("e-gdn-a", igual_mut("gdn", "gdn", "a")); validade(q); ver, rel = roda(q)
        ok(ver == "SEM PROVA", "gdn A diferente: sem decisao")
        esperado_sem_prova("e-iso", "isolado: conjunto invalido", igual_mut("isolados", "norma", "a"))
        esperado_sem_prova("e-incoerente", "incoerentes", res_mut("gdn", "pos_diferentes_b_a", "3"))
        esperado_sem_prova("e-sem-igual", "sem igual_b_a", res_del("token", "igual_b_a"))
        esperado_sem_prova("e-sem-igual-g", "sem igual_b_g", lambda t, r: (res_del("token", "igual_b_g")(t, r), res_del("token", "pos_diferentes_b_g")(t, r)))
        # grafo indisponivel: explicito, H2 SEM PROVA, H1 vence
        q = fixture("gi", grafo=False); validade(q); ver, rel = roda(q)
        ok(ver == "H1" and "grafo-indisponivel" in rel and "H2: SEM PROVA" in rel, "grafo indisponivel: H1 decide, H2 SEM PROVA explicito: %s | %s" % (ver, rel))
        q = fixture("gi-misto", sem_grafo_em=("cauda",)); validade(q); ver, rel = roda(q)
        ok(ver == "H1" and "grafo-indisponivel" in rel and "H2: SEM PROVA" in rel, "grafo indisponivel em UM estagio: H2 SEM PROVA explicito: %s | %s" % (ver, rel))
        q = fixture("gi-replay", falha_replay=True); validade(q); ver, rel = roda(q)
        ok(ver == "H1" and "grafo-indisponivel" in rel and "replay: erro de teste" in rel, "falha de replay = grafo-indisponivel explicito: %s | %s" % (ver, rel))
        q = fixture("gi-replay-pre", falha_replay="pre"); validade(q); ver, rel = roda(q)
        ok(ver == "H1" and "grafo-indisponivel" in rel and "replay: erro de teste" in rel, "falha de replay antes das repeticoes (sem igual_b_g e sem contadores de G): H1 decide: %s | %s" % (ver, rel))
        # linha de modo fora do conjunto permitido do cenario: SEM PROVA mesmo com tempos validos ou nan
        def linha_x(modo, tempo, cena="token", est="token"):
            return lambda t, r: t[est].append("%s\t%s\t0\t1\t0\t16\t%s\t%s\tNA" % (cena, modo, tempo, tempo))
        esperado_sem_prova("t-modo-x", "fora do conjunto permitido", linha_x("x", "1.0000"))
        esperado_sem_prova("t-modo-x-nan", "fora do conjunto permitido", linha_x("x", "nan"))
        esperado_sem_prova("t-modo-g-em-isolados", "fora do conjunto permitido", linha_x("g", "1.0000", cena="experts", est="isolados"))
        # decisoes de ponta a ponta
        BASE_US["token"] = (10000, 7500, 7000)   # H1 2,5; H2 3,0: 3,0 < 3,75 -> SEM ORDEM
        q = fixture("d-sem-ordem"); validade(q); ver, rel = roda(q); ok(ver == "SEM ORDEM", "decisao SEM ORDEM de ponta a ponta: %s" % ver)
        BASE_US["token"] = (10000, 9500, 9400)   # nada passa; H4 estimado 2,28 -> H4
        q = fixture("d-h4"); validade(q); ver, rel = roda(q); ok(ver == "NENHUMA CONTENDE" and "2.28" in rel, "H4 so relato de ponta a ponta: %s | %s" % (ver, rel[-200:]))
        BASE_US["experts"], BASE_US["gdn_proj"], BASE_US["shared"] = (70, 10, None), (90, 10, None), (60, 10, None)
        q = fixture("d-nenhuma"); validade(q); ver, rel = roda(q); ok(ver == "NENHUMA CONTENDE", "decisao NENHUMA de ponta a ponta: %s | %s" % (ver, rel))
        BASE_US["experts"], BASE_US["gdn_proj"], BASE_US["shared"] = (70, 44, None), (90, 60, None), (60, 25, None)
        BASE_US["token"] = (10000, 7500, 7480)   # H2 sem margem sobre H1 -> H1 vence
        q = fixture("d-h1"); validade(q); ver, rel = roda(q); ok(ver == "H1" and "NAO PAGA SOBRE H1" in rel, "decisao H1 com H2 sem margem: %s | %s" % (ver, rel))
        # dispersao de ponta a ponta (OFS ampliado so no token)
        BASE_US["token"] = (10000, 7500, 6000)
        OFS_ORIG = list(OFS)
        for i in range(len(OFS)):
            OFS[i] = OFS[i] * 6
        q = fixture("d-disp"); validade(q); ver, rel = roda(q)
        ok(ver == "SEM PROVA" and "H1" in rel, "dispersao alta: sem prova da frente: %s | %s" % (ver, rel))
        OFS[:] = OFS_ORIG
        # leitura mal formada
        q = fixture("l-resumo"); validade(q); t = open(os.path.join(q, "gdn.resumo.tsv")).read().replace("forma\tchave\tvalor", "forma\tchave"); open(os.path.join(q, "gdn.resumo.tsv"), "w").write(t)
        # a validade tem o hash da versao antiga: remove e escreve de novo (com a funcao REAL do roteiro)
        os.remove(os.path.join(q, "validade-g16.txt")); validade(q); ver, rel = roda(q); ok(ver == "SEM PROVA" and "cabecalho" in rel, "resumo com cabecalho errado")
        # main_analisar: excecao inesperada vira SEM PROVA (falha fechada)
        ok(main_analisar(os.path.join(base, "nao-existe")) == 3, "pasta inexistente = SEM PROVA (rc 3)")
        q = fixture("l-ok"); validade(q); ok(main_analisar(q) == 0, "rc 0 numa decisao")
        import io, contextlib
        orig = globals()["analisa"]
        globals()["analisa"] = lambda p: (_ for _ in ()).throw(ZeroDivisionError("x"))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main_analisar(q)
        globals()["analisa"] = orig
        ok(rc == 3 and "SEM PROVA" in buf.getvalue() and "ZeroDivisionError" in buf.getvalue(), "excecao inesperada = SEM PROVA")
        print("autoteste do analisador G16: OK (%d verificacoes)" % n_ok[0])
        return 0
    finally:
        apaga(base)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "autoteste":
        sys.exit(autoteste())
    if len(sys.argv) == 3 and sys.argv[1] == "analisar":
        sys.exit(main_analisar(sys.argv[2]))
    print("uso: analisa-g16.py analisar <pasta> | autoteste", file=sys.stderr)
    sys.exit(2)
