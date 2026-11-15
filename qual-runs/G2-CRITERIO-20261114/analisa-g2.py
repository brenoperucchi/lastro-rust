#!/usr/bin/env python3
"""Analisador do criterio.txt do G2 (motor F32 do Groot contra o llama.cpp CPU). Aplica as regras ja congeladas; nao escolhe limite nenhum.

Uso: analisa-g2.py --criterio criterio.txt --desvio desvio-ii-b.tsv --ref <dump do llama.cpp> --motor <dump do motor> [--modo f32|emulado]
        [--livre-ref ids-ref.txt --livre-motor ids-motor.txt] [--saida-md r.md] [--saida-tsv r.tsv] [--deriva deriva.tsv]
Codigos de saida: 0 PASSA, 3 REPROVA, 4 SEM PROVA (entrada ausente/malformada, forma diferente, criterio inconsistente). Quem reprova diz a regra.
Formato dos dois dumps: o do g1-dump (`s<passo>-l_out-<N>`, `s<passo>-ffn_moe_topk-<N>`, `s<passo>-result_output`, cada um com .raw e .shape, e `ids.txt`).
O dump do motor tem ainda `tempos.txt` (`passo tokens segundos`). Camada 39 no passo 0: so o ultimo token, nos dois lados."""
import sys, os, re, math, json, hashlib, argparse
sys.dont_write_bytecode = True
import numpy as np

CAMADAS = 40
PASSA, REPROVA, SEM_PROVA = 0, 3, 4


class SemProva(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------------------------------
# criterio.txt: constantes (@NOME valor) e checagem de consistencia dos limites declarados

def le_criterio(caminho, caminho_desvio):
    c = {}
    for l in open(caminho, encoding='utf-8'):
        m = re.fullmatch(r'@(\S+) (\S+)\s*', l)
        if m:
            if m.group(1) in c:
                raise SemProva('constante repetida no criterio: ' + m.group(1))
            c[m.group(1)] = m.group(2)
    def num(n):
        if n not in c:
            raise SemProva('constante ausente no criterio: ' + n)
        try:
            v = float(c[n])
        except ValueError:
            raise SemProva('constante nao numerica: %s=%s' % (n, c[n]))
        if not math.isfinite(v):
            raise SemProva('constante nao finita: ' + n)
        return v
    K = dict(atol=num('ATOL'), k=num('K'), k2=num('K2'), ruido_lg_l2=num('RUIDO_LOGITS_L2'), ruido_lg_abs=num('RUIDO_LOGITS_ABS'),
             fator_margem=num('FATOR_MARGEM'), teto_f32=num('TETO_S_TOKEN_F32'), teto_emu=num('TETO_S_TOKEN_EMULADO'), n_livre=int(num('N_LIVRE')),
             camada_ruido_min=int(num('CAMADA_RUIDO_MIN')), n_passos=int(num('N_PASSOS')), n_experts=int(num('N_EXPERTS')),
             tol_ids=num('TOL_SERIALIZACAO_IDS'), deriva_faixa_alerta=int(num('DERIVA_FAIXA_ALERTA')), deriva_razao=num('DERIVA_RAZAO_MEDIA'))
    if K['atol'] <= 0 or K['k'] < 0 or K['k2'] < 0:
        raise SemProva('ATOL/K/K2 invalidos')
    ruido = {n: num('RUIDO_L%02d' % n) for n in range(K['camada_ruido_min'], CAMADAS)}
    # desvio: relido da tabela, que tem de ser a mesma (hash) que o criterio congelou
    try:
        raw = open(caminho_desvio, 'rb').read()
    except OSError as e:
        raise SemProva('tabela de desvio ilegivel: %s' % e)
    if hashlib.sha256(raw).hexdigest() != c.get('DESVIO_SHA256'):
        raise SemProva('a tabela de desvio nao e a congelada no criterio (sha256 diferente)')
    des = {}
    dtok = {}
    for l in raw.decode().splitlines():
        if l.startswith('#') or l.startswith('alvo') or not l.strip():
            continue
        t = l.split('\t')
        des[t[0]] = float(t[1])
        dtok[t[0]] = float(t[3])
    K['dtok'] = dtok
    for n in range(CAMADAS):
        if abs(des['L%02d' % n] - num('DESVIO_L%02d' % n)) > 1e-8 * max(1.0, des['L%02d' % n]) + 5e-10:
            raise SemProva('DESVIO_L%02d do criterio difere da tabela' % n)
    desvio_lg = des['logits']
    if abs(desvio_lg - num('DESVIO_LOGITS')) > 5e-10 + 1e-8 * desvio_lg:
        raise SemProva('DESVIO_LOGITS do criterio difere da tabela')
    # limites recalculados pela formula; tem de bater com os declarados
    lim = {}
    for n in range(CAMADAS):
        r = ruido[max(n, K['camada_ruido_min'])]
        lim[n] = max(K['atol'], K['k'] * r) + K['k2'] * des['L%02d' % n]
        d = num('LIMITE_L%02d' % n)
        if abs(lim[n] - d) > 2e-9 + 1e-6 * lim[n]:
            raise SemProva('LIMITE_L%02d declarado (%g) difere do recalculado pela formula (%g): criterio inconsistente' % (n, d, lim[n]))
    lim_lg = max(K['atol'], K['k'] * K['ruido_lg_l2']) + K['k2'] * desvio_lg
    if abs(lim_lg - num('LIMITE_LOGITS')) > 2e-9 + 1e-6 * lim_lg:
        raise SemProva('LIMITE_LOGITS declarado difere do recalculado pela formula: criterio inconsistente')
    return K, lim, lim_lg


# ----------------------------------------------------------------------------------------------------------------------------------
# leitura dos dumps (por strides do .shape)

def le_tensor(d, nome, tipo_esperado):
    try:
        shape = open(os.path.join(d, nome + '.shape')).read()
        m = re.fullmatch(r'type=(\S+) ne=(\d+),(\d+),(\d+),(\d+) nb=(\d+),(\d+),(\d+),(\d+) bytes=(\d+)\s*', shape)
        if not m:
            raise SemProva('descritor invalido: %s/%s.shape' % (d, nome))
        tipo = m.group(1)
        ne = [int(x) for x in m.group(2, 3, 4, 5)]
        nb = [int(x) for x in m.group(6, 7, 8, 9)]
        raw = open(os.path.join(d, nome + '.raw'), 'rb').read()
    except OSError as e:
        raise SemProva('arquivo ausente: %s' % e)
    if tipo != tipo_esperado:
        raise SemProva('%s/%s: tipo %s, esperado %s' % (d, nome, tipo, tipo_esperado))
    if len(raw) != int(m.group(10)) or len(raw) != 4 + sum((e - 1) * b for e, b in zip(ne, nb)):
        raise SemProva('%s/%s: tamanho do .raw incoerente com o .shape' % (d, nome))
    if min(ne) < 1 or nb[0] != 4 or any(b % 4 for b in nb):
        raise SemProva('%s/%s: dimensoes invalidas' % (d, nome))
    arr = np.frombuffer(raw, dtype=np.dtype('<f4') if tipo == 'f32' else np.dtype('<i4'))
    v = np.lib.stride_tricks.as_strided(arr, shape=(ne[3], ne[2], ne[1], ne[0]), strides=(nb[3], nb[2], nb[1], nb[0]), writeable=False)
    return ne, np.array(v)       # (i3, i2, i1, i0): o token e i1


def le_ids(caminho, tol, n_exigido):
    """Le e VALIDA um ids.txt: passos contiguos 0..n-1 (exatamente n_exigido), ids >= 0, campos finitos, top1 >= top2, margem >= 0 e igual a
    top1 - top2 dentro de `tol` (serializacao do texto, 6 algarismos significativos)."""
    prompt, passos = None, []
    try:
        linhas = open(caminho).read().splitlines()
    except OSError as e:
        raise SemProva('ids ausente: %s' % e)
    for l in linhas:
        if l.startswith('prompt_ids:'):
            try:
                prompt = [int(x) for x in l.split()[1:]]
            except ValueError:
                raise SemProva('prompt_ids invalido em ' + caminho)
            if not prompt or min(prompt) < 0:
                raise SemProva('prompt_ids vazio ou negativo em ' + caminho)
        elif l.startswith('step '):
            t = l.split()
            if len(t) < 10 or t[2] != 'argmax' or t[4] != 'top1' or t[6] != 'top2' or t[8] != 'margin':
                raise SemProva('linha de ids inesperada: ' + l)
            try:
                k, am, t1, t2, mg = int(t[1]), int(t[3]), float(t[5]), float(t[7]), float(t[9])
            except ValueError:
                raise SemProva('campos de ids nao numericos: ' + l)
            if k != len(passos):
                raise SemProva('passos de %s nao sao contiguos a partir de 0 (esperado %d, veio %d)' % (caminho, len(passos), k))
            if am < 0 or not all(math.isfinite(x) for x in (t1, t2, mg)):
                raise SemProva('passo %d de %s com id negativo ou campo nao finito' % (k, caminho))
            if t1 < t2 or mg < 0 or abs(mg - (t1 - t2)) > tol:
                raise SemProva('passo %d de %s: top1/top2/margem incoerentes (%g, %g, %g)' % (k, caminho, t1, t2, mg))
            passos.append(dict(argmax=am, top1=t1, top2=t2, margem=mg))
    if prompt is None:
        raise SemProva('ids sem prompt_ids: ' + caminho)
    if len(passos) != n_exigido:
        raise SemProva('%s tem %d passos, o criterio exige %d' % (caminho, len(passos), n_exigido))
    return prompt, passos


def confere_ids_com_logits(rotulo, passo, lg, tol, s):
    """O argmax e top1 do ids.txt tem de ser coerentes com o result_output do mesmo passo (dentro da serializacao)."""
    mx = float(lg.max())
    if lg[passo['argmax']] < mx - tol if passo['argmax'] < lg.shape[0] else True:
        raise SemProva('%s: argmax do ids.txt (passo %d) incoerente com os logits' % (rotulo, s))
    if abs(passo['top1'] - mx) > tol:
        raise SemProva('%s: top1 do ids.txt (passo %d) incoerente com os logits' % (rotulo, s))


def le_topk(d, s, il, n_tok, n_exp, rotulo):
    nome = 's%d-ffn_moe_topk-%d' % (s, il)
    ne, t = le_tensor(d, nome, 'i32')
    if ne[0] != 8 or ne[1] != n_tok or ne[2] != 1 or ne[3] != 1:
        raise SemProva('%s (%s): forma %s, esperado [8, %d, 1, 1]' % (nome, rotulo, ne, n_tok))
    t = t.reshape(n_tok, 8)
    if t.min() < 0 or t.max() >= n_exp:
        raise SemProva('%s (%s): id de expert fora de [0, %d)' % (nome, rotulo, n_exp))
    if any(len(set(r.tolist())) != 8 for r in t):
        raise SemProva('%s (%s): ids de expert repetidos num token' % (nome, rotulo))
    return t


def top2(v):
    i = np.argsort(-v, kind='stable')[:2]          # empate fica com o id menor (sort estavel sobre indices crescentes)
    return int(i[0]), float(v[i[0]]), float(v[i[1]])


# ----------------------------------------------------------------------------------------------------------------------------------
# analise

def analisa(a):
    K, lim, lim_lg = le_criterio(a.criterio, a.desvio)
    modo = a.modo
    prompt_r, passos_r = le_ids(os.path.join(a.ref, 'ids.txt'), K['tol_ids'], K['n_passos'])
    prompt_m, passos_m = le_ids(os.path.join(a.motor, 'ids.txt'), K['tol_ids'], K['n_passos'])
    if prompt_r != prompt_m:
        raise SemProva('prompt_ids do motor diferente do da referencia')
    if len(passos_r) != len(passos_m) or not passos_r:
        raise SemProva('numero de passos diferente (ref %d, motor %d)' % (len(passos_r), len(passos_m)))
    n_passos = len(passos_r)
    falhas = []          # (regra, detalhe)
    linhas_camada = []   # por camada: max l2 sobre passos
    por_passo = {}       # (camada, passo) -> (l2, abs)
    rot_dif = {}         # camada -> (tokens, conjunto diferente)
    for s in range(n_passos):
        for il in range(CAMADAS):
            ne_r, r = le_tensor(a.ref, 's%d-l_out-%d' % (s, il), 'f32')
            ne_m, m = le_tensor(a.motor, 's%d-l_out-%d' % (s, il), 'f32')
            if ne_r != ne_m:
                raise SemProva('forma de s%d-l_out-%d diferente (ref %s, motor %s)' % (s, il, ne_r, ne_m))
            if not np.isfinite(m).all():
                falhas.append(('NAO-FINITO', 's%d-l_out-%d do motor' % (s, il)))
                por_passo[(il, s)] = (float('inf'), float('inf'))
                continue
            if not np.isfinite(r).all():
                raise SemProva('NaN/Inf na referencia s%d-l_out-%d' % (s, il))
            d = m.astype(np.float64) - r.astype(np.float64)
            num = float(np.sqrt((d * d).sum()))
            den = float(np.sqrt((r.astype(np.float64) ** 2).sum()))
            l2 = (num / den) if den > 0 else (0.0 if num == 0 else float('inf'))
            ab = float(np.abs(d).max())
            por_passo[(il, s)] = (l2, ab)
            # roteamento: leitura OBRIGATORIA nos dois modos (ausente ou incoerente = SEM PROVA); a divergencia so reprova no emulado
            tr = le_topk(a.ref, s, il, ne_r[1], K['n_experts'], 'ref')
            tm = le_topk(a.motor, s, il, ne_r[1], K['n_experts'], 'motor')
            R, M = np.sort(tr, axis=1), np.sort(tm, axis=1)
            dif = int((R != M).any(axis=1).sum())
            t0, d0 = rot_dif.get(il, (0, 0))
            rot_dif[il] = (t0 + R.shape[0], d0 + dif)
    # decisao por camada
    for il in range(CAMADAS):
        pior = max(por_passo[(il, s)][0] for s in range(n_passos))
        pior_s = max(range(n_passos), key=lambda s: por_passo[(il, s)][0])
        ab = max(por_passo[(il, s)][1] for s in range(n_passos))
        if modo == 'emulado':
            ok = ab == 0.0
            if not ok:
                falhas.append(('EMULADO-NAO-EXATO', 'camada %d: abs max %.3e (o emulado exige erro 0)' % (il, ab)))
        else:
            ok = pior <= lim[il]
            if not ok:
                falhas.append(('CAMADA-ACIMA-DO-LIMITE', 'camada %d passo %d: L2 relativo %.6g > limite %.6g' % (il, pior_s, pior, lim[il])))
        linhas_camada.append((il, pior, pior_s, ab, lim[il], ok))
    # logits
    linhas_lg = []
    for s in range(n_passos):
        _, lr = le_tensor(a.ref, 's%d-result_output' % s, 'f32')
        _, lm = le_tensor(a.motor, 's%d-result_output' % s, 'f32')
        lr, lm = lr.reshape(-1).astype(np.float64), lm.reshape(-1).astype(np.float64)
        if lr.shape != lm.shape:
            raise SemProva('logits do passo %d com tamanhos diferentes' % s)
        if not np.isfinite(lm).all():
            falhas.append(('NAO-FINITO', 'logits do passo %d do motor' % s))
            linhas_lg.append((s, float('inf'), float('inf'), -1, -1, 0.0, 0.0, 'NAO-FINITO'))
            continue
        if not np.isfinite(lr).all():
            raise SemProva('NaN/Inf nos logits da referencia, passo %d' % s)
        confere_ids_com_logits('referencia', passos_r[s], lr, K['tol_ids'], s)
        confere_ids_com_logits('motor', passos_m[s], lm, K['tol_ids'], s)
        d = lm - lr
        num, den = float(np.sqrt((d * d).sum())), float(np.sqrt((lr * lr).sum()))
        l2 = num / den if den > 0 else (0.0 if num == 0 else float('inf'))
        ab = float(np.abs(d).max())
        ar, r1, r2 = top2(lr)
        am, m1, m2 = top2(lm)
        mr, mm = r1 - r2, m1 - m2
        if modo == 'emulado':
            if ab != 0.0:
                falhas.append(('EMULADO-NAO-EXATO', 'logits do passo %d: abs max %.3e' % (s, ab)))
        elif l2 > lim_lg:
            falhas.append(('LOGITS-ACIMA-DO-LIMITE', 'passo %d: L2 relativo %.6g > limite %.6g' % (s, l2, lim_lg)))
        veredito = 'igual'
        if ar != am:
            teto = K['fator_margem'] * K['ruido_lg_abs']
            if modo == 'emulado':
                veredito = 'ARGMAX-DIVERGENTE'
                falhas.append(('ARGMAX-DIVERGENTE', 'passo %d (emulado exige argmax igual): ref %d, motor %d' % (s, ar, am)))
            elif mr <= teto and mm <= teto:
                veredito = 'aceito (quase-empate)'
            else:
                veredito = 'ARGMAX-FORA-DA-REGRA'
                falhas.append(('ARGMAX-FORA-DA-REGRA', 'passo %d: ref %d (margem %.4f), motor %d (margem %.4f), teto %.4f' % (s, ar, mr, am, mm, teto)))
        linhas_lg.append((s, l2, ab, ar, am, mr, mm, veredito))
    # roteamento estrito (so emulado)
    if modo == 'emulado':
        if sum(n for n, _ in rot_dif.values()) <= 0:
            raise SemProva('nenhum token-camada de roteamento comparado no estrito emulado')
        for il, (n, dif) in sorted(rot_dif.items()):
            if dif:
                falhas.append(('ROTEAMENTO-DIVERGENTE', 'camada %d: %d de %d tokens com top-8 diferente (o emulado exige igual)' % (il, dif, n)))
    # tempo: um registro por passo (sem duplicata), tokens = prompt no passo 0 e 1 nos decodes, segundos finitos >= 0
    reg = {}
    try:
        for l in open(os.path.join(a.motor, 'tempos.txt')):
            if not l.strip():
                continue
            p_, n_, t_ = l.split()
            p_, n_, t_ = int(p_), int(n_), float(t_)
            if p_ in reg:
                raise SemProva('tempos.txt com passo repetido: %d' % p_)
            reg[p_] = (n_, t_)
    except (OSError, ValueError):
        raise SemProva('tempos.txt ausente ou malformado')
    if sorted(reg) != list(range(n_passos)):
        raise SemProva('tempos.txt deve ter exatamente os passos 0..%d' % (n_passos - 1))
    for p_, (n_, t_) in reg.items():
        esperado = len(prompt_r) if p_ == 0 else 1
        if n_ != esperado:
            raise SemProva('tempos.txt passo %d: %d tokens, esperado %d' % (p_, n_, esperado))
        if not math.isfinite(t_) or t_ < 0:
            raise SemProva('tempos.txt passo %d: segundos invalidos (%r)' % (p_, t_))
    tot_s = sum(t for _, t in reg.values())
    tot_t = sum(n for n, _ in reg.values())
    s_tok = tot_s / tot_t
    teto_t = K['teto_emu'] if modo == 'emulado' else K['teto_f32']
    if not (s_tok <= teto_t):
        falhas.append(('TEMPO', '%.3f s/token > teto %.3f s/token' % (s_tok, teto_t)))
    # geracao livre
    livre = None
    alertas = []
    if a.livre_ref or a.livre_motor:
        if not (a.livre_ref and a.livre_motor):
            raise SemProva('--livre-ref e --livre-motor vao juntos')
        pr, sr = le_ids(a.livre_ref, K['tol_ids'], K['n_livre'])
        pm, sm = le_ids(a.livre_motor, K['tol_ids'], K['n_livre'])
        if pr != pm or pr != prompt_r:
            raise SemProva('prompt da geracao livre diferente')
        pos = next((i for i in range(K['n_livre']) if sr[i]['argmax'] != sm[i]['argmax']), None)
        if pos is None:
            livre = 'igual aos %d ids' % K['n_livre']
        else:
            teto = K['fator_margem'] * K['ruido_lg_abs']
            if sr[pos]['margem'] <= teto and sm[pos]['margem'] <= teto:
                livre = 'diverge no passo %d (ref %d, motor %d), quase-empate aceito (margens %.4f e %.4f <= %.4f); prefixo igual de %d ids' % (
                    pos, sr[pos]['argmax'], sm[pos]['argmax'], sr[pos]['margem'], sm[pos]['margem'], teto, pos)
            else:
                livre = 'diverge no passo %d FORA da regra (ref %d margem %.4f, motor %d margem %.4f, teto %.4f)' % (
                    pos, sr[pos]['argmax'], sr[pos]['margem'], sm[pos]['argmax'], sm[pos]['margem'], teto)
                falhas.append(('GERACAO-LIVRE', livre))
    # deriva com a posicao (so relato)
    if a.deriva:
        alertas = grava_deriva(a, n_passos, K, lim)
    return K, falhas, linhas_camada, linhas_lg, rot_dif, s_tok, livre, modo, alertas


def grava_deriva(a, n_passos, K, lim):
    """Passo 0, por token: L2 relativo do l_out de cada camada (token inteiro) e o maximo/media sobre as camadas, por posicao e por faixa.
    Referencia de norma zero: erro 0 so se o motor tambem for zero, senao infinito. Devolve a lista de ALERTAS DE DERIVA (nao reprovam):
    (1) para alguma camada N (0..38), o maximo por token numa faixa de posicao >= DERIVA_FAIXA_ALERTA excede k2 x l2_rel_token_max(N) (coluna do desvio-ii-b.tsv);
    (2) a media da coluna max_sobre_camadas na faixa 2048+ excede DERIVA_RAZAO_MEDIA x a da faixa 0-63."""
    por_tok = None
    for il in range(CAMADAS - 1):   # camada 39 so tem o ultimo token no passo 0
        ne_r, r = le_tensor(a.ref, 's0-l_out-%d' % il, 'f32')
        ne_m, m = le_tensor(a.motor, 's0-l_out-%d' % il, 'f32')
        if ne_r != ne_m:
            raise SemProva('forma de s0-l_out-%d diferente' % il)
        r = r.reshape(-1, r.shape[-1]).astype(np.float64)
        m = m.reshape(-1, m.shape[-1]).astype(np.float64)
        num = np.sqrt(((m - r) ** 2).sum(axis=1))
        den = np.sqrt((r ** 2).sum(axis=1))
        v = np.where(den > 0, num / np.where(den > 0, den, 1), np.where(num == 0, 0.0, np.inf))
        if por_tok is None:
            por_tok = np.zeros((CAMADAS - 1, v.shape[0]))
        por_tok[il] = v
    mx = por_tok.max(axis=0)
    me = por_tok.mean(axis=0)
    faixas = [0, 64, 256, 512, 1024, 2048, 1 << 30]
    n = mx.shape[0]
    alertas = []
    with open(a.deriva, 'w') as f:
        f.write('# deriva com a posicao, passo 0, l_out por token (L2 relativo do token; referencia de norma zero: 0 se o motor tambem e zero, senao inf); camadas 0..38\n')
        f.write('posicao\tmax_sobre_camadas\tmedia_sobre_camadas\tL03\tL15\tL26\tL35\tL38\n')
        for t in range(n):
            f.write('%d\t%.6e\t%.6e\t%.6e\t%.6e\t%.6e\t%.6e\t%.6e\n' % (t, mx[t], me[t], por_tok[3, t], por_tok[15, t], por_tok[26, t], por_tok[35, t], por_tok[38, t]))
        f.write('# resumo por faixa de posicao: faixa, media do max, maximo do max, media da media\n')
        for lo, hi in zip(faixas[:-1], faixas[1:]):
            if lo >= n:
                break
            sl = slice(lo, min(hi, n))
            f.write('# [%d,%d)\t%.6e\t%.6e\t%.6e\n' % (lo, min(hi, n), mx[sl].mean(), mx[sl].max(), me[sl].mean()))
            if lo >= K['deriva_faixa_alerta']:
                for il in range(CAMADAS - 1):
                    pico = float(por_tok[il, sl].max())
                    lt = K['k2'] * K['dtok']['L%02d' % il]
                    if pico > lt:
                        alertas.append('camada %d, faixa [%d,%d): maximo por token %.4g > k2 x l2_rel_token_max %.4g' % (il, lo, min(hi, n), pico, lt))
        if n > 2048:
            m_alta, m_baixa = float(mx[2048:].mean()), float(mx[0:min(64, n)].mean())
            if m_alta > K['deriva_razao'] * m_baixa:
                alertas.append('media da faixa 2048+ (%.4g) > %gx a da faixa 0-63 (%.4g)' % (m_alta, K['deriva_razao'], m_baixa))
        for al in alertas:
            f.write('# ALERTA DE DERIVA: %s\n' % al)
    return alertas


def relata(a, K, falhas, lc, ll, rot, s_tok, livre, modo, alertas):
    out = []
    out.append('# Analise G2 (%s)\n' % ('F32 contra llama.cpp' if modo == 'f32' else 'EMULADO contra llama.cpp, teste estrito'))
    out.append('Constantes: atol=%g k=%g k2=%g; fator da margem=%g; ruido abs dos logits=%g\n' % (K['atol'], K['k'], K['k2'], K['fator_margem'], K['ruido_lg_abs']))
    out.append('| camada | L2 rel (max sobre passos) | passo do pico | abs max | limite | razao L2/limite | veredito |\n|---|---|---|---|---|---|---|')
    for il, l2, ps, ab, lm, ok in lc:
        out.append('| %d | %.4e | %d | %.3e | %.4e | %.3f | %s |' % (il, l2, ps, ab, lm, (l2 / lm if lm else float('nan')), 'PASSA' if ok else 'REPROVA'))
    out.append('\n| passo | logits L2 rel | abs max | argmax ref | argmax motor | margem ref | margem motor | argmax |\n|---|---|---|---|---|---|---|---|')
    for s, l2, ab, ar, am, mr, mm, v in ll:
        out.append('| %d | %.4e | %.3e | %d | %d | %.4f | %.4f | %s |' % (s, l2, ab, ar, am, mr, mm, v))
    nt = sum(n for n, _ in rot.values())
    nd = sum(d for _, d in rot.values())
    out.append('\nRoteamento (informativo no F32; estrito no emulado): %d de %d tokens-camada com top-8 diferente.' % (nd, nt))
    out.append('Tempo: %.3f s por token.' % s_tok)
    if livre:
        out.append('Geracao livre: ' + livre)
    for al in alertas:
        out.append('ALERTA DE DERIVA (nao reprova; o Breno decide antes de qualquer uso do resultado): ' + al)
    out.append('')
    for r, d in falhas:
        out.append('REPROVA %s: %s' % (r, d))
    out.append('VEREDITO: ' + ('PASSA' if not falhas else 'REPROVA'))
    return '\n'.join(out) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--criterio', required=True)
    p.add_argument('--desvio', required=True)
    p.add_argument('--ref', required=True)
    p.add_argument('--motor', required=True)
    p.add_argument('--modo', choices=['f32', 'emulado'], default='f32')
    p.add_argument('--livre-ref')
    p.add_argument('--livre-motor')
    p.add_argument('--saida-md')
    p.add_argument('--saida-tsv')
    p.add_argument('--deriva')
    a = p.parse_args()
    try:
        K, falhas, lc, ll, rot, s_tok, livre, modo, alertas = analisa(a)
    except SemProva as e:
        print('SEM PROVA: %s' % e)
        return SEM_PROVA
    txt = relata(a, K, falhas, lc, ll, rot, s_tok, livre, modo, alertas)
    sys.stdout.write(txt)
    if a.saida_md:
        open(a.saida_md, 'w').write(txt)
    if a.saida_tsv:
        with open(a.saida_tsv, 'w') as f:
            f.write('camada\tl2_rel_max\tpasso_pico\tabs_max\tlimite\trazao\tveredito\n')
            for il, l2, ps, ab, lm, ok in lc:
                f.write('%d\t%.6e\t%d\t%.6e\t%.6e\t%.4f\t%s\n' % (il, l2, ps, ab, lm, l2 / lm, 'PASSA' if ok else 'REPROVA'))
    return REPROVA if falhas else PASSA


if __name__ == '__main__':
    sys.exit(main())
