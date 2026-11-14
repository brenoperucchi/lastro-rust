#!/usr/bin/env python3
"""[v2, congelado em criterio-v2.txt] Calibracao (i): compara dumps do g1-dump em CUDA parcial com os dumps CPU do G-1 e mede o ruido entre backends.
Uso: python3 -I -B analisa-calibracao.py --saida PASTA [--camadas 40] [--passos 4]
        --par ROTULO DUMP_REF DUMP_CUDA PRIMEIRA_CAMADA_NA_GPU   (repetivel; 99 = nenhuma camada na GPU, portao bit a bit)
        [--oficial ROTULO[,ROTULO...]]                          (pares que entram no ruido(i) oficial)
        [--det NOME DUMP_A DUMP_B ROTULO_QUE_ENTRA_SE_DIFERIR]  (repetivel; determinismo da mesma configuracao CUDA)
Grava RESULTADO.md e resultado.tsv em PASTA. A camada de fronteira (primeira camada na GPU - 1) e ZONA DE TRANSICAO: fora do teste exato, com limite fixo (LIM_FRONTEIRA), relatada a parte e fora do ruido oficial.
Codigos: 0 completo, 3 REPROVA (nao finito, CPU nao identico, fronteira acima do limite, portao diferente),
4 SEM PROVA (dump invalido, incompleto, tipo ou tamanho errado, contexto diferente). Definicoes em criterio.txt (congelado)."""
import sys, os, re, argparse, math
sys.dont_write_bytecode = True
import numpy as np

LIM_FRONTEIRA = 1e-6   # criterio-v2.txt item 3: rel_ref e l2_rel_token_max (e pesos do roteamento) da camada de fronteira
TS = {'f32': 4, 'i32': 4}
DT = {'f32': '<f4', 'i32': '<i4'}
class Invalido(Exception): pass

def le_shape(d, nome):
    p = os.path.join(d, nome + '.shape')
    if not os.path.isfile(p): raise Invalido('falta %s.shape em %s' % (nome, os.path.basename(d.rstrip('/'))))
    m = re.fullmatch(r'type=(\S+) ne=(\d+),(\d+),(\d+),(\d+) nb=(\d+),(\d+),(\d+),(\d+) bytes=(\d+)\s*', open(p).read())
    if not m: raise Invalido('descritor invalido: ' + nome)
    g = m.groups(); return g[0], [int(x) for x in g[1:5]], [int(x) for x in g[5:9]], int(g[9])

def le_tensor(d, nome):
    """(tipo, ne, ndarray float64/int64 de forma (ne3,ne2,ne1,ne0)) lido pelos strides; recusa qualquer incoerencia."""
    ty, ne, nb, by = le_shape(d, nome)
    if ty not in TS: raise Invalido('%s: tipo %s nao suportado' % (nome, ty))
    p = os.path.join(d, nome + '.raw')
    if not os.path.isfile(p): raise Invalido('falta %s.raw' % nome)
    raw = open(p, 'rb').read()
    if len(raw) != by: raise Invalido('%s: raw tem %d bytes, shape declara %d' % (nome, len(raw), by))
    if min(ne) < 1 or nb[0] != TS[ty]: raise Invalido('%s: dimensoes ou nb0 invalidos' % nome)
    if by != TS[ty] + sum((ne[i] - 1) * nb[i] for i in range(4)): raise Invalido('%s: bytes incoerente com ne/nb' % nome)
    a = np.ndarray(shape=(ne[3], ne[2], ne[1], ne[0]), dtype=DT[ty], buffer=raw, strides=(nb[3], nb[2], nb[1], nb[0]))
    return ty, ne, a.astype(np.float64 if ty == 'f32' else np.int64)

def le_ids(d):
    p = os.path.join(d, 'ids.txt')
    if not os.path.isfile(p): raise Invalido('falta ids.txt em ' + os.path.basename(d.rstrip('/')))
    prompt = None; passos = {}
    for ln in open(p):
        if ln.startswith('prompt_ids:'): prompt = [int(x) for x in ln.split(':', 1)[1].split()]
        else:
            m = re.fullmatch(r'step (\d+) argmax (\d+) top1 (\S+) top2 (\S+) margin (\S+)\s*', ln)
            if m: passos[int(m.group(1))] = (int(m.group(2)), float(m.group(5)))
    if prompt is None: raise Invalido('ids.txt sem prompt_ids')
    return prompt, passos

def razao(num, den):
    if den == 0: return 0.0 if num == 0 else math.inf
    return num / den

def metricas(r, c):
    """r, c: arrays float64 de mesma forma; devolve dict (cada linha = um token = ultimo eixo)."""
    r2 = r.reshape(-1, r.shape[-1]); c2 = c.reshape(-1, c.shape[-1]); d = c2 - r2
    am = float(np.max(np.abs(d))); rm = float(np.max(np.abs(r2)))
    nd = np.sqrt((d * d).sum(axis=1)); nr = np.sqrt((r2 * r2).sum(axis=1))
    l2t = max(razao(float(a), float(b)) for a, b in zip(nd, nr))
    return dict(abs_max=am, rel_ref=razao(am, rm), l2_rel=razao(float(np.sqrt((d * d).sum())), float(np.sqrt((r2 * r2).sum()))),
                l2_rel_token_max=l2t, ref_absmax=rm, n=int(r.size))

def acum(dic, chave, v, info):
    if chave not in dic or not (v <= dic[chave][0]): dic[chave] = (v, ' '.join(str(x) for x in info))

def iguais(a, b): return a.shape == b.shape and np.array_equal(a, b, equal_nan=False)

def analisa_par(rot, ref, cu, K, L, S, R):
    """Devolve (linhas_tsv, resumo dict). Dispara Invalido (SEM PROVA) em qualquer incoerencia estrutural."""
    linhas = []; naofin = []; cpu_dif = []; rota = []; logits = []; front = []; front_viol = []
    B = K - 1 if 1 <= K <= L else None   # camada de fronteira
    pr_r, id_r = le_ids(ref); pr_c, id_c = le_ids(cu)
    if pr_r != pr_c: raise Invalido('%s: prompt_ids diferentes entre referencia e CUDA' % rot)
    for s in range(S + 1):
        if s not in id_r or s not in id_c: raise Invalido('%s: ids.txt sem o passo %d' % (rot, s))
    # contexto igual em todos os passos (sequencia forcada): a entrada de cada passo tem de ser bit a bit a mesma
    for s in range(S + 1):
        _, _, er = le_tensor(ref, 's%d-model.input_embed' % s); _, _, ec = le_tensor(cu, 's%d-model.input_embed' % s)
        if not iguais(er, ec): raise Invalido('%s: entrada (embedding) do passo %d difere: contextos diferentes, passos nao comparaveis' % (rot, s))
    for s in range(S + 1):
        for l in range(L):
            reg = 'gpu' if l >= K else ('fronteira' if l == B else 'cpu')
            # l_out
            nome = 's%d-l_out-%d' % (s, l)
            ty, ne, r = le_tensor(ref, nome); ty2, ne2, c = le_tensor(cu, nome)
            if ty != 'f32' or ty2 != 'f32': raise Invalido('%s: %s tem de ser f32 (ref %s, cuda %s)' % (rot, nome, ty, ty2))
            if ne != ne2: raise Invalido('%s: %s com ne diferente (ref %s, cuda %s)' % (rot, nome, ne, ne2))
            nf = int((~np.isfinite(c)).sum())
            if nf: naofin.append('%s %s: %d valores nao finitos' % (rot, nome, nf))
            if not np.isfinite(r).all(): raise Invalido('%s: referencia com valor nao finito em %s' % (rot, nome))
            if nf: m = dict(abs_max=math.nan, rel_ref=math.nan, l2_rel=math.nan, l2_rel_token_max=math.nan, ref_absmax=float(np.max(np.abs(r))), n=int(r.size))
            else: m = metricas(r, c)
            linhas.append((rot, nome, s, reg, m, nf))
            if reg == 'cpu' and (nf or m['abs_max'] != 0): cpu_dif.append('%s %s (camada de CPU diferente da referencia CPU)' % (rot, nome))
            if reg == 'fronteira':
                front.append((rot, nome, s, m, nf))
                if nf: front_viol.append('%s %s: valores nao finitos na camada de fronteira' % (rot, nome))
                elif not (m['rel_ref'] <= LIM_FRONTEIRA and m['l2_rel_token_max'] <= LIM_FRONTEIRA):
                    front_viol.append('%s %s: rel_ref %s / l2_rel_token_max %s acima do limite %s da camada de fronteira' % (rot, nome, fmt(m['rel_ref']), fmt(m['l2_rel_token_max']), fmt(LIM_FRONTEIRA)))
            # roteamento
            nt = 's%d-ffn_moe_topk-%d' % (s, l); nw = 's%d-ffn_moe_weights-%d' % (s, l); nn = 's%d-ffn_moe_weights_norm-%d' % (s, l)
            tr = le_tensor(ref, nt); tc = le_tensor(cu, nt); wr = le_tensor(ref, nw); wc = le_tensor(cu, nw); nr_ = le_tensor(ref, nn); nc_ = le_tensor(cu, nn)
            if tr[0] != 'i32' or tc[0] != 'i32': raise Invalido('%s: %s tem de ser i32' % (rot, nt))
            for a, b, nm in ((wr, wc, nw), (nr_, nc_, nn)):
                if a[0] != 'f32' or b[0] != 'f32': raise Invalido('%s: %s tem de ser f32' % (rot, nm))
            if not (tr[1] == tc[1] and wr[1] == wc[1] and nr_[1] == nc_[1]): raise Invalido('%s: formato do roteamento difere na camada %d passo %d' % (rot, l, s))
            T = tr[1][1]
            if tr[1][0] != 8 or wr[1][:2] != [1, 8] or wr[1][2] != T or nr_[1][:2] != [8, T]: raise Invalido('%s: formato inesperado do roteamento (%s %s)' % (rot, nt, tr[1]))
            ir = tr[2].reshape(T, 8); ic = tc[2].reshape(T, 8); pw = wr[2].reshape(T, 8); qw = wc[2].reshape(T, 8)
            nwr = nr_[2].reshape(T, 8); nwc = nc_[2].reshape(T, 8)
            for nm, arr in ((nw, qw), (nn, nwc)):
                if not np.isfinite(arr).all(): naofin.append('%s %s: valores nao finitos' % (rot, nm))
            if not (np.isfinite(pw).all() and np.isfinite(nwr).all()): raise Invalido('%s: pesos da referencia nao finitos (camada %d passo %d)' % (rot, l, s))
            rr = dict(camada=l, passo=s, tokens=T, conj_dif=0, ordem_dif=0, quase_empate=0, larga=0, peso_norm_abs=0.0, peso_norm_rel=0.0, bit=True)
            fin = bool(np.isfinite(qw).all() and np.isfinite(nwc).all())
            rr['bit'] = bool(iguais(ir, ic) and iguais(pw, qw) and iguais(nwr, nwc))
            if l == B and fin:
                for t in range(T):
                    if set(int(x) for x in ir[t]) != set(int(x) for x in ic[t]): front_viol.append('%s %s: top-8 diferente na camada de fronteira (token %d)' % (rot, nt, t)); continue
                    for ar_, ac_, idr, idc, nm in ((pw, qw, ir, ic, nw), (nwr, nwc, ir, ic, nn)):
                        dr = {int(e): float(p) for e, p in zip(idr[t], ar_[t])}; dc = {int(e): float(p) for e, p in zip(idc[t], ac_[t])}
                        rel = max(razao(abs(dr[e] - dc[e]), abs(dr[e])) for e in dr)
                        rr['peso_norm_rel'] = max(rr['peso_norm_rel'], rel) if nm == nn else rr['peso_norm_rel']
                        if not (rel <= LIM_FRONTEIRA): front_viol.append('%s %s: peso do roteamento com erro relativo %s acima do limite na camada de fronteira (token %d)' % (rot, nm, fmt(rel), t))
            elif l == B and not fin: front_viol.append('%s camada de fronteira %d passo %d: pesos do roteamento nao finitos' % (rot, l, s))
            for t in range(T):
                sr = set(int(x) for x in ir[t]); sc = set(int(x) for x in ic[t])
                if len(sr) != 8 or len(sc) != 8: raise Invalido('%s: top-8 com ids repetidos (camada %d passo %d token %d)' % (rot, l, s, t))
                if sr != sc:
                    rr['conj_dif'] += 1
                    pr = {int(e): float(p) for e, p in zip(ir[t], pw[t])}; pc = {int(e): float(p) for e, p in zip(ic[t], qw[t])}
                    comum = sr & sc
                    ruido_p = max((abs(pr[e] - pc[e]) for e in comum), default=math.inf)
                    out_r = sorted((pr[e] for e in sr - sc), reverse=True); in_c = sorted((pc[e] for e in sc - sr), reverse=True)
                    ok = fin and all(abs(a - b) <= 2 * ruido_p for a, b in zip(out_r, in_c))
                    rr['quase_empate' if ok else 'larga'] += 1
                elif [int(x) for x in ir[t]] != [int(x) for x in ic[t]]: rr['ordem_dif'] += 1
                if fin:
                    dr = {int(e): float(p) for e, p in zip(ir[t], nwr[t])}; dc = {int(e): float(p) for e, p in zip(ic[t], nwc[t])}
                    for e in sr & sc:
                        a = abs(dr[e] - dc[e]); rr['peso_norm_abs'] = max(rr['peso_norm_abs'], a); rr['peso_norm_rel'] = max(rr['peso_norm_rel'], razao(a, abs(dr[e])))
            if l < K and l != B and not rr['bit']: cpu_dif.append('%s %s/%s (roteamento de camada de CPU diferente da referencia CPU)' % (rot, nt, nw))
            rota.append(rr)
        # logits
        nome = 's%d-result_output' % s
        ty, ne, r = le_tensor(ref, nome); ty2, ne2, c = le_tensor(cu, nome)
        if ty != 'f32' or ty2 != 'f32': raise Invalido('%s: %s tem de ser f32 (ref %s, cuda %s)' % (rot, nome, ty, ty2))
        if ne != ne2: raise Invalido('%s: %s com ne diferente' % (rot, nome))
        nf = int((~np.isfinite(c)).sum())
        if nf: naofin.append('%s %s: %d valores nao finitos' % (rot, nome, nf))
        if not np.isfinite(r).all(): raise Invalido('%s: referencia com valor nao finito em %s' % (rot, nome))
        rv = r.reshape(-1); cv = c.reshape(-1)
        ar = int(np.argmax(rv)); ac = int(np.argmax(cv)) if not nf else -1
        if id_r[s][0] != ar: raise Invalido('%s: ids.txt da referencia incoerente com os logits no passo %d' % (rot, s))
        if not nf and id_c[s][0] != ac: raise Invalido('%s: ids.txt do CUDA incoerente com os logits no passo %d' % (rot, s))
        m = metricas(r, c) if not nf else dict(abs_max=math.nan, rel_ref=math.nan, l2_rel=math.nan, l2_rel_token_max=math.nan, ref_absmax=float(np.max(np.abs(r))), n=int(r.size))
        mr = float(np.sort(rv)[-1] - np.sort(rv)[-2]); mc = float(np.sort(cv)[-1] - np.sort(cv)[-2]) if not nf else math.nan
        expl = (ar == ac) or (not nf and mr <= 2 * m['abs_max'])
        logits.append(dict(passo=s, argmax_ref=ar, argmax_cuda=ac, igual=(ar == ac), margem_ref=mr, margem_cuda=mc, divergencia_explicada=bool(expl), **m))
        linhas.append((rot, nome, s, 'gpu' if K < 99 else 'cpu', m, nf))
        if K >= 99 and (nf or m['abs_max'] != 0): cpu_dif.append('%s %s (portao: logits diferentes da referencia CPU)' % (rot, nome))
    return linhas, dict(naofin=naofin, cpu_dif=cpu_dif, rota=rota, logits=logits, front=front, front_viol=front_viol, B=B)

def bytes_dir(d):
    return {f: open(os.path.join(d, f), 'rb').read() for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f))}

def determinismo(a, b):
    A = bytes_dir(a); B = bytes_dir(b)
    if set(A) != set(B): raise Invalido('determinismo: conjuntos de arquivos diferentes (%d x %d)' % (len(A), len(B)))
    # ids.txt entra: dois dumps da mesma configuracao tem de coincidir tambem nos argmax e margens impressos
    dif = [f for f in A if A[f] != B[f]]
    return dict(n=len(A), dif=dif, identico=not dif)

def fmt(x):
    if isinstance(x, float):
        if math.isnan(x): return 'NaN'
        if math.isinf(x): return 'inf'
        return '%.9g' % x
    return str(x)

def main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument('--saida', required=True); ap.add_argument('--camadas', type=int, default=40); ap.add_argument('--passos', type=int, default=4)
    ap.add_argument('--par', nargs=4, action='append', default=[], metavar=('ROTULO', 'REF', 'CUDA', 'K')); ap.add_argument('--oficial', default='')
    ap.add_argument('--det', nargs=4, action='append', default=[], metavar=('NOME', 'A', 'B', 'ENTRA'))
    a = ap.parse_args(argv)
    if not a.par: print('nenhum --par', file=sys.stderr); return 2
    os.makedirs(a.saida, exist_ok=True)
    tsv = []; res = {}; sem_prova = []; reprova = []
    for rot, ref, cu, k in a.par:
        try:
            ln, rs = analisa_par(rot, ref, cu, int(k), a.camadas, a.passos, rot); tsv += ln; res[rot] = (int(k), ln, rs)
            reprova += rs['naofin'] + ['CPU-NAO-IDENTICO ' + x for x in rs['cpu_dif']] + ['FRONTEIRA-ACIMA-DO-LIMITE ' + x for x in rs['front_viol']]
        except Invalido as e: sem_prova.append('%s: %s' % (rot, e))
    dets = []
    for nome, da, db, entra in a.det:
        try: dets.append((nome, determinismo(da, db), entra))
        except Invalido as e: sem_prova.append('%s: %s' % (nome, e))
    oficiais = [x for x in a.oficial.split(',') if x]
    for nome, d, entra in dets:
        if not d['identico'] and entra and entra not in oficiais: oficiais.append(entra)
    for o in oficiais:
        if o not in res: sem_prova.append('oficial %s sem analise valida' % o)
    # ---- TSV
    with open(os.path.join(a.saida, 'resultado.tsv'), 'w') as f:  # regiao: cpu (exato), fronteira (limite), gpu
        f.write('rotulo\ttensor\tpasso\tregiao\tabs_max\trel_ref\tl2_rel\tl2_rel_token_max\tref_absmax\tn\tnao_finitos\n')
        for rot, nome, s, reg, m, nf in tsv:
            f.write('\t'.join([rot, nome, str(s), reg, fmt(m['abs_max']), fmt(m['rel_ref']), fmt(m['l2_rel']), fmt(m['l2_rel_token_max']), fmt(m['ref_absmax']), str(m['n']), str(nf)]) + '\n')
    # ---- ruido oficial por camada e global (maximo sobre pares oficiais, passos e tokens)
    ofs = [o for o in oficiais if o in res]; por_camada = {}; glob = {}; logit_max = {}
    for o in ofs:
        for rot, nome, s, reg, m, nf in res[o][1]:
            mm = re.fullmatch(r's\d+-l_out-(\d+)', nome)
            for chave in ('abs_max', 'rel_ref', 'l2_rel', 'l2_rel_token_max'):
                v = m[chave]
                if mm:
                    l = int(mm.group(1))
                    if res[o][0] <= l: acum(por_camada.setdefault(l, {}), chave, v, (o, s)); acum(glob, chave, v, (o, nome, s))   # oficial: so camadas >= K (a fronteira K-1 fica de fora)
                else: acum(logit_max, chave, v, (o, nome))
    ruido_zero = bool(ofs) and all(v[0] == 0 for d in por_camada.values() for v in d.values()) and all(v[0] == 0 for v in logit_max.values())
    # ---- MD
    md = ['# Resultado da calibracao (i): CPU x CUDA parcial', '', 'Pares analisados: ' + ', '.join('%s (primeira camada na GPU: %s)' % (r, v[0]) for r, v in res.items()), 'Ruido oficial (maximo sobre): ' + (', '.join(ofs) or '(nenhum)'), '']
    if reprova: md += ['## REPROVA'] + ['- ' + x for x in reprova] + ['']
    if sem_prova: md += ['## SEM PROVA'] + ['- ' + x for x in sem_prova] + ['']
    md += ['## Determinismo (mesma configuracao CUDA duas vezes)']
    for nome, d, entra in dets: md.append('- %s: %s (%d arquivos%s)' % (nome, 'IDENTICO bit a bit' if d['identico'] else 'DIFERENTE em %d arquivos (entra no ruido oficial: %s)' % (len(d['dif']), entra), d['n'], '' if d['identico'] else '; primeiros: ' + ', '.join(d['dif'][:6])))
    if not dets: md.append('- (nao pedido)')
    md += ['', '## Ruido(i) global (camadas na GPU, max sobre passos e tokens; l_out)']
    for chave in ('abs_max', 'rel_ref', 'l2_rel', 'l2_rel_token_max'): md.append('- %s: %s %s' % (chave, fmt(glob.get(chave, (0.0, None))[0]), glob.get(chave, (0, None))[1] or ''))
    md += ['', '## Ruido(i) dos logits (max sobre passos)']
    for chave in ('abs_max', 'rel_ref', 'l2_rel', 'l2_rel_token_max'): md.append('- %s: %s %s' % (chave, fmt(logit_max.get(chave, (0.0, None))[0]), logit_max.get(chave, (0, None))[1] or ''))
    if ruido_zero: md += ['', '**Ruido zero em todas as metricas dos pares oficiais.**']
    md += ['', '## Ruido(i) por camada (l_out, camadas >= primeira na GPU; max sobre passos e tokens dos pares oficiais; a camada de fronteira NAO entra)', '', '| camada | abs_max | rel_ref | l2_rel | l2_rel_token_max | pico em (par, passo) |', '|---|---|---|---|---|---|']
    for l in sorted(por_camada):
        d = por_camada[l]; md.append('| %d | %s | %s | %s | %s | %s |' % (l, fmt(d['abs_max'][0]), fmt(d['rel_ref'][0]), fmt(d['l2_rel'][0]), fmt(d['l2_rel_token_max'][0]), d['abs_max'][1] or ''))
    md += ['', '## Camada de fronteira (zona de transicao; INFORMATIVA, fora do ruido oficial; limite rel_ref e l2_rel_token_max <= %s, sem NaN/Inf)' % fmt(LIM_FRONTEIRA), '']
    algum = False
    for rot, (k, ln, rs) in res.items():
        if rs['B'] is None: continue
        algum = True; fr = rs['front']
        md.append('- %s (camada %d): max abs_max %s, max rel_ref %s, max l2_rel_token_max %s; passos com diferenca: %s; %s' % (rot, rs['B'], fmt(max(m['abs_max'] for _, _, _, m, _ in fr)), fmt(max(m['rel_ref'] for _, _, _, m, _ in fr)),
              fmt(max(m['l2_rel_token_max'] for _, _, _, m, _ in fr)), ','.join(str(s) for _, _, s, m, _ in fr if m['abs_max'] != 0) or 'nenhum', 'DENTRO do limite' if not rs['front_viol'] else 'ACIMA do limite (REPROVA)'))
    if not algum: md.append('- (nenhum par com camada de fronteira)')
    for rot, (k, ln, rs) in res.items():
        md += ['', '## %s: logits por passo' % rot, '', '| passo | argmax ref | argmax cuda | margem ref | margem cuda | abs_max | rel_ref | l2_rel | divergencia explicada pelo erro dos logits |', '|---|---|---|---|---|---|---|---|---|']
        for g in rs['logits']: md.append('| %d | %d | %d | %s | %s | %s | %s | %s | %s |' % (g['passo'], g['argmax_ref'], g['argmax_cuda'], fmt(g['margem_ref']), fmt(g['margem_cuda']), fmt(g['abs_max']), fmt(g['rel_ref']), fmt(g['l2_rel']), 'n/a (igual)' if g['igual'] else ('sim' if g['divergencia_explicada'] else 'NAO')))
        tot = sum(r['tokens'] for r in rs['rota']); cd = sum(r['conj_dif'] for r in rs['rota']); od = sum(r['ordem_dif'] for r in rs['rota']); qe = sum(r['quase_empate'] for r in rs['rota']); lg = sum(r['larga'] for r in rs['rota'])
        md += ['', '## %s: roteamento (top-8 por camada, passo e token)' % rot, '', '- pares (camada,token) comparados: %d; conjunto diferente: %d (quase-empate: %d, divergencia larga: %d); so a ordem diferente: %d' % (tot, cd, qe, lg, od),
               '- erro maximo dos pesos normalizados nos experts comuns: abs %s, relativo %s' % (fmt(max((r['peso_norm_abs'] for r in rs['rota']), default=0.0)), fmt(max((r['peso_norm_rel'] for r in rs['rota']), default=0.0)))]
        pior = [r for r in rs['rota'] if r['conj_dif']]
        for r in pior[:20]: md.append('- camada %d passo %d: %d de %d tokens com conjunto diferente (quase-empate %d, larga %d)' % (r['camada'], r['passo'], r['conj_dif'], r['tokens'], r['quase_empate'], r['larga']))
    veredito = 'REPROVA' if reprova else ('SEM PROVA' if sem_prova else 'COMPLETO')
    md += ['', '## Veredito da analise: %s' % veredito, '']
    open(os.path.join(a.saida, 'RESULTADO.md'), 'w').write('\n'.join(md) + '\n')
    for x in reprova: print('REPROVA:', x)
    for x in sem_prova: print('SEM PROVA:', x)
    print('veredito analise:', veredito, '| ruido zero:' , ruido_zero)
    return 3 if reprova else (4 if sem_prova else 0)

if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
