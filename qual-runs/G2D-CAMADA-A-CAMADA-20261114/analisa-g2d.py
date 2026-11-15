#!/usr/bin/env python3
"""Analisador do criterio.txt do G2d (checagem camada a camada do motor F32 com a entrada de cada camada tirada do dump do llama.cpp).
Aplica as regras congeladas; nao escolhe limite nenhum. Reusa le_tensor/le_topk/le_ids/SemProva do analisa-g2.py congelado do G2 (importado, nao alterado).

Subcomandos:
  calibra --par REF:MOTOR [--par ...] --saida calib.tsv        tabela por camada (so p1 e p2): maior L2 relativo do tensor e maior L2 por token
  bloco   --calib calib.tsv                                    imprime as linhas @ (CALIB_L, CALIBTOK_L, LIMITE_L) calculadas pela formula
  aplica  --criterio criterio.txt --calib calib.tsv --ref DIR --motor DIR [--saida-md f] [--saida-tsv f] [--bandas f]
Codigos de saida: 0 PASSA, 3 REPROVA, 4 SEM PROVA (entrada ausente/malformada, forma diferente, criterio inconsistente).
Formato dos dumps: g1-dump (`s<passo>-l_out-<N>`, `s<passo>-ffn_moe_topk-<N>` com .raw e .shape; o motor tem ainda `ids.txt` so com `prompt_ids:`).
Camada 39 no passo 0: so o ultimo token, nos dois lados."""
import sys, os, re, math, hashlib, argparse, importlib.util
sys.dont_write_bytecode = True
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('analisa_g2', os.path.join(AQUI, '..', 'G2-CRITERIO-20261114', 'analisa-g2.py'))
G2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G2)
SemProva, le_tensor, le_topk, le_ids = G2.SemProva, G2.le_tensor, G2.le_topk, G2.le_ids

CAMADAS, PASSOS = 40, 5
PASSA, REPROVA, SEM_PROVA = 0, 3, 4
BANDAS = [(0, 64), (64, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 1 << 60)]


def nome_banda(b):
    return '%d-%s' % (b[0], '+' if b[1] >= 1 << 60 else b[1] - 1)


def n_tokens(s, il, n_prompt):
    if s == 0:
        return 1 if il == 39 else n_prompt
    return 1


def pos_tokens(s, il, n_prompt):
    """Posicoes absolutas dos tokens do tensor (passo 0: 0..n-1, ou so n-1 na camada 39; decode: n_prompt + s - 1)."""
    if s == 0:
        return [n_prompt - 1] if il == 39 else list(range(n_prompt))
    return [n_prompt + s - 1]


def prompt_do_motor(d):
    try:
        for l in open(os.path.join(d, 'ids.txt')).read().splitlines():
            if l.startswith('prompt_ids:'):
                v = [int(x) for x in l.split()[1:]]
                if v and min(v) >= 0:
                    return v
    except (OSError, ValueError):
        pass
    raise SemProva('ids.txt do motor ausente ou sem prompt_ids valido: ' + d)


# ----------------------------------------------------------------------------------------------------------------------------------
# metrica: L2 relativo (tensor inteiro do passo, por token, subconjuntos de tokens), roteamento

def razao_l2(num2, den2):
    """sqrt(soma num2) / sqrt(soma den2) (float64); ||ref|| = 0: 0 so se o erro tambem for zero, senao inf. Subconjunto vazio: None."""
    if len(num2) == 0:
        return None
    n, d = math.sqrt(float(np.sum(num2))), math.sqrt(float(np.sum(den2)))
    if d == 0.0:
        return 0.0 if n == 0.0 else math.inf
    return n / d


def le_l_out(d, s, il, n_esperado, rotulo):
    nome = 's%d-l_out-%d' % (s, il)
    ne, t = le_tensor(d, nome, 'f32')
    if ne[1] != n_esperado or ne[2] != 1 or ne[3] != 1:
        raise SemProva('%s (%s): forma %s, esperado [D, %d, 1, 1]' % (nome, rotulo, ne, n_esperado))
    return ne[0], t.reshape(n_esperado, ne[0])


def compara(ref, motor, n_experts=128):
    """Compara as 40 camadas x 5 passos. Devolve (n_prompt, tabela). tabela[(il, s)] = dict(num2, den2 (por token, float64), tok (L2 por token), pos, swaps (bool por
    token: top-8 do motor, como conjunto, diferente do do dump), absmax, finito, l2_tudo (todos os tokens), l2_sem (so tokens sem troca; None se nao ha)."""
    ids_ref, _ = le_ids(os.path.join(ref, 'ids.txt'), 1e-3, PASSOS)
    ids_mot = prompt_do_motor(motor)
    if ids_ref != ids_mot:
        raise SemProva('prompt_ids do motor difere do da referencia')
    n_prompt = len(ids_ref)
    tab = {}
    for il in range(CAMADAS):
        for s in range(PASSOS):
            n = n_tokens(s, il, n_prompt)
            dr, r = le_l_out(ref, s, il, n, 'referencia')
            dm, m = le_l_out(motor, s, il, n, 'motor')
            if dr != dm:
                raise SemProva('s%d-l_out-%d: largura %d no motor, %d na referencia' % (s, il, dm, dr))
            if not np.isfinite(r).all():
                raise SemProva('NaN/Inf na referencia (s%d-l_out-%d)' % (s, il))
            tr = le_topk(ref, s, il, n, n_experts, 'referencia')
            tm = le_topk(motor, s, il, n, n_experts, 'motor')
            fin = bool(np.isfinite(m).all())
            swaps = np.array([set(a.tolist()) != set(b.tolist()) for a, b in zip(tm, tr)])
            if fin:
                r64, m64 = r.astype(np.float64), m.astype(np.float64)
                num2, den2 = ((m64 - r64) ** 2).sum(axis=1), (r64 * r64).sum(axis=1)
                tok = np.array([razao_l2(num2[i:i + 1], den2[i:i + 1]) for i in range(n)])
                ab = float(np.abs(m64 - r64).max())
                l2_tudo, l2_sem = razao_l2(num2, den2), razao_l2(num2[~swaps], den2[~swaps])
            else:
                num2 = den2 = np.zeros(n)
                tok, ab, l2_tudo, l2_sem = np.full(n, math.inf), math.inf, math.inf, math.inf
            tab[(il, s)] = dict(num2=num2, den2=den2, tok=tok, pos=pos_tokens(s, il, n_prompt), swaps=swaps, absmax=ab, finito=fin, l2_tudo=l2_tudo, l2_sem=l2_sem)
    return n_prompt, tab


# ----------------------------------------------------------------------------------------------------------------------------------
# calibracao (so p1 e p2) e criterio

def calibra(pares):
    por_camada = {il: dict(l2=0.0, caso='', passo=-1, tok=0.0, n=0) for il in range(CAMADAS)}
    troca_max = 0.0
    n_troca = 0
    for par in pares:
        ref, motor = par.split(':', 1)
        _, tab = compara(ref, motor)
        for (il, s), v in tab.items():
            if not v['finito']:
                raise SemProva('motor com NaN/Inf na calibracao (camada %d passo %d)' % (il, s))
            c = por_camada[il]
            if v['l2_sem'] is not None:
                c['n'] += 1
                if v['l2_sem'] > c['l2']:
                    c['l2'], c['caso'], c['passo'] = v['l2_sem'], os.path.basename(os.path.normpath(motor)), s
                if (~v['swaps']).any():
                    c['tok'] = max(c['tok'], float(v['tok'][~v['swaps']].max()))
            if v['swaps'].any():
                troca_max = max(troca_max, float(v['tok'][v['swaps']].max()))
                n_troca += int(v['swaps'].sum())
    if any(c['n'] == 0 for c in por_camada.values()):
        raise SemProva('camada sem nenhum token comparavel (sem troca de expert) na calibracao')
    return por_camada, troca_max, n_troca


def escreve_calib(caminho, res):
    por_camada, troca_max, n_troca = res
    with open(caminho, 'w') as f:
        f.write('# calibracao G2d (so p1 e p2): L2 relativo do l_out do motor F32 com entrada do dump, restrito aos tokens SEM troca de top-8, maximo sobre os passos e os dois casos\n')
        f.write('# l2_rel_token_max: maior L2 por token entre os tokens sem troca. troca_max: maior L2 por token entre os %d tokens-camada COM troca (p1+p2, todas as camadas)\n' % n_troca)
        f.write('camada\tl2_rel_max\tl2_rel_token_max\tcaso_do_pico\tpasso_do_pico\n')
        for il in range(CAMADAS):
            c = por_camada[il]
            f.write('L%02d\t%.9g\t%.9g\t%s\t%d\n' % (il, c['l2'], c['tok'], c['caso'], c['passo']))
        f.write('TROCA\t%.9g\n' % troca_max)


def le_calib(caminho):
    """Devolve (camada -> l2_rel_max, camada -> l2_rel_token_max, troca_max, sha256 do arquivo)."""
    try:
        raw = open(caminho, 'rb').read()
    except OSError as e:
        raise SemProva('tabela de calibracao ilegivel: %s' % e)
    l2, tok, troca = {}, {}, None
    for l in raw.decode().splitlines():
        if l.startswith('#') or l.startswith('camada') or not l.strip():
            continue
        t = l.split('\t')
        try:
            if t[0] == 'TROCA':
                troca = float(t[1])
                if not math.isfinite(troca) or troca < 0:
                    raise ValueError
                continue
            n = int(t[0][1:])
            a, b = float(t[1]), float(t[2])
        except (ValueError, IndexError):
            raise SemProva('linha invalida na calibracao: ' + l)
        if not (math.isfinite(a) and math.isfinite(b)) or a < 0 or b < 0:
            raise SemProva('valor invalido na calibracao: ' + l)
        l2[n], tok[n] = a, b
    if sorted(l2) != list(range(CAMADAS)) or troca is None:
        raise SemProva('a calibracao nao tem exatamente as camadas 0..39 e a linha TROCA')
    return l2, tok, troca, hashlib.sha256(raw).hexdigest()


def formula_limite(atol, k3, calib):
    return max(atol, k3 * calib)


def bloco(calib_path, atol=1e-6, k3=2.0):
    l2, tok, troca, sha = le_calib(calib_path)
    out = ['@CALIB_SHA256 ' + sha]
    out += ['@CALIB_L%02d %.9g' % (n, l2[n]) for n in range(CAMADAS)]
    out += ['@CALIBTOK_L%02d %.9g' % (n, tok[n]) for n in range(CAMADAS)]
    out += ['@LIMITE_L%02d %.9g' % (n, formula_limite(atol, k3, tok[n])) for n in range(CAMADAS)]
    out += ['@CALIB_TROCA %.9g' % troca, '@TETO_TROCA %.9g' % formula_limite(atol, k3, troca)]
    return '\n'.join(out) + '\n'


def le_criterio(caminho, caminho_calib):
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
    K = dict(atol=num('ATOL'), k3=num('K3'), k_tok=num('K_TOK'), faixa=int(num('FAIXA_ALERTA')))
    if K['atol'] <= 0 or K['k3'] <= 0 or K['k_tok'] <= 0:
        raise SemProva('ATOL/K3/K_TOK invalidos')
    for n, v in (('N_CAMADAS', CAMADAS), ('N_PASSOS', PASSOS)):
        if int(num(n)) != v:
            raise SemProva('%s do criterio diferente do analisador' % n)
    l2, tok, troca, sha = le_calib(caminho_calib)
    if sha != c.get('CALIB_SHA256'):
        raise SemProva('a tabela de calibracao nao e a congelada no criterio (sha256 diferente)')
    lim = {}
    for n in range(CAMADAS):
        if abs(l2[n] - num('CALIB_L%02d' % n)) > 1e-8 * max(1.0, l2[n]) + 5e-10:
            raise SemProva('CALIB_L%02d do criterio difere da tabela' % n)
        if abs(tok[n] - num('CALIBTOK_L%02d' % n)) > 1e-8 * max(1.0, tok[n]) + 5e-10:
            raise SemProva('CALIBTOK_L%02d do criterio difere da tabela' % n)
        lim[n] = formula_limite(K['atol'], K['k3'], tok[n])
        d = num('LIMITE_L%02d' % n)
        if abs(lim[n] - d) > 2e-9 + 1e-6 * lim[n]:
            raise SemProva('LIMITE_L%02d declarado (%g) difere do recalculado pela formula (%g): criterio inconsistente' % (n, d, lim[n]))
    if abs(troca - num('CALIB_TROCA')) > 1e-8 * max(1.0, troca) + 5e-10:
        raise SemProva('CALIB_TROCA do criterio difere da tabela')
    K['teto_troca'] = formula_limite(K['atol'], K['k3'], troca)
    if abs(K['teto_troca'] - num('TETO_TROCA')) > 2e-9 + 1e-6 * K['teto_troca']:
        raise SemProva('TETO_TROCA declarado difere do recalculado pela formula: criterio inconsistente')
    return K, lim, tok


# ----------------------------------------------------------------------------------------------------------------------------------

def analisa(a):
    K, lim, calib_tok = le_criterio(a.criterio, a.calib)
    n_prompt, tab = compara(a.ref, a.motor)
    falhas, camadas, relato_v2 = [], [], []
    for il in range(CAMADAS):
        pico, ps, ab, comparaveis = 0.0, -1, 0.0, 0
        for s in range(PASSOS):
            v = tab[(il, s)]
            if not v['finito']:
                falhas.append('NAO-FINITO: NaN/Inf no l_out da camada %d passo %d' % (il, s))
            if v['l2_sem'] is not None:
                comparaveis += 1
                if v['l2_sem'] > lim[il]:
                    falhas.append('CAMADA-ACIMA-DO-LIMITE: camada %d passo %d L2 relativo (tokens sem troca) %.4g > limite %.4g' % (il, s, v['l2_sem'], lim[il]))
                if v['l2_sem'] >= pico:
                    pico, ps = v['l2_sem'], s
            ab = max(ab, v['absmax'])
            if v['swaps'].any() and float(v['tok'][v['swaps']].max()) > K['teto_troca']:
                falhas.append('TOKEN-COM-TROCA-ACIMA-DO-TETO: camada %d passo %d L2 por token %.4g > teto %.4g' % (il, s, float(v['tok'][v['swaps']].max()), K['teto_troca']))
        if il >= 0 and (tab[(il, 0)]['tok'][~tab[(il, 0)]['swaps']] > lim[il]).any():
            v0 = tab[(il, 0)]
            sel = ~v0['swaps']
            i = int(np.argmax(np.where(sel, v0['tok'], -1)))
            msg = 'TOKEN-ACIMA-DO-LIMITE (regra v2): camada %d passo 0 posicao %d L2 por token (sem troca) %.4g > limite %.4g' % (il, v0['pos'][i], float(v0['tok'][i]), lim[il])
            (falhas if a.regra_token else relato_v2).append(msg)
        if comparaveis == 0:
            raise SemProva('camada %d sem nenhum token comparavel (todos com troca de expert)' % il)
        camadas.append((il, pico, ps, ab, lim[il]))
    # faixas de posicao (passo 0): so relato e alertas
    bandas, alertas, band_l2 = [], [], {}
    for il in range(CAMADAS):
        v = tab[(il, 0)]
        pos = np.array(v['pos'])
        for b in BANDAS:
            sel = (pos >= b[0]) & (pos < b[1])
            if not sel.any():
                continue
            sem = sel & ~v['swaps']
            tk = v['tok'][sem]
            l2s = razao_l2(v['num2'][sem], v['den2'][sem])
            l2t = razao_l2(v['num2'][sel], v['den2'][sel])
            bandas.append((il, nome_banda(b), int(sel.sum()), float(tk.max()) if len(tk) else float('nan'), float(tk.mean()) if len(tk) else float('nan'),
                           int(v['swaps'][sel].sum()), b[0], l2s, l2t))
            band_l2[(il, b)] = l2s
    for x in bandas:
        il, nb, n, tmax, tmed, swp, ini, l2s, l2t = x
        if il == CAMADAS - 1 or ini < K['faixa']:
            continue
        if tmax == tmax and tmax > K['k_tok'] * calib_tok[il]:
            alertas.append('ALERTA DE DERIVA-CAMADA (a): camada %d faixa %s maximo por token (sem troca) %.4g > %g x calibracao por token %.4g' % (il, nb, tmax, K['k_tok'], calib_tok[il]))
        if l2s is not None and l2s > lim[il]:
            alertas.append('ALERTA DE DERIVA-CAMADA (b): camada %d faixa %s L2 relativo da faixa (sem troca) %.4g > limite da camada %.4g' % (il, nb, l2s, lim[il]))
    return K, n_prompt, falhas, camadas, bandas, alertas, tab, lim, relato_v2


def relata(a, K, n_prompt, falhas, camadas, bandas, alertas, tab, lim, relato_v2):
    o = []
    o.append('# G2d: camada a camada, motor F32 com entrada do dump (criterio %s)' % os.path.basename(a.criterio))
    o.append('prompt: %d tokens; dump de referencia: %s; dump do motor: %s' % (n_prompt, a.ref, a.motor))
    o.append('')
    o.append('## Camadas (maior L2 relativo do tensor do passo, so tokens SEM troca de top-8, entre os 5 passos)')
    o.append('camada\tl2_rel_max\tpasso_pico\tabs_max(todos os tokens)\tlimite\trazao\tveredito')
    for il, l2, ps, ab, lm in camadas:
        o.append('%d\t%.6e\t%d\t%.6e\t%.6e\t%.4f\t%s' % (il, l2, ps, ab, lm, l2 / lm, 'PASSA' if l2 <= lm else 'REPROVA'))
    pior = max(camadas, key=lambda x: x[1] / x[4])
    o.append('maior razao L2/limite: %.4f (camada %d)' % (pior[1] / pior[4], pior[0]))
    mx_troca = max([float(v['tok'][v['swaps']].max()) for v in tab.values() if v['swaps'].any()] or [0.0])
    o.append('tokens com troca: maior L2 por token %.4e (teto %.4e)' % (mx_troca, K['teto_troca']))
    o.append('')
    o.append('## Roteamento (relato; nao reprova): tokens-camada com top-8 diferente, passo 0 + decodes')
    tot = sum(len(v['swaps']) for v in tab.values())
    sw = sum(int(v['swaps'].sum()) for v in tab.values())
    o.append('%d de %d tokens-camada com conjunto diferente' % (sw, tot))
    o.append('')
    o.append('## Faixas de posicao, passo 0, camadas 0..39 (relato): maximo por token (sem troca) e L2 da faixa; detalhe por camada em --bandas')
    por_banda = {}
    for il, nb, n, tmax, tmed, swp, ini, l2s, l2t in bandas:
        c = por_banda.setdefault((ini, nb), dict(max=0.0, il=-1, l2s=0.0, il2=-1, med=[], sw=0, n=0))
        if tmax == tmax and tmax > c['max']:
            c['max'], c['il'] = tmax, il
        if l2s is not None and l2s > c['l2s']:
            c['l2s'], c['il2'] = l2s, il
        if tmed == tmed:
            c['med'].append(tmed)
        c['sw'] += swp
        c['n'] += n
    o.append('faixa\tmax_por_token(camada)\tmaior_L2_da_faixa(camada, razao ao limite)\tmedia_do_L2_por_token\ttrocas/tokens-camada')
    for (ini, nb), c in sorted(por_banda.items()):
        o.append('%s\t%.4e (%d)\t%.4e (%d, %.3f)\t%.4e\t%d/%d' % (nb, c['max'], c['il'], c['l2s'], c['il2'], c['l2s'] / lim[c['il2']] if c['il2'] >= 0 else 0.0,
                                                                float(np.mean(c['med'])) if c['med'] else float('nan'), c['sw'], c['n']))
    o.append('')
    if alertas:
        o.append('ALERTA DE DERIVA-CAMADA: SIM (nao reprova; diagnostico para o Breno), %d disparos:' % len(alertas))
        o += alertas
    else:
        o.append('ALERTA DE DERIVA-CAMADA: nao')
    o.append('')
    o.append('Regra v2 (token isolado do passo 0 contra limite(N)): %s' % ('ATIVA (so p4), reprova' if a.regra_token else 'INATIVA (relato, nao e veredito)'))
    if relato_v2:
        o.append('RELATO regra v2: %d camadas teriam violado:' % len(relato_v2))
        o += ['  ' + x for x in relato_v2]
    o.append('')
    if falhas:
        o.append('VEREDITO: REPROVA')
        o += ['  ' + f for f in falhas]
    else:
        o.append('VEREDITO: PASSA')
    return '\n'.join(o) + '\n'


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('calibra')
    c.add_argument('--par', action='append', required=True)
    c.add_argument('--saida', required=True)
    b = sub.add_parser('bloco')
    b.add_argument('--calib', required=True)
    ap = sub.add_parser('aplica')
    ap.add_argument('--criterio', required=True)
    ap.add_argument('--calib', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--motor', required=True)
    ap.add_argument('--saida-md')
    ap.add_argument('--saida-tsv')
    ap.add_argument('--bandas')
    ap.add_argument('--regra-token', action='store_true')
    a = p.parse_args()
    try:
        if a.cmd == 'calibra':
            escreve_calib(a.saida, calibra(a.par))
            return PASSA
        if a.cmd == 'bloco':
            sys.stdout.write(bloco(a.calib))
            return PASSA
        K, n_prompt, falhas, camadas, bandas, alertas, tab, lim, relato_v2 = analisa(a)
    except SemProva as e:
        print('SEM PROVA: %s' % e)
        return SEM_PROVA
    txt = relata(a, K, n_prompt, falhas, camadas, bandas, alertas, tab, lim, relato_v2)
    sys.stdout.write(txt)
    if a.saida_md:
        open(a.saida_md, 'w').write(txt)
    if a.saida_tsv:
        with open(a.saida_tsv, 'w') as f:
            f.write('camada\tl2_rel_max\tpasso_pico\tabs_max\tlimite\trazao\tveredito\n')
            for il, l2, ps, ab, lm in camadas:
                f.write('%d\t%.6e\t%d\t%.6e\t%.6e\t%.4f\t%s\n' % (il, l2, ps, ab, lm, l2 / lm, 'PASSA' if l2 <= lm else 'REPROVA'))
    if a.bandas:
        with open(a.bandas, 'w') as f:
            f.write('camada\tfaixa\ttokens\tmax_L2_por_token(sem troca)\tmedia_L2_por_token(sem troca)\ttrocas_de_expert\tL2_da_faixa(sem troca)\tL2_da_faixa(todos)\n')
            for il, nb, n, tmax, tmed, swp, ini, l2s, l2t in bandas:
                f.write('%d\t%s\t%d\t%.6e\t%.6e\t%d\t%s\t%s\n' % (il, nb, n, tmax, tmed, swp, '%.6e' % l2s if l2s is not None else 'NA', '%.6e' % l2t))
    return REPROVA if falhas else PASSA


if __name__ == '__main__':
    sys.exit(main())
