#!/usr/bin/env python3
"""Gera o bloco de numeros do criterio.txt do G2 a partir de duas fontes e das tres constantes de engenharia.
Fontes: (1) RESULTADO.md da calibracao CPU x CUDA v2 (ruido OFICIAL por camada, coluna l2_rel, e dos logits); (2) desvio-ii-b.tsv (parcela (ii)(b)).
Uso: gera-bloco-limites.py <RESULTADO.md do v2> <desvio-ii-b.tsv> [atol k k2]   (padrao 1e-6 1 2). Imprime as linhas `@...` na ordem do criterio.txt.
limite(N) = max(atol, k * ruido(max(N, 26))) + k2 * desvio(N)."""
import sys, re, hashlib
sys.dont_write_bytecode = True
atol, k, k2 = (float(x) for x in (sys.argv[3:6] if len(sys.argv) >= 6 else (1e-6, 1, 2)))
md = open(sys.argv[1]).read()
ruido = {}
tab = md.split('## Ruido(i) por camada')[1].split('\n## ')[0]
for m in re.finditer(r'^\| (\d+) \| (\S+) \| (\S+) \| (\S+) \| (\S+) \|', tab, re.M):
    ruido[int(m.group(1))] = float(m.group(4))          # coluna l2_rel
assert sorted(ruido) == list(range(26, 40)), sorted(ruido)
sec = md.split('## Ruido(i) dos logits')[1].split('##')[0]
lg_abs = float(re.search(r'abs_max: (\S+)', sec).group(1))
lg_l2 = float(re.search(r'\n- l2_rel: (\S+)', sec).group(1))
des = {}
for l in open(sys.argv[2]):
    if l.startswith('#') or l.startswith('alvo'):
        continue
    t = l.split('\t')
    des[t[0]] = float(t[1])
f = lambda x: '%.9g' % x
out = ['@ATOL %s' % f(atol), '@K %s' % f(k), '@K2 %s' % f(k2), '@RUIDO_LOGITS_L2 %s' % f(lg_l2), '@RUIDO_LOGITS_ABS %s' % f(lg_abs)]
for n in range(26, 40):
    out.append('@RUIDO_L%02d %s' % (n, f(ruido[n])))
out.append('@DESVIO_SHA256 %s' % hashlib.sha256(open(sys.argv[2], 'rb').read()).hexdigest())
for n in range(40):
    out.append('@DESVIO_L%02d %s' % (n, f(des['L%02d' % n])))
out.append('@DESVIO_LOGITS %s' % f(des['logits']))
for n in range(40):
    r = ruido[max(n, 26)]
    out.append('@LIMITE_L%02d %s' % (n, f(max(atol, k * r) + k2 * des['L%02d' % n])))
out.append('@LIMITE_LOGITS %s' % f(max(atol, k * lg_l2) + k2 * des['logits']))
print('\n'.join(out))
