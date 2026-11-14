#!/usr/bin/env python3
"""[v2, D1] Extrai do stderr do g1-dump com GGML_SCHED_DEBUG=2 (e -v) o backend que o scheduler do ggml deu a CADA no do trecho do shared expert das camadas pedidas.
Uso: python3 -I -B extrai-d1-sched.py ERR SAIDA.tsv CAMADA [CAMADA...]
Formato lido (ggml/src/ggml-backend.cpp, ggml_backend_sched_print_assignments, larguras fixas do printf):
  node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d: { %20.20s (%5.5s) [%5.5s %8.8s] }*   (op, nome, tamanho, backend, causa, fontes)
Os nomes saem TRUNCADOS em 20 caracteres (shared_expert_gate-25 vira shared_expert_gate-2, shared_expert_gate_sigmoid-25 vira shared_expert_gate_s), entao o sufixo
NAO identifica a camada: o trecho de cada camada B e tomado POR POSICAO, do no ffn_shexp-B ate o no ffn_out-B (inclusive), listando todos os nos com op, nome,
backend e causa, mais o backend das fontes de ffn_shexp_gated-B. Cada grafo impresso comeca em "## SPLIT #0". Informativo: nao entra no ruido oficial.
Grava o TSV (grafo, camada, pos, no, op, nome, backend, causa, fontes) e imprime o resumo do primeiro e do ultimo grafo. Sai com 1 se nao achou nenhum trecho."""
import sys, re, collections
sys.dont_write_bytecode = True
NO = re.compile(r'node #\s*(\d+) \((.{10})\): (.{20}) \((.{5})\) \[(.{5}) (.{8})\] use=(\d+),c=(\d+):(.*)$')
FONTE = re.compile(r' (.{20}) \((.{5})\) \[(.{5}) (.{8})\]')
def le_grafos(err):
    g = -1; grafos = collections.OrderedDict()
    for ln in open(err, errors='replace'):
        if '## SPLIT #0' in ln: g += 1
        m = NO.search(ln.rstrip('\n'))
        if not m or g < 0: continue
        i, op, nome, _tam, be, causa, _u, _c, resto = m.groups()
        fontes = [(a.strip(), c.strip()) for a, _b, c, _d in FONTE.findall(resto)]
        grafos.setdefault(g, []).append(dict(no=int(i), op=op.strip(), nome=nome.strip(), be=be.strip(), causa=causa.strip(), fontes=fontes))
    return grafos
def trecho(nos, b):
    ini = next((k for k, n in enumerate(nos) if n['nome'] == 'ffn_shexp-%s' % b), None)
    if ini is None: ini = next((k for k, n in enumerate(nos) if n['nome'] == 'ffn_shexp_gated-%s' % b), None)
    if ini is None: return None
    fim = next((k for k in range(ini, len(nos)) if nos[k]['nome'] == 'ffn_out-%s' % b), None)
    return None if fim is None else nos[ini:fim + 1]
def main(a):
    if len(a) < 3: print(__doc__); return 2
    err, out, camadas = a[0], a[1], a[2:]
    grafos = le_grafos(err); linhas = []; por_grafo = {}
    for g, nos in grafos.items():
        for b in camadas:
            t = trecho(nos, b)
            if t is None: continue
            por_grafo.setdefault(g, {})[b] = t
            for pos, n in enumerate(t): linhas.append((g, b, pos, n['no'], n['op'], n['nome'], n['be'], n['causa'], ';'.join('%s=%s' % f for f in n['fontes'])))
    if not linhas: print('nenhum trecho ffn_shexp-B..ffn_out-B das camadas %s no stderr (D1 sem saida de debug?)' % ','.join(camadas)); return 1
    with open(out, 'w') as f:
        f.write('grafo\tcamada\tpos\tno\top\tnome\tbackend\tcausa\tfontes\n')
        for l in linhas: f.write('\t'.join(str(x) for x in l) + '\n')
    gs = sorted(por_grafo); print('grafos com trecho do shared expert nas camadas pedidas:', len(gs))
    for g in ([gs[0]] + ([gs[-1]] if len(gs) > 1 else [])):
        print('--- grafo %d' % g)
        for b in camadas:
            t = por_grafo[g].get(b)
            if t is None: print('camada %s: trecho nao encontrado neste grafo' % b); continue
            cont = collections.Counter(n['be'] for n in t)
            print('camada %s: %s' % (b, ', '.join('%s=%d nos' % kv for kv in sorted(cont.items()))))
            print('camada %s nos em ordem: %s' % (b, ' | '.join('%s %s=%s' % (n['op'], n['nome'], n['be']) for n in t)))
            for n in t:
                if n['nome'] == 'ffn_shexp_gated-%s' % b: print('camada %s fontes de ffn_shexp_gated: %s' % (b, ', '.join('%s=%s' % f for f in n['fontes'])))
    return 0
if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
