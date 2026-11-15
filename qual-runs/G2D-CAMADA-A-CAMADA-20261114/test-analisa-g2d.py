#!/usr/bin/env python3
"""Testes do analisa-g2d.py com dumps SINTETICOS pequenos (D=16, sem modelo, sem GPU): caso base PASSA e controles negativos (NaN no motor, camada acima do limite, token com troca
acima do teto, troca de expert sem efeito, arquivo ausente, forma diferente, NaN na referencia, prompt diferente, top-k repetido, camada 39 com tokens demais, criterio com limite
adulterado, calibracao trocada, constante repetida, camada sem token comparavel, alerta de deriva sem reprovar). Uso: test-analisa-g2d.py"""
import sys, os, re, subprocess, tempfile, shutil
sys.dont_write_bytecode = True
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(AQUI, 'analisa-g2d.py')
CRIT = os.path.join(AQUI, 'criterio.txt')
CAL = os.path.join(AQUI, 'calib-p1p2.tsv')
D, V = 16, 50
falhas = []


def confere(cond, msg):
    print(('ok    ' if cond else 'FALHOU ') + msg)
    if not cond:
        falhas.append(msg)


C = {}
for l in open(CRIT):
    m = re.fullmatch(r'@(\S+) (\S+)\s*', l)
    if m:
        C[m.group(1)] = m.group(2)
LIM = [float(C['LIMITE_L%02d' % n]) for n in range(40)]
TETO = float(C['TETO_TROCA'])


def escreve(d, nome, tipo, ne, arr):
    os.makedirs(d, exist_ok=True)
    a = np.ascontiguousarray(arr, dtype='<f4' if tipo == 'f32' else '<i4')
    nb = [4, 4 * ne[0], 4 * ne[0] * ne[1], 4 * ne[0] * ne[1] * ne[2]]
    open(os.path.join(d, nome + '.raw'), 'wb').write(a.tobytes())
    open(os.path.join(d, nome + '.shape'), 'w').write('type=%s ne=%s nb=%s bytes=%d\n' % (tipo, ','.join(map(str, ne)), ','.join(map(str, nb)), a.nbytes))


def ntok(s, il, n):
    return 1 if (s == 0 and il == 39) else (n if s == 0 else 1)


def monta(n_prompt=3, seed=1):
    rng = np.random.default_rng(seed)
    ref = dict(l_out={}, topk={})
    for s in range(5):
        for il in range(40):
            n = ntok(s, il, n_prompt)
            ref['l_out'][(s, il)] = rng.normal(0, 1, (n, D)).astype(np.float32)
            ref['topk'][(s, il)] = np.stack([rng.permutation(128)[:8] for _ in range(n)]).astype(np.int32)
    return ref


def grava_ref(d, dado, prompt):
    grava(d, dado)
    ids = 'prompt_ids: %s\n' % ' '.join(map(str, prompt))
    for s in range(5):
        ids += 'step %d argmax 1 top1 5 top2 4 margin 1\n' % s
        escreve(d, 's%d-result_output' % s, 'f32', [V, 1, 1, 1], np.array([5.0, 4.0] + [0.0] * (V - 2)))
    open(os.path.join(d, 'ids.txt'), 'w').write(ids)


def grava(d, dado):
    for (s, il), a in dado['l_out'].items():
        escreve(d, 's%d-l_out-%d' % (s, il), 'f32', [D, a.shape[0], 1, 1], a)
        t = dado['topk'][(s, il)]
        escreve(d, 's%d-ffn_moe_topk-%d' % (s, il), 'i32', [8, t.shape[0], 1, 1], t)


def motor_de(ref, rel=1e-4, rng=None):
    rng = rng or np.random.default_rng(7)
    m = dict(l_out={}, topk={k: v.copy() for k, v in ref['topk'].items()})
    for k, a in ref['l_out'].items():
        m['l_out'][k] = (a + rel * np.abs(a).mean() * rng.normal(0, 1, a.shape)).astype(np.float32)
    return m


def roda(ref, mot, prompt=(5, 6, 7), prompt_motor=None, criterio=CRIT, calib=CAL, n_prompt=3, extra=None, flags=()):
    tmp = tempfile.mkdtemp(prefix='g2dtest-')
    try:
        dr, dm = os.path.join(tmp, 'ref'), os.path.join(tmp, 'mot')
        grava_ref(dr, ref, prompt)
        grava(dm, mot)
        open(os.path.join(dm, 'ids.txt'), 'w').write('prompt_ids: %s\n' % ' '.join(map(str, prompt_motor or prompt)))
        if extra:
            extra(dr, dm)
        r = subprocess.run([sys.executable, '-I', '-B', AN, 'aplica', '--criterio', criterio, '--calib', calib, '--ref', dr, '--motor', dm, *flags], capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr
    finally:
        shutil.rmtree(tmp)


ref = monta()
rc, out = roda(ref, motor_de(ref))
confere(rc == 0 and 'VEREDITO: PASSA' in out, 'base: motor quase igual passa (rc=%d)' % rc)

# NaN no motor
m = motor_de(ref); m['l_out'][(2, 10)][0, 0] = np.nan
rc, out = roda(ref, m)
confere(rc == 3 and 'NAO-FINITO' in out, 'NaN no l_out do motor reprova (NAO-FINITO)')

# Inf no motor
m = motor_de(ref); m['l_out'][(0, 5)][1, 3] = np.inf
rc, out = roda(ref, m)
confere(rc == 3 and 'NAO-FINITO' in out, 'Inf no l_out do motor reprova')

# camada acima do limite (1 passo, 1 camada) com roteamento igual
m = motor_de(ref); a = ref['l_out'][(3, 20)]
m['l_out'][(3, 20)] = a + (LIM[20] * 1.5) * a / np.sqrt((a ** 2).sum()) * np.sqrt((a ** 2).sum()) / 1.0
rc, out = roda(ref, m)
confere(rc == 3 and 'CAMADA-ACIMA-DO-LIMITE: camada 20 passo 3' in out, 'erro 1,5x o limite numa camada reprova (CAMADA-ACIMA-DO-LIMITE)')

# logo abaixo do limite passa
m = motor_de(ref, rel=0)
a = ref['l_out'][(3, 20)]
m['l_out'][(3, 20)] = (a + 0.9 * LIM[20] * a).astype(np.float32)
rc, out = roda(ref, m)
confere(rc == 0, 'erro 0,9x o limite passa (rc=%d)' % rc)

# troca de expert, erro moderado: nao reprova, e conta; token com troca nao entra em M1
m = motor_de(ref, rel=0)
m['topk'][(0, 7)] = ref['topk'][(0, 7)].copy(); m['topk'][(0, 7)][1] = np.array([(x + 1) % 128 if x not in ref['topk'][(0, 7)][1] and False else x for x in m['topk'][(0, 7)][1]])
novo = [x for x in range(128) if x not in ref['topk'][(0, 7)][1]][0]
m['topk'][(0, 7)][1][0] = novo
a = ref['l_out'][(0, 7)].copy(); a[1] *= 1.0 + 0.5 * TETO
m['l_out'][(0, 7)] = a
rc, out = roda(ref, m)
confere(rc == 0 and '1 de' in out, 'token com troca e erro abaixo do teto: PASSA e a troca e contada (rc=%d)' % rc)

# o mesmo erro SEM troca no top-k reprova em M1
m2 = motor_de(ref, rel=0); m2['l_out'][(0, 7)] = a
rc, out = roda(ref, m2)
confere(rc == 3 and 'CAMADA-ACIMA-DO-LIMITE: camada 7 passo 0' in out, 'o mesmo erro sem troca de expert reprova em M1')

# token com troca acima do teto
m3 = motor_de(ref, rel=0)
m3['topk'][(0, 7)] = m['topk'][(0, 7)]
a2 = ref['l_out'][(0, 7)].copy(); a2[1] *= 1.0 + 2.0 * TETO
m3['l_out'][(0, 7)] = a2
rc, out = roda(ref, m3)
confere(rc == 3 and 'TOKEN-COM-TROCA-ACIMA-DO-TETO' in out, 'token com troca acima do teto reprova')

# arquivo ausente
rc, out = roda(ref, motor_de(ref), extra=lambda dr, dm: os.remove(os.path.join(dm, 's2-l_out-4.raw')))
confere(rc == 4 and 'SEM PROVA' in out, 'arquivo .raw do motor ausente: SEM PROVA')
rc, out = roda(ref, motor_de(ref), extra=lambda dr, dm: os.remove(os.path.join(dr, 's1-ffn_moe_topk-3.shape')))
confere(rc == 4, 'shape do top-k da referencia ausente: SEM PROVA')

# forma diferente: motor com tokens a mais
m = motor_de(ref); m['l_out'][(0, 3)] = np.vstack([m['l_out'][(0, 3)], m['l_out'][(0, 3)][:1]])
rc, out = roda(ref, m)
confere(rc == 4 and 'forma' in out, 'l_out do motor com tokens a mais: SEM PROVA')

# camada 39 no passo 0 com todos os tokens (o dump so tem o ultimo)
m = motor_de(ref); m['l_out'][(0, 39)] = np.vstack([ref['l_out'][(0, 39)]] * 3); m['topk'][(0, 39)] = np.vstack([ref['topk'][(0, 39)]] * 3)
rc, out = roda(ref, m)
confere(rc == 4, 'camada 39 do passo 0 com mais de 1 token: SEM PROVA')

# tipo errado (l_out i32)
def tipo_errado(dr, dm):
    escreve(dm, 's1-l_out-2', 'i32', [D, 1, 1, 1], np.zeros(D))
rc, out = roda(ref, motor_de(ref), extra=tipo_errado)
confere(rc == 4, 'l_out do motor com tipo i32: SEM PROVA')

# NaN na referencia
r2 = monta(); r2['l_out'][(1, 4)][0, 0] = np.nan
rc, out = roda(r2, motor_de(monta()))
confere(rc == 4 and 'NaN/Inf na referencia' in out, 'NaN na referencia: SEM PROVA')

# prompt diferente
rc, out = roda(ref, motor_de(ref), prompt_motor=(5, 6, 8))
confere(rc == 4 and 'prompt_ids' in out, 'prompt_ids do motor diferente: SEM PROVA')

# top-k repetido no motor
m = motor_de(ref); m['topk'][(2, 6)] = np.array([[1, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
rc, out = roda(ref, m)
confere(rc == 4 and 'repetidos' in out, 'top-k do motor com ids repetidos: SEM PROVA')

# top-k fora de [0,128)
m = motor_de(ref); m['topk'][(2, 6)] = np.array([[1, 200, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
rc, out = roda(ref, m)
confere(rc == 4 and 'fora de' in out, 'top-k do motor com id fora do intervalo: SEM PROVA')

# camada sem nenhum token comparavel (todos com troca em todos os passos)
m = motor_de(ref)
for s in range(5):
    t = ref['topk'][(s, 12)].copy()
    for i in range(t.shape[0]):
        t[i][0] = [x for x in range(128) if x not in t[i]][0]
    m['topk'][(s, 12)] = t
rc, out = roda(ref, m)
confere(rc == 4 and 'camada 12 sem nenhum token comparavel' in out, 'camada com todos os tokens trocados em todos os passos: SEM PROVA')

# criterio adulterado: limite declarado diferente da formula
tmp = tempfile.mkdtemp(prefix='g2dcrit-')
try:
    txt = open(CRIT).read()
    ruim = os.path.join(tmp, 'c1.txt')
    open(ruim, 'w').write(re.sub(r'@LIMITE_L05 \S+', '@LIMITE_L05 0.5', txt))
    rc, out = roda(ref, motor_de(ref), criterio=ruim)
    confere(rc == 4 and 'LIMITE_L05' in out, 'limite declarado diferente da formula: SEM PROVA')
    ruim = os.path.join(tmp, 'c2.txt')
    open(ruim, 'w').write(re.sub(r'@TETO_TROCA \S+', '@TETO_TROCA 9', txt))
    rc, out = roda(ref, motor_de(ref), criterio=ruim)
    confere(rc == 4 and 'TETO_TROCA' in out, 'teto de troca declarado diferente da formula: SEM PROVA')
    ruim = os.path.join(tmp, 'c3.txt')
    open(ruim, 'w').write(txt + '@ATOL 1\n')
    rc, out = roda(ref, motor_de(ref), criterio=ruim)
    confere(rc == 4 and 'repetida' in out, 'constante repetida: SEM PROVA')
    ruim = os.path.join(tmp, 'c4.txt')
    open(ruim, 'w').write(txt.replace('@K3 2\n', ''))
    rc, out = roda(ref, motor_de(ref), criterio=ruim)
    confere(rc == 4 and 'ausente' in out, 'constante ausente: SEM PROVA')
    ruim = os.path.join(tmp, 'c5.txt')
    open(ruim, 'w').write(txt.replace('@K3 2\n', '@K3 nan\n'))
    rc, out = roda(ref, motor_de(ref), criterio=ruim)
    confere(rc == 4, 'constante nao finita: SEM PROVA')
    # calibracao trocada (sha256 diferente)
    cal2 = os.path.join(tmp, 'cal2.tsv')
    open(cal2, 'w').write(open(CAL).read().replace('L05\t', 'L05\t1', 1))
    rc, out = roda(ref, motor_de(ref), calib=cal2)
    confere(rc == 4 and ('sha256' in out or 'invalid' in out or 'difere' in out), 'tabela de calibracao adulterada: SEM PROVA')
    rc, out = roda(ref, motor_de(ref), calib=os.path.join(tmp, 'nao-existe.tsv'))
    confere(rc == 4, 'tabela de calibracao ausente: SEM PROVA')
finally:
    shutil.rmtree(tmp)

# alerta de deriva (prompt de 600 tokens, D=16): erro grande so nas posicoes >= 512 da camada 30, passo 0; M1 da camada fica abaixo do limite? o tensor e dominado pelas
# 600 posicoes; aqui o erro e posto em UM token (posicao 550), com a norma do tensor inteiro muito maior: a camada PASSA e o alerta (a) dispara.
N = 600
refl = monta(N, seed=3)
m = motor_de(refl, rel=0)
a = refl['l_out'][(0, 30)].copy()
a[550] *= 1.0 + 5 * LIM[30]
m['l_out'][(0, 30)] = a
rc, out = roda(refl, m, prompt=tuple(range(1, N + 1)), n_prompt=N)
confere(rc == 0 and 'ALERTA DE DERIVA-CAMADA: SIM' in out and 'camada 30 faixa 512-1023' in out, 'alerta de deriva (a) dispara em posicao alta e NAO reprova (rc=%d)' % rc)
rc, out = roda(refl, motor_de(refl, rel=0), prompt=tuple(range(1, N + 1)), n_prompt=N)
confere(rc == 0 and 'ALERTA DE DERIVA-CAMADA: nao' in out, 'sem erro, sem alerta (prompt de 600 tokens)')

# deriva (b): erro relativo grande na faixa inteira >= 512 de uma camada, sem reprovar M1 do tensor inteiro nao e garantido; so confere que a camada reprova ou alerta
m = motor_de(refl, rel=0)
a = refl['l_out'][(0, 30)].copy(); a[512:] *= 1.0 + 3 * LIM[30]
m['l_out'][(0, 30)] = a
rc, out = roda(refl, m, prompt=tuple(range(1, N + 1)), n_prompt=N)
confere('ALERTA DE DERIVA-CAMADA (b): camada 30' in out, 'alerta (b): L2 da faixa acima do limite da camada')

# regra v2 (so p4): token isolado com erro alto entre tokens normais no passo 0
N = 37
r37 = monta(N, seed=5)
m = motor_de(r37, rel=0)
a = r37['l_out'][(0, 12)].copy(); a[20] *= 1.0 + 3 * LIM[12]       # um token de 37; o L2 do tensor fica ~ sqrt(1/37) * 3 * limite < limite
m['l_out'][(0, 12)] = a
p37 = tuple(range(1, N + 1))
rc, out = roda(r37, m, prompt=p37, n_prompt=N, flags=['--regra-token'])
confere(rc == 3 and 'TOKEN-ACIMA-DO-LIMITE (regra v2): camada 12 passo 0 posicao 20' in out and 'CAMADA-ACIMA-DO-LIMITE' not in out, 'v2: token isolado alto no passo 0 reprova com --regra-token (M1 passaria)')
rc, out = roda(r37, m, prompt=p37, n_prompt=N)
confere(rc == 0 and 'INATIVA' in out and 'RELATO regra v2' in out, 'v2: sem --regra-token so relata (veredito v1 PASSA)')
rc, out = roda(r37, motor_de(r37, rel=0), prompt=p37, n_prompt=N, flags=['--regra-token'])
confere(rc == 0 and 'ATIVA' in out, 'v2: motor igual passa com --regra-token')
# token com troca de expert e erro alto nao dispara a regra v2 (so o teto M2)
m = motor_de(r37, rel=0)
novo = [x for x in range(128) if x not in r37['topk'][(0, 12)][20]][0]
m['topk'][(0, 12)] = r37['topk'][(0, 12)].copy(); m['topk'][(0, 12)][20][0] = novo
a = r37['l_out'][(0, 12)].copy(); a[20] *= 1.0 + 0.5 * TETO
m['l_out'][(0, 12)] = a
rc, out = roda(r37, m, prompt=p37, n_prompt=N, flags=['--regra-token'])
confere(rc == 0, 'v2: token com troca de expert fora da regra v2 (rc=%d)' % rc)
# camada 39 (token unico) acima do limite no passo 0
m = motor_de(r37, rel=0); a = r37['l_out'][(0, 39)].copy(); a *= 1.0 + 3 * LIM[39]; m['l_out'][(0, 39)] = a
rc, out = roda(r37, m, prompt=p37, n_prompt=N, flags=['--regra-token'])
confere(rc == 3, 'v2: camada 39 do passo 0 acima do limite reprova')

print('\n%d falha(s)' % len(falhas))
sys.exit(1 if falhas else 0)
