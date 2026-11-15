#!/usr/bin/env python3
"""Testes do analisa-g2.py. Parte 1 (sem modelo, sem GPU): dumps SINTETICOS pequenos e controles negativos (NaN, camada acima do limite, argmax fora da regra, limite
recalculado errado, tabela de desvio trocada, emulado estrito, tempo, geracao livre, forma diferente). Parte 2: o analisador aplicado a p1 e p2 (calibracao) com a saida do
motor gravada por tests/qwen35_desvio.rs; mostra a FOLGA (nao e validacao: ver criterio.txt, secao 3). A parte 2 so roda se os dumps existirem (G1_SAIDA e
G2_MOTOR, ou $TMPDIR/g1-p1, g1-p2 e g2-motor); LASTRO_EXIGE_MODELOS=1 transforma a ausencia em falha.
Uso: test-analisa-g2.py   (da pasta do criterio, ou qualquer pasta)"""
import sys, os, re, subprocess, tempfile, shutil
sys.dont_write_bytecode = True
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(AQUI, 'analisa-g2.py')
CRIT = os.path.join(AQUI, 'criterio.txt')
DES = os.path.join(AQUI, 'desvio-ii-b.tsv')
D, V, NT = 16, 50, 3
falhas = []


def confere(cond, msg):
    print(('ok    ' if cond else 'FALHOU ') + msg)
    if not cond:
        falhas.append(msg)


def limites(criterio=CRIT):
    c = {}
    for l in open(criterio):
        m = re.fullmatch(r'@(\S+) (\S+)\s*', l)
        if m:
            c[m.group(1)] = float(m.group(2)) if re.fullmatch(r'[-0-9.e+]+', m.group(2)) else m.group(2)
    return c


C = limites()
LIM = [C['LIMITE_L%02d' % n] for n in range(40)]
TOKMAX = [float(l.split('\t')[3]) for l in open(DES) if l.startswith('L')][:40]
TETO_MARGEM = C['FATOR_MARGEM'] * C['RUIDO_LOGITS_ABS']


def escreve(d, nome, tipo, ne, arr):
    os.makedirs(d, exist_ok=True)
    a = np.ascontiguousarray(arr, dtype='<f4' if tipo == 'f32' else '<i4')
    nb = [4, 4 * ne[0], 4 * ne[0] * ne[1], 4 * ne[0] * ne[1] * ne[2]]
    open(os.path.join(d, nome + '.raw'), 'wb').write(a.tobytes())
    open(os.path.join(d, nome + '.shape'), 'w').write('type=%s ne=%s nb=%s bytes=%d\n' % (tipo, ','.join(map(str, ne)), ','.join(map(str, nb)), a.nbytes))


def logits_base(rng, topo=7, margem=8.0):
    v = rng.normal(0, 1, V)
    v[topo] = v.max() + margem
    return v


def monta(rng=None):
    """Referencia sintetica: l_out[s][il] (tokens x D), topk[s][il], logits[s]."""
    rng = rng or np.random.default_rng(1)
    ref = dict(l_out={}, topk={}, logits={})
    for s in range(5):
        nt = NT if s == 0 else 1
        for il in range(40):
            n = 1 if (s == 0 and il == 39) else nt
            ref['l_out'][(s, il)] = rng.normal(0, 1, (n, D)).astype(np.float32)
            ref['topk'][(s, il)] = np.stack([rng.permutation(128)[:8] for _ in range(n)]).astype(np.int32)
        ref['logits'][s] = logits_base(rng).astype(np.float32)
    return ref


def grava(d, dado, tempo=0.1, tokens=(NT, 1, 1, 1, 1), prompt=(5, 6, 7), com_tempos=True):
    for (s, il), a in dado['l_out'].items():
        escreve(d, 's%d-l_out-%d' % (s, il), 'f32', [D, a.shape[0], 1, 1], a)
        t = dado['topk'][(s, il)]
        escreve(d, 's%d-ffn_moe_topk-%d' % (s, il), 'i32', [8, t.shape[0], 1, 1], t)
    ids = 'prompt_ids: %s\n' % ' '.join(map(str, prompt))
    for s in range(5):
        lg = dado['logits'][s]
        escreve(d, 's%d-result_output' % s, 'f32', [V, 1, 1, 1], lg)
        o = np.argsort(-lg, kind='stable')
        ids += 'step %d argmax %d top1 %g top2 %g margin %g\n' % (s, o[0], lg[o[0]], lg[o[1]], lg[o[0]] - lg[o[1]])
    open(os.path.join(d, 'ids.txt'), 'w').write(ids)
    if com_tempos:
        open(os.path.join(d, 'tempos.txt'), 'w').write(''.join('%d %d %g\n' % (s, tokens[s], tempo * tokens[s]) for s in range(5)))


def copia(dado):
    return dict(l_out={k: v.copy() for k, v in dado['l_out'].items()}, topk={k: v.copy() for k, v in dado['topk'].items()},
                logits={k: v.copy() for k, v in dado['logits'].items()})


def perturba_camada(dado, il, rel, s=None):
    """Soma a cada l_out da camada um erro de L2 relativo exatamente `rel` (por passo), direcao fixa."""
    for (ss, ii), a in dado['l_out'].items():
        if ii == il and (s is None or ss == s):
            e = np.ones_like(a, dtype=np.float64)
            e *= rel * np.linalg.norm(a.astype(np.float64)) / np.linalg.norm(e)
            dado['l_out'][(ss, ii)] = (a.astype(np.float64) + e).astype(np.float32)


def roda(tmp, ref_d, mot_d, modo='f32', criterio=CRIT, desvio=DES, extra=()):
    r = subprocess.run([sys.executable, '-I', '-B', AN, '--criterio', criterio, '--desvio', desvio, '--ref', ref_d, '--motor', mot_d, '--modo', modo, *extra],
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def principal():
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        ref = monta()
        rd = os.path.join(tmp, 'ref')
        grava(rd, ref)
        n = [0]

        def motor(dado, **kw):
            n[0] += 1
            md = os.path.join(tmp, 'm%d' % n[0])
            grava(md, dado, **kw)
            return md

        # A. identico: passa nos dois modos
        m = motor(ref)
        rc, out = roda(tmp, rd, m)
        confere(rc == 0 and 'VEREDITO: PASSA' in out and out.count('| PASSA |') == 40, 'A1. motor identico passa em f32 (40 camadas PASSA)')
        rc, out = roda(tmp, rd, m, 'emulado')
        confere(rc == 0 and 'VEREDITO: PASSA' in out, 'A2. motor identico passa no estrito emulado')

        # B. erro abaixo e acima do limite
        d = copia(ref)
        for il in range(40):
            perturba_camada(d, il, 0.5 * LIM[il])
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 0 and out.count('| PASSA |') == 40, 'B1. todas as camadas a 0,5 x limite passam')
        d = copia(ref)
        perturba_camada(d, 17, 1.5 * LIM[17])
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 3 and 'CAMADA-ACIMA-DO-LIMITE' in out and re.search(r'\| 17 \|.*\| REPROVA \|', out) is not None and out.count('| PASSA |') == 39,
                'B2. so a camada 17 a 1,5 x limite reprova (as outras 39 passam); veredito global REPROVA')
        d = copia(ref)
        perturba_camada(d, 4, 0.98 * LIM[4], s=3)
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 0, 'B3. 0,98 x limite num so passo ainda passa')
        d = copia(ref)
        perturba_camada(d, 4, 1.02 * LIM[4], s=3)
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 3 and 'camada 4 passo 3' in out, 'B4. 1,02 x limite no passo 3 reprova e diz o passo')
        # camada 39 do passo 0 so tem o ultimo token: funciona e e comparada
        d = copia(ref)
        perturba_camada(d, 39, 2 * LIM[39], s=0)
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 3 and 'camada 39 passo 0' in out, 'B5. camada 39 no passo 0 (1 token) e comparada e reprova acima do limite')

        # C. NaN e Inf
        for nome, val in (('NaN', np.nan), ('Inf', np.inf)):
            d = copia(ref)
            d['l_out'][(2, 5)][0, 3] = val
            rc, out = roda(tmp, rd, motor(d))
            confere(rc == 3 and 'NAO-FINITO' in out, 'C. %s num l_out do motor reprova (NAO-FINITO)' % nome)
        d = copia(ref)
        d['logits'][1][4] = np.nan
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 3 and 'NAO-FINITO' in out, 'C3. NaN nos logits do motor reprova')
        d = copia(ref)
        d['l_out'][(1, 9)][0, 0] = np.nan
        rd_nan = os.path.join(tmp, 'ref_nan')
        grava(rd_nan, d)
        rc, out = roda(tmp, rd_nan, m)
        confere(rc == 4 and 'referencia' in out, 'C4. NaN na REFERENCIA e SEM PROVA, nao aprovacao')

        # D. regra do argmax
        d = copia(ref)
        lg = d['logits'][1].copy()
        lg[9] = lg[7] + 6.0                       # motor troca o argmax, margem larga dos dois lados
        d['logits'][1] = lg
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 3 and 'ARGMAX-FORA-DA-REGRA' in out, 'D1. argmax diferente com margem larga reprova')
        # quase-empate nos dois lados: aceita
        r2 = copia(ref)
        l = r2['logits'][2].copy()
        l[7] = l[:7].max() + 0.0
        l = np.where(np.arange(V) == 7, np.sort(np.delete(l, 7))[-1] + 0.3, l).astype(np.float32)
        r2['logits'][2] = l
        rd2 = os.path.join(tmp, 'ref2')
        grava(rd2, r2)
        d = copia(r2)
        l = d['logits'][2].copy()
        j = int(np.argsort(-l)[1])
        l[j] = l[7] + 0.2                          # motor: outro id na frente por 0,2
        d['logits'][2] = l
        rc, out = roda(tmp, rd2, motor(d))
        confere(rc == 0 and 'aceito (quase-empate)' in out, 'D2. argmax diferente com margem do llama.cpp 0,3 e do motor 0,2 (<= %.3f) e aceito' % TETO_MARGEM)
        # margem do llama.cpp pequena mas a do motor larga: reprova
        d = copia(r2)
        l = d['logits'][2].copy()
        j = int(np.argsort(-l)[1])
        l[j] = l[7] + 5.0
        d['logits'][2] = l
        rc, out = roda(tmp, rd2, motor(d))
        confere(rc == 3 and 'ARGMAX-FORA-DA-REGRA' in out, 'D3. margem do llama.cpp pequena mas a do motor larga reprova')
        # logits: L2 acima do limite
        d = copia(ref)
        d['logits'][0] = d['logits'][0] * np.float32(1.0 + 3 * C['LIMITE_LOGITS'])
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 3 and 'LOGITS-ACIMA-DO-LIMITE' in out, 'D4. logits com L2 acima do limite reprovam')

        # E. limite recalculado errado / criterio e tabela adulterados
        txt = open(CRIT).read()
        errados = {
            'K=3 sem recalcular os limites declarados': txt.replace('@K 1\n', '@K 3\n'),
            'LIMITE_L10 multiplicado por 10': re.sub(r'@LIMITE_L10 (\S+)', lambda m: '@LIMITE_L10 %.9g' % (10 * float(m.group(1))), txt),
            'LIMITE_LOGITS reduzido': re.sub(r'@LIMITE_LOGITS (\S+)', lambda m: '@LIMITE_LOGITS %.9g' % (0.1 * float(m.group(1))), txt),
            'ATOL trocado': txt.replace('@ATOL 1e-06\n', '@ATOL 0.5\n'),
            'RUIDO_L30 trocado': re.sub(r'@RUIDO_L30 (\S+)', '@RUIDO_L30 0.3', txt),
            'constante ausente (K2)': txt.replace('@K2 2\n', ''),
            'constante repetida (K)': txt + '@K 1\n',
            'DESVIO_L05 do criterio difere da tabela': re.sub(r'@DESVIO_L05 (\S+)', '@DESVIO_L05 0.9', txt),
        }
        for nome, t in errados.items():
            cp = os.path.join(tmp, 'crit_errado.txt')
            open(cp, 'w').write(t)
            rc, out = roda(tmp, rd, m, criterio=cp)
            confere(rc == 4 and 'SEM PROVA' in out, 'E. criterio adulterado (%s) e recusado, nao avalia' % nome)
        # tabela de desvio trocada (mesmo criterio)
        dt = os.path.join(tmp, 'desvio_errado.tsv')
        open(dt, 'w').write(open(DES).read().replace('L10\t', 'L10\t9', 1))
        rc, out = roda(tmp, rd, m, desvio=dt)
        confere(rc == 4 and 'sha256' in out, 'E9. tabela de desvio diferente da congelada e recusada (sha256)')
        # limite recalculado "certo" a partir de um criterio coerente: se atol/k forem recalculados e os declarados atualizados, o criterio e outro arquivo e muda o veredito
        # (demonstra que a formula, e nao um numero solto, decide): com o criterio original, erro de 1,5 x limite reprova; B2 ja cobre.

        # F. emulado estrito
        d = copia(ref)
        d['l_out'][(2, 3)][0, 0] += np.float32(2 ** -23)
        mf = motor(d)
        rc, out = roda(tmp, rd, mf, 'emulado')
        confere(rc == 3 and 'EMULADO-NAO-EXATO' in out, 'F1. emulado estrito: um unico elemento fora por 1 ulp reprova')
        rc, out = roda(tmp, rd, mf, 'f32')
        confere(rc == 0, 'F2. o mesmo dump passa no criterio F32 (1 ulp esta bem abaixo do limite)')
        d = copia(ref)
        t = d['topk'][(1, 20)].copy()
        t[0, 0] = (t[0, 0] + 1) % 128 if (t[0, 0] + 1) % 128 not in t[0] else (t[0, 0] + 2) % 128
        d['topk'][(1, 20)] = t
        mf = motor(d)
        rc, out = roda(tmp, rd, mf, 'emulado')
        confere(rc == 3 and 'ROTEAMENTO-DIVERGENTE' in out, 'F3. emulado estrito: top-8 diferente reprova')
        rc, out = roda(tmp, rd, mf, 'f32')
        confere(rc == 0 and 'Roteamento (informativo no F32; estrito no emulado): 1 de' in out, 'F4. no F32 a troca de expert e so relatada, nao reprova')
        d = copia(ref)
        lg = d['logits'][3].copy()
        lg[7] -= 0.0
        lg[10] = lg[7] + 0.01
        d['logits'][3] = lg
        r3 = copia(ref)
        rc, out = roda(tmp, rd, motor(d), 'emulado')
        confere(rc == 3, 'F5. emulado estrito: argmax diferente (e logits diferentes) reprova')

        # G. tempo
        rc, out = roda(tmp, rd, motor(ref, tempo=1.5))
        confere(rc == 3 and 'TEMPO' in out, 'G1. acima do teto de tempo reprova')
        rc, out = roda(tmp, rd, motor(ref, tempo=2.0), 'emulado')
        confere(rc == 0, 'G2. 2 s/token passa no teto do emulado (4 s)')
        rc, out = roda(tmp, rd, motor(ref, com_tempos=False))
        confere(rc == 4, 'G3. sem tempos.txt e SEM PROVA')

        # H. geracao livre
        def livre(ids, margens, caminho):
            s = 'prompt_ids: 5 6 7\n'
            for i, (a, mg) in enumerate(zip(ids, margens)):
                s += 'step %d argmax %d top1 %g top2 %g margin %g\n' % (i, a, 20.0, 20.0 - mg, mg)
            open(caminho, 'w').write(s)
        ids = list(range(100, 116))
        mr = [8.0] * 16
        lr, lm = os.path.join(tmp, 'lr.txt'), os.path.join(tmp, 'lm.txt')
        livre(ids, mr, lr)
        livre(ids, mr, lm)
        rc, out = roda(tmp, rd, m, extra=('--livre-ref', lr, '--livre-motor', lm))
        confere(rc == 0 and 'igual aos 16 ids' in out, 'H1. geracao livre igual passa')
        ids2 = ids[:9] + [999] + ids[10:]
        livre(ids2, mr, lm)
        rc, out = roda(tmp, rd, m, extra=('--livre-ref', lr, '--livre-motor', lm))
        confere(rc == 3 and 'GERACAO-LIVRE' in out and 'passo 9' in out, 'H2. divergencia em margem larga reprova e diz o passo')
        mr2 = list(mr)
        mr2[9] = 0.5
        mm2 = list(mr)
        mm2[9] = 0.4
        livre(ids, mr2, lr)
        livre(ids2, mm2, lm)
        rc, out = roda(tmp, rd, m, extra=('--livre-ref', lr, '--livre-motor', lm))
        confere(rc == 0 and 'quase-empate aceito' in out and 'prefixo igual de 9' in out, 'H3. divergencia em quase-empate dos dois lados e aceita, com o prefixo concordante')
        livre(ids, mr2, lr)
        livre(ids2, mr, lm)
        rc, out = roda(tmp, rd, m, extra=('--livre-ref', lr, '--livre-motor', lm))
        confere(rc == 3, 'H4. quase-empate so no llama.cpp (motor com margem larga) reprova')
        livre(ids[:10], mr[:10], lm)
        rc, out = roda(tmp, rd, m, extra=('--livre-ref', lr, '--livre-motor', lm))
        confere(rc == 4, 'H5. geracao livre com menos de 16 ids e SEM PROVA')

        # I. formas e arquivos
        d = copia(ref)
        d['l_out'][(1, 6)] = np.concatenate([d['l_out'][(1, 6)], d['l_out'][(1, 6)]])
        rc, out = roda(tmp, rd, motor(d))
        confere(rc == 4 and 'forma' in out, 'I1. forma diferente (2 tokens no lugar de 1) e SEM PROVA')
        mi = motor(ref)
        os.remove(os.path.join(mi, 's2-l_out-11.raw'))
        rc, out = roda(tmp, rd, mi)
        confere(rc == 4 and 'ausente' in out, 'I2. arquivo ausente e SEM PROVA')
        mi = motor(ref, prompt=(5, 6, 8))
        rc, out = roda(tmp, rd, mi)
        confere(rc == 4 and 'prompt_ids' in out, 'I3. prompt_ids diferente e SEM PROVA')
        mi = motor(ref)
        open(os.path.join(mi, 's1-result_output.shape'), 'w').write('lixo\n')
        rc, out = roda(tmp, rd, mi)
        confere(rc == 4, 'I4. descritor invalido e SEM PROVA')

        # J. deriva
        dv = os.path.join(tmp, 'deriva.tsv')
        rc, out = roda(tmp, rd, motor(ref), extra=('--deriva', dv))
        confere(rc == 0 and os.path.exists(dv) and '# [0,' in open(dv).read(), 'J1. a deriva com a posicao e gravada (so relato)')


        # ---- revisao 209: rev-1 P1 (top-k obrigatorio nos dois modos)
        def edita(d, nome, fn):
            caminho = os.path.join(d, nome)
            fn(caminho)

        def sem_arquivo(nome):
            return lambda c: os.remove(c)

        def escreve_txt(txt):
            return lambda c: open(c, 'w').write(txt)

        casos_topk = [
            ('arquivo .raw ausente', 's2-ffn_moe_topk-20.raw', sem_arquivo(None)),
            ('descritor invalido', 's2-ffn_moe_topk-20.shape', escreve_txt('lixo\n')),
            ('.shape ausente', 's2-ffn_moe_topk-20.shape', sem_arquivo(None)),
        ]
        for modo in ('f32', 'emulado'):
            for nome, arq, fn in casos_topk:
                mi = motor(ref)
                edita(mi, arq, fn)
                rc, out = roda(tmp, rd, mi, modo)
                confere(rc == 4, 'L1. top-k com %s no motor e SEM PROVA (%s)' % (nome, modo))
            mi = motor(ref)
            for f in os.listdir(mi):
                if 'ffn_moe_topk' in f:
                    os.remove(os.path.join(mi, f))
            rc, out = roda(tmp, rd, mi, modo)
            confere(rc == 4, 'L2. todos os top-k ausentes no motor: SEM PROVA, nunca PASSA (%s)' % modo)
            # tipo errado (f32 no lugar de i32), largura 4, tokens a mais, ids repetidos, id fora da faixa
            d = copia(ref)
            mi = motor(d)
            escreve(mi, 's1-ffn_moe_topk-5', 'f32', [8, 1, 1, 1], np.arange(8, dtype=np.float32))
            rc, out = roda(tmp, rd, mi, modo)
            confere(rc == 4, 'L3. top-k com tipo f32 e SEM PROVA (%s)' % modo)
            mi = motor(ref)
            escreve(mi, 's1-ffn_moe_topk-5', 'i32', [4, 1, 1, 1], np.arange(4, dtype=np.int32))
            rc, out = roda(tmp, rd, mi, modo)
            confere(rc == 4, 'L4. top-k com largura 4 e SEM PROVA (%s)' % modo)
            mi = motor(ref)
            escreve(mi, 's1-ffn_moe_topk-5', 'i32', [8, 2, 1, 1], np.arange(16, dtype=np.int32) % 128)
            rc, out = roda(tmp, rd, mi, modo)
            confere(rc == 4, 'L5. top-k com 2 tokens onde o l_out tem 1 e SEM PROVA (%s)' % modo)
            mi = motor(ref)
            escreve(mi, 's1-ffn_moe_topk-5', 'i32', [8, 1, 1, 1], np.array([1, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32))
            rc, out = roda(tmp, rd, mi, modo)
            confere(rc == 4, 'L6. top-k com ids repetidos e SEM PROVA (%s)' % modo)
            mi = motor(ref)
            escreve(mi, 's1-ffn_moe_topk-5', 'i32', [8, 1, 1, 1], np.array([0, 1, 2, 3, 4, 5, 6, 200], dtype=np.int32))
            rc, out = roda(tmp, rd, mi, modo)
            confere(rc == 4, 'L7. top-k com id de expert fora da faixa e SEM PROVA (%s)' % modo)
        # leitura da referencia tambem e obrigatoria
        mr_ = os.path.join(tmp, 'ref_sem_topk')
        shutil.copytree(rd, mr_)
        os.remove(os.path.join(mr_, 's3-ffn_moe_topk-9.raw'))
        rc, out = roda(tmp, mr_, m)
        confere(rc == 4, 'L8. top-k ausente na REFERENCIA e SEM PROVA')

        # ---- rev-1 P2 (ids.txt)
        def altera_ids(dire, fn):
            c = os.path.join(dire, 'ids.txt')
            linhas = open(c).read().splitlines()
            open(c, 'w').write('\n'.join(fn(linhas)) + '\n')

        def troca_step(k, novo_txt):
            def f(linhas):
                return [novo_txt if l.startswith('step %d ' % k) else l for l in linhas]
            return f
        mi = motor(ref)
        altera_ids(mi, lambda L: [l for l in L if not (l.startswith('step ') and int(l.split()[1]) >= 1)])
        rd_trunc = os.path.join(tmp, 'ref_trunc')
        shutil.copytree(rd, rd_trunc)
        altera_ids(rd_trunc, lambda L: [l for l in L if not (l.startswith('step ') and int(l.split()[1]) >= 1)])
        for modo in ('f32', 'emulado'):
            rc, out = roda(tmp, rd_trunc, mi, modo)
            confere(rc == 4 and 'exige 5' in out, 'M1. ids.txt de ambos truncados em step 0 e SEM PROVA, nao PASSA (%s)' % modo)
        mi = motor(ref)
        altera_ids(mi, lambda L: [l for l in L if not l.startswith('step 4 ')])
        rc, out = roda(tmp, rd, mi)
        confere(rc == 4, 'M2. motor com 4 passos no ids.txt e SEM PROVA')
        mi = motor(ref)
        altera_ids(mi, lambda L: [l.replace('step 2 ', 'step 1 ') if l.startswith('step 2 ') else l for l in L])
        rc, out = roda(tmp, rd, mi)
        confere(rc == 4 and 'contiguos' in out, 'M3. indice de passo duplicado/fora de ordem e SEM PROVA')
        mi = motor(ref)
        altera_ids(mi, troca_step(2, 'step 2 argmax 999999 top1 5 top2 4 margin 1'))
        rc, out = roda(tmp, rd, mi)
        confere(rc == 4, 'M4. argmax do ids.txt incoerente com os logits (999999) e SEM PROVA')
        mi = motor(ref)
        lg = ref['logits'][2]
        o = np.argsort(-lg)
        altera_ids(mi, troca_step(2, 'step 2 argmax %d top1 %g top2 %g margin %g' % (o[1], lg[o[0]], lg[o[1]], lg[o[0]] - lg[o[1]])))
        rc, out = roda(tmp, rd, mi)
        confere(rc == 4, 'M5. argmax do ids.txt diferente do dos logits e SEM PROVA')
        for nome, linha in (('margem negativa', 'step 2 argmax 7 top1 5 top2 4 margin -1'), ('margem nao finita', 'step 2 argmax 7 top1 5 top2 4 margin nan'),
                            ('top1 < top2', 'step 2 argmax 7 top1 4 top2 5 margin 1'), ('id negativo', 'step 2 argmax -3 top1 5 top2 4 margin 1'),
                            ('margem incompativel', 'step 2 argmax 7 top1 5 top2 4 margin 3')):
            mi = motor(ref)
            altera_ids(mi, troca_step(2, linha))
            rc, out = roda(tmp, rd, mi)
            confere(rc == 4, 'M6. ids.txt com %s e SEM PROVA' % nome)
        # serializacao: o texto arredondado a 6 algarismos NAO e falso negativo
        mi = motor(ref)
        L = []
        for s_ in range(5):
            lg = ref['logits'][s_].astype(np.float64)
            o = np.argsort(-lg)
            L.append('step %d argmax %d top1 %.6g top2 %.6g margin %.6g' % (s_, o[0], lg[o[0]], lg[o[1]], lg[o[0]] - lg[o[1]]))
        altera_ids(mi, lambda LL: [l for l in LL if not l.startswith('step ')] + L)
        rc, out = roda(tmp, rd, mi)
        confere(rc == 0, 'M7. ids.txt com 6 algarismos significativos (arredondado) passa')
        # geracao livre: margem negativa, 17 passos
        lr2, lm2 = os.path.join(tmp, 'lr2.txt'), os.path.join(tmp, 'lm2.txt')
        livre(ids, mr, lr2)
        livre(ids, [-1.0] * 16, lm2)
        rc, out = roda(tmp, rd, m, extra=('--livre-ref', lr2, '--livre-motor', lm2))
        confere(rc == 4, 'M8. geracao livre com margem negativa e SEM PROVA (nao vira quase-empate)')
        livre(ids + [200], mr + [8.0], lm2)
        rc, out = roda(tmp, rd, m, extra=('--livre-ref', lr2, '--livre-motor', lm2))
        confere(rc == 4, 'M9. geracao livre com 17 passos e SEM PROVA (exige exatamente 16)')

        # ---- rev-1 P2 (tempos.txt)
        def tempos_txt(txt):
            mi_ = motor(ref)
            open(os.path.join(mi_, 'tempos.txt'), 'w').write(txt)
            return mi_
        validos = ''.join('%d %d 0.1\n' % (s_, NT if s_ == 0 else 1) for s_ in range(5))
        ruins = {
            'uma linha arbitraria 999 -7 1.0': '999 -7 1.0\n',
            'passo repetido': validos + '2 1 0.1\n',
            'passo omitido': ''.join('%d %d 0.1\n' % (s_, NT if s_ == 0 else 1) for s_ in (0, 1, 2, 4)),
            'tokens zero': validos.replace('2 1 0.1', '2 0 0.1'),
            'tokens negativos': validos.replace('2 1 0.1', '2 -1 0.1'),
            'tokens inflados no decode': validos.replace('2 1 0.1', '2 9 0.1'),
            'prefill com tokens errados': validos.replace('0 3 0.1', '0 30 0.1'),
            'segundos negativos': validos.replace('2 1 0.1', '2 1 -0.1'),
            'segundos NaN': validos.replace('2 1 0.1', '2 1 nan'),
            'segundos Inf': validos.replace('2 1 0.1', '2 1 inf'),
            'passo inexistente': validos + '7 1 0.1\n',
        }
        for nome, txt in ruins.items():
            rc, out = roda(tmp, rd, tempos_txt(txt))
            confere(rc == 4, 'N. tempos.txt invalido (%s) e SEM PROVA' % nome)
        rc, out = roda(tmp, rd, tempos_txt(''.join('%d %d 30\n' % (s_, NT if s_ == 0 else 1) for s_ in range(5))))
        confere(rc == 3 and 'TEMPO' in out, 'N2. tempo valido e lento continua REPROVA (3)')
        rc, out = roda(tmp, rd, tempos_txt(validos))
        confere(rc == 0, 'N3. tempo valido dentro do teto passa')

        # ---- rev-1 P3 (deriva com norma de referencia zero)
        z = copia(ref)
        z['l_out'][(0, 3)][0, :] = 0.0
        rz = os.path.join(tmp, 'ref_z')
        grava(rz, z)
        d = copia(z)
        d['l_out'][(0, 3)][0, :] = 1.0
        dv = os.path.join(tmp, 'deriva_z.tsv')
        rc, out = roda(tmp, rz, motor(d), extra=('--deriva', dv))
        linhas = [l.split('\t') for l in open(dv) if l[0].isdigit()]
        confere(linhas[0][0] == '0' and linhas[0][1] == 'inf' and linhas[0][3] == 'inf',
                'O1. deriva: referencia zero e motor nao zero da infinito (max e coluna L03) na posicao 0')
        rc, out = roda(tmp, rz, motor(z), extra=('--deriva', dv))
        linhas = [l.split('\t') for l in open(dv) if l[0].isdigit()]
        confere(rc == 0 and float(linhas[0][1]) == 0.0 and float(linhas[0][3]) == 0.0, 'O2. deriva: referencia e motor ambos zero da 0')

        # ---- rev-2 P3-a (alerta de deriva, nao reprova)
        n0 = 2100
        rngl = np.random.default_rng(5)
        rl = monta(rngl)
        for il in range(40):
            if il != 39:
                rl['l_out'][(0, il)] = rngl.normal(0, 1, (n0, D)).astype(np.float32)
            rl['topk'][(0, il)] = np.stack([rngl.permutation(128)[:8] for _ in range(1 if il == 39 else n0)]).astype(np.int32)
        rdl = os.path.join(tmp, 'ref_longa')
        pl = tuple(range(n0))
        grava(rdl, rl, tokens=(n0, 1, 1, 1, 1), prompt=pl)
        d = copia(rl)
        a_ = d['l_out'][(0, 10)].astype(np.float64)
        alvo = 1.5 * C['K2'] * TOKMAX[10]
        a_[2048:] += (alvo * np.linalg.norm(a_[2048:], axis=1, keepdims=True) / np.sqrt(D))
        d['l_out'][(0, 10)] = a_.astype(np.float32)
        mdl = os.path.join(tmp, 'mot_longa')
        grava(mdl, d, tokens=(n0, 1, 1, 1, 1), prompt=pl)
        dvl = os.path.join(tmp, 'deriva_longa.tsv')
        rc, out = roda(tmp, rdl, mdl, extra=('--deriva', dvl))
        confere(rc == 0 and 'VEREDITO: PASSA' in out and 'ALERTA DE DERIVA' in out,
                'P1. erro so nos tokens >= 2048: passa na L2 do tensor inteiro e dispara o ALERTA DE DERIVA (nao reprova)')
        mdl2 = os.path.join(tmp, 'mot_longa_ok')
        grava(mdl2, rl, tokens=(n0, 1, 1, 1, 1), prompt=pl)
        rc, out = roda(tmp, rdl, mdl2, extra=('--deriva', dvl))
        confere(rc == 0 and 'ALERTA DE DERIVA' not in out, 'P2. motor identico em contexto longo: sem alerta')
        # erro por token dentro de k2 x l2_rel_token_max em TODAS as faixas e camadas: nao alerta
        d = copia(rl)
        for il in range(39):
            a_ = d['l_out'][(0, il)].astype(np.float64)
            a_ += 0.5 * C['K2'] * TOKMAX[il] * np.linalg.norm(a_, axis=1, keepdims=True) / np.sqrt(D)
            d['l_out'][(0, il)] = a_.astype(np.float32)
        mdl3 = os.path.join(tmp, 'mot_longa_dentro')
        grava(mdl3, d, tokens=(n0, 1, 1, 1, 1), prompt=pl)
        rc, out = roda(tmp, rdl, mdl3, extra=('--deriva', dvl))
        confere('ALERTA DE DERIVA' not in out, 'P3. erro por token a 0,5 x k2 x l2_rel_token_max em todas as faixas NAO alerta (o veredito de L2 e independente)')

    # ---- parte 2: calibracao p1 e p2 (folga; nao e validacao)
    tm = os.environ.get('TMPDIR', '')
    g1 = os.environ.get('G1_SAIDA') or tm
    mot = os.environ.get('G2_MOTOR') or os.path.join(tm, 'g2-motor')
    dirs = {c: (os.path.join(g1, 'g1-' + c), os.path.join(mot, c + '-f32'), os.path.join(mot, c + '-emulado')) for c in ('p1', 'p2')}
    tem = all(os.path.isdir(x) for t in dirs.values() for x in t)
    if not tem:
        if os.environ.get('LASTRO_EXIGE_MODELOS') == '1':
            confere(False, 'K. dumps de p1 e p2 (referencia e motor) ausentes com LASTRO_EXIGE_MODELOS=1')
        else:
            print('IGNORADO: parte 2 (dumps de p1/p2 ausentes)')
    else:
        pior = 0.0
        for c, (r_, f_, e_) in dirs.items():
            rc, out = roda(None, r_, f_)
            razoes = [float(x) for x in re.findall(r'\| ([0-9.]+) \| (?:PASSA|REPROVA) \|', out)]
            confere(rc == 0 and len(razoes) == 40, 'K1. %s: F32 contra llama.cpp PASSA no criterio (calibracao; so mostra a folga)' % c)
            pior = max(pior, max(razoes))
            rc, out = roda(None, r_, e_, 'emulado')
            confere(rc == 0, 'K2. %s: o modo emulado passa no estrito (erro 0)' % c)
        print('FOLGA na calibracao: maior razao L2/limite sobre p1 e p2 = %.3f (por construcao <= ~0,5; nao e validacao)' % pior)
        confere(pior < 0.55, 'K3. a maior razao L2/limite em p1 e p2 fica abaixo de 0,55 (folga de pelo menos ~1,8x, esperada pela formula com k2 = 2)')
    print('\n%s: %d falhas' % ('REPROVADO' if falhas else 'TUDO OK', len(falhas)))
    return 1 if falhas else 0


if __name__ == '__main__':
    sys.exit(principal())
