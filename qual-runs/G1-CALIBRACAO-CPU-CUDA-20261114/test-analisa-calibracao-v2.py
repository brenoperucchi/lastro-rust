#!/usr/bin/env python3
"""[v2] Testes sinteticos do analisa-calibracao-v2.py (sem modelo, sem GPU): ruido conhecido, ruido zero, controles negativos
(NaN, Inf, tipo trocado, tamanho errado, arquivo ausente, contexto diferente, camada de CPU diferente) e roteamento.
Uso: python3 -I -B test-analisa-calibracao.py   (opcional: pasta de um dump CPU real do G-1 como 1o argumento para o teste de ruido zero real)"""
import sys, os, shutil, subprocess, tempfile, unittest, re
sys.dont_write_bytecode = True
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__)); ANA = os.path.join(AQUI, 'analisa-calibracao-v2.py')
DUMP_REAL = sys.argv[1] if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]) else None
sys.argv = sys.argv[:1]
L, S, T, D, V = 4, 2, 3, 8, 16

def escreve(d, nome, arr, ty, nb=None, extra_bytes=None):
    """arr em forma logica (ne3,ne2,ne1,ne0); nb em bytes (default contiguo)."""
    ne = list(arr.shape[::-1]); sz = 4
    nb = nb or [sz, sz * ne[0], sz * ne[0] * ne[1], sz * ne[0] * ne[1] * ne[2]]
    by = sz + sum((ne[i] - 1) * nb[i] for i in range(4))
    buf = bytearray(by if extra_bytes is None else extra_bytes)
    dt = '<f4' if ty == 'f32' else '<i4'
    v = np.ndarray(shape=arr.shape, dtype=dt, buffer=buf, strides=(nb[3], nb[2], nb[1], nb[0]))
    v[...] = arr
    open(os.path.join(d, nome + '.raw'), 'wb').write(bytes(buf))
    open(os.path.join(d, nome + '.shape'), 'w').write('type=%s ne=%s nb=%s bytes=%d\n' % (ty, ','.join(map(str, ne)), ','.join(map(str, nb)), by))

def faz(d, seed=1):
    os.makedirs(d); rng = np.random.default_rng(seed); logits = {}
    for s in range(S + 1):
        t = T if s == 0 else 1
        escreve(d, 's%d-model.input_embed' % s, rng.standard_normal((1, 1, t, D)).astype(np.float32), 'f32')
        for l in range(L):
            escreve(d, 's%d-l_out-%d' % (s, l), (rng.standard_normal((1, 1, t, D)) * 3).astype(np.float32), 'f32')
            ids = np.stack([rng.permutation(16)[:8] for _ in range(t)]).astype(np.int32)           # (t,8)
            w = np.sort(rng.random((t, 8)).astype(np.float32) + 0.1, axis=1)[:, ::-1].copy()       # probabilidades pre-normalizacao
            wn = (w / w.sum(axis=1, keepdims=True)).astype(np.float32)
            # topk como vista com lacunas (stride de token = 16 ids), como no llama.cpp
            escreve(d, 's%d-ffn_moe_topk-%d' % (s, l), ids.reshape(1, 1, t, 8), 'i32', nb=[4, 64, 64 * t, 64 * t], extra_bytes=4 + 7 * 4 + (t - 1) * 64)
            escreve(d, 's%d-ffn_moe_weights-%d' % (s, l), w.reshape(1, t, 8, 1), 'f32')
            escreve(d, 's%d-ffn_moe_weights_norm-%d' % (s, l), wn.reshape(1, 1, t, 8), 'f32')
        lg = rng.standard_normal((1, 1, 1, V)).astype(np.float32); lg[0, 0, 0, s + 3] = 9.0; logits[s] = lg
        escreve(d, 's%d-result_output' % s, lg, 'f32')
    ids_txt(d)

def ids_txt(d):
    with open(os.path.join(d, 'ids.txt'), 'w') as f:
        f.write('prompt_ids: 1 2 3\n')
        for s in range(S + 1):
            raw = np.frombuffer(open(os.path.join(d, 's%d-result_output.raw' % s), 'rb').read(), '<f4'); o = np.sort(raw)
            f.write('step %d argmax %d top1 %g top2 %g margin %g\n' % (s, int(np.argmax(raw)), o[-1], o[-2], o[-1] - o[-2]))

def edita(d, nome, fn):
    """aplica fn ao array float/int do tensor (contiguo) e regrava mantendo o descritor."""
    p = os.path.join(d, nome + '.raw'); sh = open(os.path.join(d, nome + '.shape')).read()
    ty = re.search(r'type=(\S+)', sh).group(1); dt = '<f4' if ty == 'f32' else '<i4'
    a = np.frombuffer(open(p, 'rb').read(), dt).copy(); fn(a); open(p, 'wb').write(a.astype(dt).tobytes())

def sub(p, a, b, modo='t'):
    with open(p) as f: t = f.read()
    assert a in t, (p, a)
    with open(p, 'w') as f: f.write(t.replace(a, b))

def roda(*args, saida):
    r = subprocess.run([sys.executable, '-I', '-B', ANA, '--camadas', str(L), '--passos', str(S), '--saida', saida] + list(args), capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

class T_(unittest.TestCase):
    @classmethod
    def setUpClass(c):
        c.tmp = tempfile.mkdtemp(prefix='anacal', dir=os.environ.get('TMPDIR'))
        c.ref = os.path.join(c.tmp, 'ref'); faz(c.ref)
    @classmethod
    def tearDownClass(c):
        shutil.rmtree(c.tmp, ignore_errors=True)
    def copia(self, nome):
        d = os.path.join(self.tmp, nome); shutil.copytree(self.ref, d); return d
    def tabela(self, md):
        i = md.index('## Ruido(i) por camada'); return md[i:md.index('## Camada de fronteira')]
    def out(self, nome): return os.path.join(self.tmp, 'out-' + nome)

    def test_zero_sai_zero(self):
        cu = self.copia('zero')
        rc, o = roda('--par', 'z', self.ref, cu, '0', '--oficial', 'z', saida=self.out('zero'))
        self.assertEqual(rc, 0, o); md = open(os.path.join(self.out('zero'), 'RESULTADO.md')).read()
        self.assertIn('Ruido zero em todas as metricas', md)
        for ln in open(os.path.join(self.out('zero'), 'resultado.tsv')).read().splitlines()[1:]:
            f = ln.split('\t'); self.assertEqual(f[4:8], ['0', '0', '0', '0'], ln)

    def test_ruido_conhecido(self):
        cu = self.copia('ruido')
        # camada 2, passo 0, token 1, k 5: +0.01 ; camada 3 passo 1: logit do passo 1 +0.5 numa posicao
        edita(cu, 's0-l_out-2', lambda a: a.__setitem__(1 * D + 5, a[1 * D + 5] + np.float32(0.01)))
        edita(cu, 's1-result_output', lambda a: a.__setitem__(0, a[0] + np.float32(0.5)))
        rc, o = roda('--par', 'r', self.ref, cu, '2', '--oficial', 'r', saida=self.out('ruido'))
        self.assertEqual(rc, 0, o)
        a = np.frombuffer(open(os.path.join(self.ref, 's0-l_out-2.raw'), 'rb').read(), '<f4').astype(np.float64).reshape(T, D)
        c = np.frombuffer(open(os.path.join(cu, 's0-l_out-2.raw'), 'rb').read(), '<f4').astype(np.float64).reshape(T, D)
        d = c - a; am = np.abs(d).max(); esp_rel = am / np.abs(a).max(); esp_l2 = np.sqrt((d * d).sum()) / np.sqrt((a * a).sum())
        esp_l2t = max(np.linalg.norm(d[t]) / np.linalg.norm(a[t]) for t in range(T))
        linhas = [ln.split('\t') for ln in open(os.path.join(self.out('ruido'), 'resultado.tsv')).read().splitlines()[1:]]
        x = [f for f in linhas if f[1] == 's0-l_out-2'][0]
        for got, esp in zip(x[4:8], (am, esp_rel, esp_l2, esp_l2t)): self.assertAlmostEqual(float(got), float(esp), delta=abs(float(esp)) * 1e-6 + 1e-12)
        lg = [f for f in linhas if f[1] == 's1-result_output'][0]
        self.assertAlmostEqual(float(lg[4]), 0.5, places=6)
        md = open(os.path.join(self.out('ruido'), 'RESULTADO.md')).read()
        self.assertIn('| 2 | ', md); self.assertNotIn('Ruido zero em todas', md)

    def test_nan_reprova(self):
        cu = self.copia('nan'); edita(cu, 's1-l_out-3', lambda a: a.__setitem__(2, np.nan))
        rc, o = roda('--par', 'n', self.ref, cu, '1', '--oficial', 'n', saida=self.out('nan'))
        self.assertEqual(rc, 3, o); self.assertIn('s1-l_out-3', o); self.assertIn('nao finitos', o)

    def test_inf_nos_logits_reprova(self):
        cu = self.copia('inf'); edita(cu, 's2-result_output', lambda a: a.__setitem__(0, np.inf))
        rc, o = roda('--par', 'i', self.ref, cu, '1', saida=self.out('inf'))
        self.assertEqual(rc, 3, o); self.assertIn('s2-result_output', o)

    def test_tipo_trocado_sem_prova(self):
        cu = self.copia('tipo'); p = os.path.join(cu, 's1-l_out-1.shape'); sub(p, 'type=f32', 'type=i32')
        rc, o = roda('--par', 't', self.ref, cu, '1', saida=self.out('tipo'))
        self.assertEqual(rc, 4, o); self.assertIn('tem de ser f32', o)

    def test_topk_como_f32_sem_prova(self):
        cu = self.copia('topk'); p = os.path.join(cu, 's0-ffn_moe_topk-0.shape'); sub(p, 'type=i32', 'type=f32')
        rc, o = roda('--par', 't', self.ref, cu, '1', saida=self.out('topk')); self.assertEqual(rc, 4, o)

    def test_tamanho_errado_sem_prova(self):
        cu = self.copia('tam'); p = os.path.join(cu, 's1-l_out-2.raw'); b = open(p, 'rb').read(); fh = open(p, 'wb'); fh.write(b[:-4]); fh.close()
        rc, o = roda('--par', 't', self.ref, cu, '1', saida=self.out('tam')); self.assertEqual(rc, 4, o); self.assertIn('raw tem', o)

    def test_shape_incoerente_sem_prova(self):
        cu = self.copia('shp'); p = os.path.join(cu, 's1-l_out-2.shape'); sub(p, 'bytes=32', 'bytes=64'); sub(p, 'ne=8,1', 'ne=8,2')
        rc, o = roda('--par', 't', self.ref, cu, '1', saida=self.out('shp')); self.assertEqual(rc, 4, o)

    def test_arquivo_ausente_sem_prova(self):
        cu = self.copia('aus'); os.remove(os.path.join(cu, 's2-ffn_moe_weights-1.raw'))
        rc, o = roda('--par', 'a', self.ref, cu, '1', saida=self.out('aus')); self.assertEqual(rc, 4, o); self.assertIn('falta', o)

    def test_contexto_diferente_sem_prova(self):
        cu = self.copia('ctx'); edita(cu, 's2-model.input_embed', lambda a: a.__setitem__(0, a[0] + 1))
        rc, o = roda('--par', 'c', self.ref, cu, '1', saida=self.out('ctx')); self.assertEqual(rc, 4, o); self.assertIn('contextos diferentes', o)

    def test_prompt_diferente_sem_prova(self):
        cu = self.copia('pr'); p = os.path.join(cu, 'ids.txt'); sub(p, '1 2 3', '1 2 4')
        rc, o = roda('--par', 'p', self.ref, cu, '1', saida=self.out('pr')); self.assertEqual(rc, 4, o)

    def test_camada_de_cpu_diferente_reprova(self):
        cu = self.copia('cpu'); edita(cu, 's0-l_out-0', lambda a: a.__setitem__(0, a[0] + np.float32(1e-6)))
        rc, o = roda('--par', 'c', self.ref, cu, '2', saida=self.out('cpu')); self.assertEqual(rc, 3, o); self.assertIn('CPU-NAO-IDENTICO', o)

    def test_portao_ngl0_diferente_reprova(self):
        cu = self.copia('portao'); edita(cu, 's1-result_output', lambda a: a.__setitem__(1, a[1] + np.float32(1e-7)))
        rc, o = roda('--par', 'g', self.ref, cu, '99', saida=self.out('portao')); self.assertEqual(rc, 3, o); self.assertIn('portao', o)

    def test_roteamento_quase_empate_e_larga(self):
        cu = self.copia('rot')
        ref_ids = np.frombuffer(open(os.path.join(self.ref, 's0-ffn_moe_topk-2.raw'), 'rb').read(), '<i4')
        # token 0: troca o 8o expert por outro fora do conjunto, com pesos IGUAIS (quase-empate); token 1: troca com pesos muito diferentes (larga)
        w = np.frombuffer(open(os.path.join(self.ref, 's0-ffn_moe_weights-2.raw'), 'rb').read(), '<f4').reshape(T, 8)
        def troca(a):
            for t in range(2):
                fora = [e for e in range(16) if e not in set(a[t * 16:t * 16 + 8])][0]; a[t * 16 + 7] = fora
        edita(cu, 's0-ffn_moe_topk-2', troca)   # nb1 = 64 bytes = 16 ids: linhas de 16 posicoes
        def pesos(a):
            a.reshape(T, 8)[1, 7] = w[1, 7] + 5.0   # token 1: peso do expert novo muito diferente do que saiu
        edita(cu, 's0-ffn_moe_weights-2', pesos)
        # token 0: ruido nos pesos dos comuns maior que zero e o par fora/dentro com peso proximo
        def pesos0(a):
            v = a.reshape(T, 8); v[0, 0] += np.float32(0.01); v[0, 7] = w[0, 7] + np.float32(0.005)
        edita(cu, 's0-ffn_moe_weights-2', lambda a: (pesos0(a), pesos(a)))
        rc, o = roda('--par', 'r', self.ref, cu, '1', saida=self.out('rot'))
        self.assertEqual(rc, 0, o); md = open(os.path.join(self.out('rot'), 'RESULTADO.md')).read()
        m = re.search(r'conjunto diferente: (\d+) \(quase-empate: (\d+), divergencia larga: (\d+)\)', md)
        self.assertEqual(tuple(int(x) for x in m.groups()), (2, 1, 1), md)

    def test_determinismo(self):
        a = self.copia('da'); b = self.copia('db'); c = self.copia('dc'); edita(c, 's1-l_out-1', lambda x: x.__setitem__(0, x[0] + np.float32(1e-5)))
        rc, o = roda('--par', 'x', self.ref, a, '0', '--oficial', 'x', '--det', 'ab', a, b, 'x', saida=self.out('det1')); self.assertEqual(rc, 0, o)
        self.assertIn('IDENTICO bit a bit', open(os.path.join(self.out('det1'), 'RESULTADO.md')).read())
        rc, o = roda('--par', 'x', self.ref, a, '1', '--par', 'y', self.ref, c, '1', '--oficial', 'x', '--det', 'ac', a, c, 'y', saida=self.out('det2')); self.assertEqual(rc, 0, o)
        md = open(os.path.join(self.out('det2'), 'RESULTADO.md')).read(); self.assertIn('DIFERENTE em 1 arquivos', md); self.assertIn('Ruido oficial (maximo sobre): x, y', md)


    # ---- v2: zona de transicao (camada de fronteira B = K-1; aqui K=3, B=2)
    def test_v2_diferenca_na_camada_antes_da_fronteira_reprova(self):
        cu = self.copia('fa'); edita(cu, 's0-l_out-1', lambda a: a.__setitem__(0, np.nextafter(np.float32(a[0]), np.float32(10))))
        rc, o = roda('--par', 'f', self.ref, cu, '3', saida=self.out('fa')); self.assertEqual(rc, 3, o); self.assertIn('CPU-NAO-IDENTICO', o); self.assertIn('s0-l_out-1', o)

    def test_v2_fronteira_acima_do_limite_reprova(self):
        cu = self.copia('fb'); edita(cu, 's0-l_out-2', lambda a: a.__setitem__(1, a[1] + np.float32(1e-3)))
        rc, o = roda('--par', 'f', self.ref, cu, '3', saida=self.out('fb')); self.assertEqual(rc, 3, o); self.assertIn('FRONTEIRA-ACIMA-DO-LIMITE', o)

    def test_v2_fronteira_nan_reprova(self):
        cu = self.copia('fn'); edita(cu, 's1-l_out-2', lambda a: a.__setitem__(0, np.nan))
        rc, o = roda('--par', 'f', self.ref, cu, '3', saida=self.out('fn')); self.assertEqual(rc, 3, o); self.assertIn('nao finitos', o)

    def test_v2_fronteira_topk_diferente_reprova(self):
        cu = self.copia('ft')
        def troca(a): a[7] = [e for e in range(16) if e not in set(a[:8])][0]
        edita(cu, 's1-ffn_moe_topk-2', troca)
        rc, o = roda('--par', 'f', self.ref, cu, '3', saida=self.out('ft')); self.assertEqual(rc, 3, o); self.assertIn('top-8 diferente na camada de fronteira', o)

    def test_v2_fronteira_pequena_passa_e_e_relatada_fora_do_oficial(self):
        cu = self.copia('fp')
        edita(cu, 's0-l_out-2', lambda a: a.__setitem__(5, np.nextafter(np.float32(a[5]), np.float32(100))))   # 1 ulp
        rc, o = roda('--par', 'f', self.ref, cu, '3', '--oficial', 'f', saida=self.out('fp')); self.assertEqual(rc, 0, o)
        md = open(os.path.join(self.out('fp'), 'RESULTADO.md')).read()
        self.assertIn('Camada de fronteira', md); self.assertIn('f (camada 2)', md); self.assertIn('DENTRO do limite', md)
        self.assertIn('Ruido zero em todas as metricas', md)            # a fronteira nao entra no ruido oficial
        self.assertNotIn('\n| 2 | 0', self.tabela(md))                   # nem na tabela por camada
        linhas = [ln.split('\t') for ln in open(os.path.join(self.out('fp'), 'resultado.tsv')).read().splitlines()[1:]]
        x = [f for f in linhas if f[1] == 's0-l_out-2'][0]; self.assertEqual(x[3], 'fronteira'); self.assertGreater(float(x[4]), 0)

    def test_v2_ruido_oficial_so_camadas_na_gpu(self):
        cu = self.copia('fo'); edita(cu, 's0-l_out-3', lambda a: a.__setitem__(0, a[0] + np.float32(0.5)))
        rc, o = roda('--par', 'f', self.ref, cu, '3', '--oficial', 'f', saida=self.out('fo')); self.assertEqual(rc, 0, o)
        md = open(os.path.join(self.out('fo'), 'RESULTADO.md')).read(); self.assertIn('| 3 | 0.5', md); self.assertNotIn('\n| 2 | ', self.tabela(md))

    def test_v2_portao_sem_fronteira(self):
        cu = self.copia('fg'); edita(cu, 's0-l_out-2', lambda a: a.__setitem__(1, np.nextafter(np.float32(a[1]), np.float32(100))))
        rc, o = roda('--par', 'g', self.ref, cu, '99', saida=self.out('fg')); self.assertEqual(rc, 3, o)   # ngl 0: nenhuma tolerancia

    @unittest.skipUnless(DUMP_REAL, 'sem dump CPU real')
    def test_ruido_zero_real(self):
        rc, o = subprocess.run([sys.executable, '-I', '-B', ANA, '--saida', self.out('real'), '--par', 'real', DUMP_REAL, DUMP_REAL, '0', '--oficial', 'real'], capture_output=True, text=True).returncode, ''
        self.assertEqual(rc, 0); self.assertIn('Ruido zero em todas', open(os.path.join(self.out('real'), 'RESULTADO.md')).read())

if __name__ == '__main__': unittest.main(verbosity=2)
