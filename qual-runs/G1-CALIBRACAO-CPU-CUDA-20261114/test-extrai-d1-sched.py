#!/usr/bin/env python3
"""[v2] Teste do extrator da D1 com stderr sintetico gerado pelo MESMO printf do ggml (%20.20s etc.), com nomes de 21 e 29 caracteres."""
import sys, os, subprocess, tempfile, unittest
sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__)); EXT = os.path.join(AQUI, 'extrai-d1-sched.py')
def no(i, op, nome, be, causa, fontes):
    s = 'node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:' % (i, op, nome, '8K', be, causa, 1, 0)
    for fn, fb in fontes: s += ' %20.20s (%5.5s) [%5.5s %8.8s]' % (fn, '8K', fb, '')
    return '0.00.123.456 D ' + s
def stderr():
    L = ['0.00.1 D ## SPLIT #0: CPU # 0 inputs']
    L += [no(10, 'MUL_MAT', 'attn_post_norm-25', 'CPU', 'weights', [('x', 'CPU')]),
          no(11, 'MUL_MAT', 'ffn_shexp-25', 'CPU', 'weights', [('attn_post_norm-25', 'CPU')]),
          no(12, 'MUL_MAT', 'shared_expert_gate-25', 'CPU', 'weights', [('attn_post_norm-25', 'CPU')]),
          no(13, 'SIGMOID', 'shared_expert_gate_sigmoid-25', 'CUDA0', 'inputs', [('shared_expert_gate-25', 'CPU')]),
          no(14, 'MUL', 'ffn_shexp_gated-25', 'CUDA0', 'inputs', [('ffn_shexp-25', 'CPU'), ('shared_expert_gate_sigmoid-25', 'CUDA0')]),
          no(15, 'SOFT_MAX', 'ffn_moe_weights_norm-25', 'CPU', 'weights', [('x', 'CPU')]),
          no(16, 'ADD', 'ffn_out-25', 'CUDA0', 'inputs', [('ffn_shexp_gated-25', 'CUDA0'), ('x', 'CPU')]),
          no(17, 'ADD', 'l_out-25', 'CUDA0', 'inputs', [('ffn_out-25', 'CUDA0')]),
          no(18, 'MUL_MAT', 'ffn_shexp-26', 'CUDA0', 'weights', [('l_out-25', 'CUDA0')]),
          no(19, 'ADD', 'ffn_out-26', 'CUDA0', 'inputs', [('ffn_shexp-26', 'CUDA0')])]
    return '\n'.join(L) + '\n'
class T(unittest.TestCase):
    def roda(self, texto, *camadas):
        d = tempfile.mkdtemp(prefix='d1ext', dir=os.environ.get('TMPDIR')); e = os.path.join(d, 'e.err'); o = os.path.join(d, 'o.tsv')
        open(e, 'w').write(texto)
        r = subprocess.run([sys.executable, '-I', '-B', EXT, e, o] + list(camadas), capture_output=True, text=True)
        tsv = open(o).read() if os.path.exists(o) else ''
        for f in (e, o):
            if os.path.exists(f): os.remove(f)
        os.rmdir(d); return r.returncode, r.stdout, tsv
    def test_nomes_truncados_sigmoid_e_porta_aparecem_na_camada_25(self):
        rc, out, tsv = self.roda(stderr(), '25', '26'); self.assertEqual(rc, 0, out)
        self.assertIn('shared_expert_gate-2=CPU', out)           # a porta (nome truncado em 20)
        self.assertIn('SIGMOID shared_expert_gate_s=CUDA0', out)  # a sigmoid (nome truncado em 20, sem sufixo)
        self.assertIn('MUL ffn_shexp_gated-25=CUDA0', out); self.assertIn('SOFT_MAX ffn_moe_weights_norm=CPU', out)
        self.assertIn('camada 25 fontes de ffn_shexp_gated: ffn_shexp-25=CPU, shared_expert_gate_s=CUDA0', out)
        k25 = [l.split('\t') for l in tsv.splitlines()[1:] if l.split('\t')[1] == '25']; self.assertEqual(len(k25), 6)   # ffn_shexp-25 .. ffn_out-25, todos
        self.assertEqual([l[5] for l in k25][0], 'ffn_shexp-25'); self.assertEqual([l[5] for l in k25][-1], 'ffn_out-25')
        self.assertFalse([l for l in tsv.splitlines()[1:] if l.split('\t')[1] == '2'])   # nao confunde com a camada 2 pelo sufixo truncado
    def test_camada_pedida_so_atribui_pela_posicao(self):
        rc, out, tsv = self.roda(stderr(), '2'); self.assertEqual(rc, 1, out)   # nao ha ffn_shexp-2: nao inventa trecho
    def test_sem_saida_de_debug(self):
        rc, out, tsv = self.roda('nada\n', '25'); self.assertEqual(rc, 1)
if __name__ == '__main__': unittest.main(verbosity=2)
