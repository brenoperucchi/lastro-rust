#!/usr/bin/env python3
"""Confere um dump do g1-dump: nomes obrigatorios por passo e camada; para CADA .raw obrigatorio: tipo esperado (i32 no top-k, f32 nos demais), tamanho exato = bytes do .shape e
bytes = tipo + soma((ne-1)*nb) (leitura por strides, vistas nao contiguas incluidas); finitude dos logits e dos pesos normalizados; soma dos pesos normalizados = 1 por token;
na camada 39 do passo 0 so existe o ultimo token. Uso: cobertura.py <pasta> <completo|longo> <n_passos>. Sai com 1 em qualquer falha."""
import sys,os,struct,re,math
sys.dont_write_bytecode=True
TS={'f32':4,'i32':4,'f16':2,'bf16':2}
def le_shape(f):
    t=open(f).read(); m=re.fullmatch(r'type=(\S+) ne=(\d+),(\d+),(\d+),(\d+) nb=(\d+),(\d+),(\d+),(\d+) bytes=(\d+)\s*',t)
    if not m: raise ValueError('descritor invalido: '+f)
    g=m.groups(); return g[0],[int(x) for x in g[1:5]],[int(x) for x in g[5:9]],int(g[9])
def confere(d,modo,n):
    fs=set(os.listdir(d)); L=40; falhas=[]
    comp=['model.input_embed'] if modo=='completo' else []
    nomes0=comp+(['result_norm'] if modo=='completo' else [])+['result_output']
    por=['l_out','ffn_moe_topk','ffn_moe_weights_norm']
    if modo=='completo': por+=['attn_norm','attn_residual','attn_post_norm','ffn_out','ffn_shexp_gated','ffn_moe_weights','attn_output']
    gdn=['linear_attn_out','new_state','conv_state_last'] if modo=='completo' else []
    for s in range(n+1):
        nomes=list(nomes0)+['%s-%d'%(c,i) for c in por for i in range(L)]+['%s-%d'%(c,i) for c in gdn for i in range(L) if i%4!=3]
        for nm in nomes:
            b='s%d-%s'%(s,nm)
            if b+'.raw' not in fs or b+'.shape' not in fs: falhas.append('falta '+b); continue
            try: ty,ne,nb,by=le_shape(os.path.join(d,b+'.shape'))
            except Exception as e: falhas.append(str(e)); continue
            sz=os.path.getsize(os.path.join(d,b+'.raw'))
            if sz!=by: falhas.append('%s: raw tem %d bytes, shape declara %d'%(b,sz,by)); continue
            esperado='i32' if nm.startswith('ffn_moe_topk') else 'f32'
            if ty!=esperado: falhas.append('%s: tipo %s, esperado %s'%(b,ty,esperado)); continue
            if min(ne)<1 or nb[0]!=TS[ty]: falhas.append('%s: dimensoes ou nb0 invalidos'%b); continue
            if by!=TS[ty]+sum((ne[i]-1)*nb[i] for i in range(4)): falhas.append('%s: bytes incoerente com ne/nb'%b); continue
            if nm=='result_output' or nm.startswith('ffn_moe_weights_norm'):
                raw=open(os.path.join(d,b+'.raw'),'rb').read()
                at=lambda k,t: struct.unpack_from('<f',raw,k*nb[0]+t*nb[1])[0]   # leitura pelos strides do descritor
                bad=False
                for t in range(ne[1]):
                    vs=[at(k,t) for k in range(ne[0])]
                    if any(not math.isfinite(x) for x in vs): falhas.append('%s: valor nao finito (token %d)'%(b,t)); bad=True; break
                    if nm.startswith('ffn_moe_weights_norm') and abs(sum(vs)-1)>1e-3: falhas.append('%s: soma dos pesos do token %d fora de 1'%(b,t)); bad=True; break
                if bad: continue
        if s==0 and modo=='completo':
            try:
                ne38=le_shape('%s/s0-l_out-38.shape'%d)[1][1]; ne39=le_shape('%s/s0-l_out-39.shape'%d)[1][1]
                if ne39!=1 or ne38<1: falhas.append('camada 39 do passo 0 deveria ter 1 token (tem %d; camada 38 tem %d)'%(ne39,ne38))
            except Exception as e: falhas.append(str(e))
    extra=[f for f in fs if ' (' in f]
    if extra: falhas.append('copias reshaped: %d'%len(extra))
    return falhas
if __name__=='__main__':
    f=confere(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    print('falhas:',len(f),f[:5]); sys.exit(1 if f else 0)
