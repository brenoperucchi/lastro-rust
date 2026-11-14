#!/usr/bin/env python3
"""Confere o leitor de referencia: numero de valores = produto(ne) em todo .shape do dump, new_state (3D contiguo) igual a leitura densa do .raw,
top-k pelo offset nb[1], conv_state_last (vista nao contigua) pelas lacunas, e recusa de 3D em le(). Uso: test-le-tensor.py <pasta-de-um-dump-completo>"""
import os,sys,struct
sys.dont_write_bytecode=True; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import le_tensor as L
d=sys.argv[1]; ok=0; mal=0
def chk(n,c):
    global ok,mal
    if c: ok+=1
    else: mal+=1; print('FALHOU:',n)
nomes=sorted(f[:-6] for f in os.listdir(d) if f.endswith('.shape'))
cont=0
for n in nomes:
    ty,ne,v=L.le_plano(d,n)
    if len(v)!=ne[0]*ne[1]*ne[2]*ne[3]: chk('contagem '+n,False)
    else: cont+=1
chk('contagem de valores em %d tensores'%len(nomes),cont==len(nomes))
ty,ne,v=L.le_plano(d,'s0-new_state-0'); raw=open(d+'/s0-new_state-0.raw','rb').read()
chk('new_state tem %d valores (3D)'%(128*128*32),len(v)==128*128*32)
dens=struct.unpack('<%df'%(len(raw)//4),raw); chk('new_state == leitura densa (contiguo)',list(dens)==v)
chk('ultima cabeca de new_state presente',v[-1]==dens[-1])
ty,ne,tk=L.le(d,'s0-ffn_moe_topk-0'); raw=open(d+'/s0-ffn_moe_topk-0.raw','rb').read()
chk('top-k token 1 pelo offset nb[1]',tk[1]==list(struct.unpack_from('<8i',raw,512)))
ty,ne,cs=L.le(d,'s1-conv_state_last-0'); chk('conv_state_last 3 x 8192 valores',len(cs)==ne[1] and len(cs[0])==3)
try: L.le(d,'s0-new_state-0'); chk('le() recusa 3D',False)
except ValueError: chk('le() recusa 3D',True)
print('ok=%d falha=%d'%(ok,mal)); sys.exit(1 if mal else 0)
