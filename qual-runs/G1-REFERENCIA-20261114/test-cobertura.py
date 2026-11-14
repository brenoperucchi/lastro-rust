#!/usr/bin/env python3
"""Controles negativos do validador, sobre uma copia reduzida em memoria/pasta temporaria do dump p3 (modo longo, 1 passo)."""
import os,sys,re,shutil,struct,tempfile
sys.dont_write_bytecode=True
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import cobertura
src=sys.argv[1]; ok=0; mal=0
def muda(d,arq,fn):
    p=d+'/'+arq; t=open(p).read(); n=fn(t)          # le ANTES de abrir para escrita
    assert n!=t and n.strip(), 'mutacao nao alterou o descritor'
    open(p,'w').write(n)
def caso(nome,esperado_falha,mod=None,msg=None):
    global ok,mal
    d=tempfile.mkdtemp(prefix='cobt',dir=os.path.dirname(src))
    try:
        for f in os.listdir(src):
            if f.startswith(('s0-','s1-')): shutil.copy(os.path.join(src,f),d)
        if mod: mod(d)
        r=cobertura.confere(d,'longo',1)
        if bool(r)!=esperado_falha: mal+=1; print('FALHOU:',nome,r[:2])
        elif msg and not any(msg in x for x in r): mal+=1; print('FALHOU (motivo errado):',nome,'esperava',repr(msg),'veio',r[:2])
        else: ok+=1
    finally:
        for f in os.listdir(d): os.remove(os.path.join(d,f))
        os.rmdir(d)
def trunca(d): open(d+'/s0-l_out-0.raw','r+b').truncate(10)
def nan(d):
    p=d+'/s0-ffn_moe_weights_norm-0.raw'; b=bytearray(open(p,'rb').read()); b[0:4]=struct.pack('<f',float('nan')); open(p,'wb').write(b)
def logit_inf(d):
    p=d+'/s0-result_output.raw'; b=bytearray(open(p,'rb').read()); b[0:4]=struct.pack('<f',float('inf')); open(p,'wb').write(b)
def apaga(d): os.remove(d+'/s1-l_out-5.shape')
def shape_ruim(d): open(d+'/s0-l_out-1.shape','w').write('lixo\n')
def tipo_i32(d): muda(d,'s0-ffn_moe_weights_norm-0.shape',lambda t:t.replace('type=f32','type=i32'))
def nb_ruim(d): muda(d,'s0-l_out-0.shape',lambda t:re.sub(r'nb=(\d+),(\d+)',lambda m:'nb=%s,999999'%m.group(1),t))
def ne_ruim(d): muda(d,'s0-l_out-1.shape',lambda t:re.sub(r'ne=(\d+),(\d+)',lambda m:'ne=%s,%d'%(m.group(1),int(m.group(2))+1),t))
def logit_i32(d): muda(d,'s0-result_output.shape',lambda t:t.replace('type=f32','type=i32'))
def topk_f32(d): muda(d,'s0-ffn_moe_topk-0.shape',lambda t:t.replace('type=i32','type=f32'))
caso('intacto aprova',False)
caso('raw truncado reprova',True,trunca,'raw tem')
caso('peso NaN reprova',True,nan,'nao finito')
caso('logit Inf reprova',True,logit_inf,'nao finito')
caso('shape ausente reprova',True,apaga,'falta')
caso('descritor invalido reprova',True,shape_ruim,'descritor invalido')
caso('tipo trocado nos pesos reprova',True,tipo_i32,'esperado f32')
caso('nb incoerente reprova',True,nb_ruim,'incoerente com ne/nb')
caso('ne incoerente reprova',True,ne_ruim,'incoerente com ne/nb')
caso('logit como i32 reprova',True,logit_i32,'esperado f32')
caso('top-k como f32 reprova',True,topk_f32,'esperado i32')
print('ok=%d falha=%d'%(ok,mal)); sys.exit(1 if mal else 0)
