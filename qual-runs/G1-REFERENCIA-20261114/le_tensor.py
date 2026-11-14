#!/usr/bin/env python3
"""Leitor de referencia dos dumps do g1-dump: reconstroi um tensor pelos strides do .shape (vistas nao contiguas incluidas), nas 4 dimensoes.
le_plano(pasta, nome) -> (tipo, ne, valores): lista plana com ne[0]*ne[1]*ne[2]*ne[3] valores, indice i0 + ne0*(i1 + ne1*(i2 + ne2*i3)); o byte lido vem de i0*nb0+i1*nb1+i2*nb2+i3*nb3.
le(pasta, nome) -> (tipo, ne, [[...]]): conveniencia 2D [token][k]; RECUSA tensores com ne[2]>1 ou ne[3]>1 (nunca descarta dados em silencio).
Ex.: os 8 ids do token t do top-k vem do offset t*nb[1], nao de t*8*4."""
import re,struct,sys
sys.dont_write_bytecode=True
FMT={'f32':'f','i32':'i','f16':'e'}
def _desc(d,nome):
    t=open('%s/%s.shape'%(d,nome)).read(); m=re.fullmatch(r'type=(\S+) ne=(\d+),(\d+),(\d+),(\d+) nb=(\d+),(\d+),(\d+),(\d+) bytes=(\d+)\s*',t)
    if not m: raise ValueError('descritor invalido: '+nome)
    ty=m.group(1)
    if ty not in FMT: raise ValueError('tipo nao suportado pelo leitor: %s (%s)'%(ty,nome))
    return ty,[int(x) for x in m.groups()[1:5]],[int(x) for x in m.groups()[5:9]]
def le_plano(d,nome):
    ty,ne,nb=_desc(d,nome); raw=open('%s/%s.raw'%(d,nome),'rb').read(); f='<'+FMT[ty]; out=[]
    for i3 in range(ne[3]):
        for i2 in range(ne[2]):
            for i1 in range(ne[1]):
                base=i1*nb[1]+i2*nb[2]+i3*nb[3]
                out.extend(struct.unpack_from(f,raw,base+i0*nb[0])[0] for i0 in range(ne[0]))
    return ty,ne,out
def le(d,nome):
    ty,ne,v=le_plano(d,nome)
    if ne[2]>1 or ne[3]>1: raise ValueError('%s tem mais de 2 dimensoes (ne=%s); use le_plano'%(nome,ne))
    return ty,ne,[v[t*ne[0]:(t+1)*ne[0]] for t in range(ne[1])]
