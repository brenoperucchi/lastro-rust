import struct,sys,collections,re,hashlib,os
p=sys.argv[1]; f=open(p,'rb')
def r(fmt):
    n=struct.calcsize(fmt); return struct.unpack(fmt,f.read(n))
def rs(): (n,)=r('<Q'); return f.read(n).decode('utf8','replace')
SZ={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
def rv(t):
    if t==8: return rs()
    if t==9:
        (et,)=r('<I'); (n,)=r('<Q'); 
        if et==8:
            for _ in range(n): rs()
            return 'str[%d]'%n
        sz=struct.calcsize(SZ[et])
        if n<=64: return list(r('<%d%s'%(n,SZ[et][1:])))
        f.seek(sz*n,1); return 'arr[%d]'%n
    return r(SZ[t])[0]
assert f.read(4)==b'GGUF'
ver,=r('<I'); nt,=r('<Q'); nkv,=r('<Q')
kv={}
for _ in range(nkv):
    k=rs(); t,=r('<I'); kv[k]=rv(t)
TN={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',30:'BF16',42:'Q2_0'}
ts=[]
for _ in range(nt):
    n=rs(); nd,=r('<I'); dims=r('<%dQ'%nd); ty,=r('<I'); off,=r('<Q'); ts.append((n,dims,TN.get(ty,'T%d'%ty),off))
print('file',os.path.basename(p),'bytes',os.path.getsize(p),'version',ver,'tensors',nt,'kv',nkv)
for k,v in kv.items():
    print('KV',k,'=',v if len(str(v))<400 else str(v)[:60]+'...')
c=collections.Counter(); b=collections.Counter()
pat=lambda n: re.sub(r'\.\d+\.','.N.',n)
for n,d,t,o in ts: c[(pat(n),t)]+=1
for (n,t),k in sorted(c.items()): 
    ex=[x for x in ts if pat(x[0])==n][0]
    print('T',n,t,'x%d'%k,list(ex[1]))

# manifesto completo: uma linha por tensor (nome integral, tipo, dims, offset relativo aos dados, bytes pela diferenca de offsets)
data_start=(f.tell()+31)//32*32
if len(sys.argv)>2:
    srt=sorted(ts,key=lambda x:x[3])
    ends={x[0]:(srt[i+1][3] if i+1<len(srt) else os.path.getsize(p)-data_start) for i,x in enumerate(srt)}
    h=hashlib.sha256()
    with open(sys.argv[2],'w') as o:
        o.write('nome\ttipo\tdims\toffset\tbytes\n')
        for n,d,t,off in ts: o.write('%s\t%s\t%s\t%d\t%d\n'%(n,t,'x'.join(map(str,d)),off,ends[n]-off))
    print('manifesto',sys.argv[2],'tensores',len(ts))
