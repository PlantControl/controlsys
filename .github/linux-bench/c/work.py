import sys; from slib import *; from slib import _lap
def w(L,f,l): x=F(l); return x
def sq(x): return x[0] if isinstance(x,tuple) else x
def poles(L,g):
    A=g['A'].copy(order='F'); n=len(A); wr,wi=F(n),F(n); d=F(1); q=ct.c_int; info=q(0); P=lambda x:x.ctypes.data_as(ct.c_void_p)
    def go(W,l): _lap.dgeev_(b'N',b'N',ct.byref(q(n)),P(A),ct.byref(q(n)),P(wr),P(wi),P(d),ct.byref(q(1)),P(d),ct.byref(q(1)),P(W),ct.byref(q(l)),ct.byref(info))
    W=F(1); go(W,-1); go(F(int(W[0])),int(W[0])); return np.array([wr,wi])
def ric(dico):
    def f(L,g):
        A=g['A'].copy(order='F'); B=g['B']; n=len(A); G=np.asfortranarray(B@B.T); Q=np.asfortranarray(np.eye(n)); rc=DR(); wr,wi=F(2*n),F(2*n); Sx,U=F(2*n,2*n),F(2*n,2*n); l=66*n; info=IR()
        L('sb02md',dico,'I','U','N','S',n,A,n,G,n,Q,n,rc,wr,wi,Sx,2*n,U,2*n,I(2*n),F(l),l,I(2*n),info); assert info.v==0,info.v
        return Q
    return f
def lyap(dico):
    def f(L,g):
        A=g['A'].copy(order='F'); n=len(A); X=np.asfortranarray(-np.eye(n)); U=F(n,n); sc,sep,fe=DR(),DR(),DR(); l=max(n*n,66*n); info=IR()
        L('sb03md',dico,'X','N','T',n,A,n,U,n,X,n,sc,sep,fe,F(n),F(n),I(n*n),F(l),l,info); assert info.v==0,info.v
        return X/sc.v
    return f
def gramf(L,g):
    A=g['A'].copy(order='F'); n,m=g['B'].shape; b=F(n,max(n,m)); b[:,:m]=g['B']; Q=F(n,n); sc=DR(); info=IR(); l=max(n*n,66*n)
    L('sb03od','D','N','T',n,m,A,n,Q,n,b,n,sc,F(n),F(n),F(l),l,info); assert info.v==0,info.v
    R=np.triu(b[:n,:n])/sc.v; return R
def h2(L,g):
    A,B,C,D=(g[x].copy(order='F') for x in 'ABCD'); n,m=B.shape; p=len(C); nq,iw,info=IR(),IR(),IR(); l=2*(m*(n+m)+max(n*(n+5),m*(m+2),4*p)+n*(max(n,p)+4)+min(n,p))+66*n
    r=L('ab13bd','C','H',n,m,p,A,n,B,n,C,p,D,p,nq,0.,F(l),l,iw,info,ret=ct.c_double); assert info.v==0,info.v
    return np.array([r])
def hinf(L,g,dico='C',tol=1e-10):
    A,B,C,D=(g[x].copy(order='F') for x in 'ABCD'); n,m=B.shape; p=len(C); E=F(1,1); fp=np.array([0.,1.]); gp=F(2); info=IR(); l=15*n*n+400*n+2000; lc=4*(n+m)*(n+p)+1000
    L('ab13dd',dico,'I','S','D',n,m,p,fp,A,n,E,1,B,n,C,p,D,p,gp,tol,I(n),F(l),l,np.zeros(lc,complex),lc,info); assert info.v==0,info.v
    return np.array([gp[0]/gp[1],fp[0]])
def hsv(L,g):
    A,B,C=(g[x].copy(order='F') for x in 'ABC'); n,m=B.shape; p=len(C); ns,info=IR(),IR(); h=F(n); l=2*(n*(max(n,m,p)+5)+n*(n+1)//2)+66*n
    L('ab13ad','D','N',n,m,p,1.,A,n,B,n,C,p,ns,h,F(l),l,info,ret=ct.c_double); assert info.v==0,info.v
    return h
def balred(L,g):
    A,B,C=(g[x].copy(order='F') for x in 'ABC'); n,m=B.shape; p=len(C); nr,iw,info=IR(n//5),IR(),IR(); h=F(n); l=2*(n*(2*n+max(n,m,p)+5)+n*(n+1)//2)+66*n
    L('ab09ad','D','B','N','F',n,m,p,nr,A,n,B,n,C,p,h,0.,I(n),F(l),l,iw,info); assert info.v==0,info.v
    r=nr.v; return np.concatenate([A[:r,:r].ravel(),B[:r].ravel(),C[:,:r].ravel()])
def minreal(L,g):
    A=g['A'].copy(order='F'); n,m=g['B'].shape; p=len(g['C']); q=max(m,p); B=F(n,q); B[:,:m]=g['B']; C=F(q,n); C[:p]=g['C']; nr,info=IR(),IR(); l=66*(n+3*q)
    L('tb01pd','M','S',n,m,p,A,n,B,n,C,q,nr,0.,I(n+q),F(l),l,info); assert info.v==0,info.v
    return np.array([float(nr.v)])
OM=np.logspace(-2,1,200)
def freq(L,g):
    A,B,C=(g[x].copy(order='F') for x in 'ABC'); n,m=B.shape; p=len(C); out=np.zeros((200,m,p),complex); P=lambda x:x.ctypes.data_as(ct.c_void_p)
    r=ct.CDLL(S+f'build/{L.kind}/floop.dylib').floop(n,m,p,P(A),P(B),P(C),P(g['D']),P(OM),200,P(out)); assert r==0,r
    out=out.transpose(0,2,1); return np.stack([out.real,out.imag],-1)
def c2d(L,g):
    A,B=g['A'],g['B']; n=len(A); X,H=F(n,n),F(n,n); info=IR(); l=2*n*n
    L('mb05nd',n,.2,A,n,X,n,H,n,0.,I(n),F(l),l,info); assert info.v==0,info.v
    return np.hstack([X,H@B])
def tustin(L,g):
    A,B,C,D=(g[x].copy(order='F') for x in 'ABCD'); n,m=B.shape; p=len(C); l=66*n; iw=I(n); W=F(l)
    if L.kind=='c':
        f=L.h.ab04md; f.restype=ct.c_int; P=lambda x:x.ctypes.data_as(ct.c_void_p); q=ct.c_int; r=f(ct.c_char(b'C'),q(n),q(m),q(p),ct.c_double(1.),ct.c_double(10.),P(A),q(n),P(B),q(n),P(C),q(p),P(D),q(p),P(iw),P(W),q(l)); assert r==0,r
    else:
        info=IR(); L('ab04md','C',n,m,p,1.,10.,A,n,B,n,C,p,D,p,iw,W,l,info); assert info.v==0
    return A
UU=load('u')['U']
def sim(L,g):
    A,B,C,D=(g[x] for x in 'ABCD'); n,m=B.shape; p=len(C); Y=F(p,2000); info=IR(); x=F(n)
    L('tf01md',n,m,p,2000,A,n,B,n,C,p,D,p,UU,m,x,Y,p,F(n),info); assert info.v==0
    return Y
def place(L,g):
    A=g['A'].copy(order='F'); B=g['B']; n,m=B.shape; e=np.linalg.eigvals(A)-.2; e=np.r_[e[e.imag!=0],e[e.imag==0]]; wr,wi=F(n),F(n); wr[:]=e.real; wi[:]=e.imag; a,b,c,iw,info=IR(),IR(),IR(),IR(),IR(); K=F(m,n); Z=F(n,n); l=66*n
    L('sb01bd','C',n,m,n,-1e9,A,n,B,n,wr,wi,a,b,c,K,m,Z,n,0.,F(l),l,iw,info); assert info.v==0,info.v
    return -K
def syn(L,g,kind):
    A,B,C,D=(g[x] for x in 'ABCD'); n=len(A); m=np_=6; AK,BK,CK,DK=F(n,n),F(n,2),F(2,n),F(2,2); rc=F(4); info=IR(); l=60*n*n+2000*n+5000; W=F(l); iw=I(max(n*n,2*n+40)); bw=I(2*n)
    if kind=='h2': L('sb10hd',n,m,np_,2,2,A,n,B,n,C,np_,D,np_,AK,n,BK,n,CK,2,DK,2,rc,0.,iw,W,l,bw,info); gam=0
    else:
        gm=DR(100.); AC,BC,CC,DC=F(2*n,2*n),F(2*n,4),F(4,2*n),F(4,4)
        L('sb10ad',1,n,m,np_,2,2,gm,A,n,B,n,C,np_,D,np_,AK,n,BK,n,CK,2,DK,2,AC,2*n,BC,2*n,CC,4,DC,4,rc,1e-6,0.,iw,len(iw),W,l,bw,2*n,info); gam=gm.v
    assert info.v==0,info.v
    return np.concatenate([[gam],AK.ravel(),BK.ravel(),CK.ravel(),DK.ravel()])
T={'poles':('chain',poles),'care':('chain',ric('C')),'dare':('dchain',ric('D')),'lyap':('chain',lyap('C')),'dlyap':('dchain',lyap('D')),'gramf':('dchain',gramf),'h2':('chain0_',h2),'hinf':('chain',hinf),'hsv':('dchain',hsv),'balred':('dchain',balred),'minreal':('minr',minreal),'freq':('chain',freq),'c2d':('chain',c2d),'tustin':('chain',tustin),'sim':('dchain',sim),'place':('chain',place),'h2syn':('gp',lambda L,g:syn(L,g,'h2')),'hinfsyn':('gp',lambda L,g:syn(L,g,'hinf'))}
if __name__=='__main__':
    which=T if sys.argv[1]=='all' else sys.argv[1].split(','); Ns=[int(x) for x in sys.argv[2].split(',')]; bud=float(sys.argv[3])
    for t in which:
        pre,f=T[t]
        for n in Ns:
            try: g=load(f'{pre}{n}')
            except FileNotFoundError: continue
            for k in os.environ.get('LIBS','c'):
                L=Lib(k)
                try: tm,r=timeit(lambda:f(L,g),bud,3)
                except AssertionError as e: print('RES',json.dumps({'key':f'{t}/{n}/{k}','err':f'info={e}'}),flush=True); continue
                np.ascontiguousarray(r,float).tofile(f'{S}out/{t}.{n}.{k}.f64'); print('RES',json.dumps({'key':f'{t}/{n}/{k}',**tm}),flush=True)
