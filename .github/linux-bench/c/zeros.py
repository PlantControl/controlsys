"""Times SLICOT transmission zeros: AB08ND, then DGGEV on the reduced pencil.

Put this beside slib.py in the harness's c/ folder. CMPDIR, LAPACK and LIBS work as in work.py
(LIBS=f for Fortran, c for C11, cf for both). Create CMPDIR/out first.
Usage: python ctrlsys-comparison-zeros.py chain50,chain0_50,chain200,chain0_200
chain has an invertible D; chain0_ has D = 0 and is built by gen.py.
The matching Go test is TestCmpZeros, with the same names in the CMP variable.
"""
import os
from slib import _lap
import sys; from slib import *
def dggev(n,a,lda,b,ldb):
    ar,ai,be=F(n),F(n),F(n); d=F(1); q=ct.c_int; info=q(0)
    def go(w,l): _lap.dggev_(b'N',b'N',ct.byref(q(n)),a.ctypes.data_as(ct.c_void_p),ct.byref(q(lda)),b.ctypes.data_as(ct.c_void_p),ct.byref(q(ldb)),*(x.ctypes.data_as(ct.c_void_p) for x in(ar,ai,be)),d.ctypes.data_as(ct.c_void_p),ct.byref(q(1)),d.ctypes.data_as(ct.c_void_p),ct.byref(q(1)),w.ctypes.data_as(ct.c_void_p),ct.byref(q(l)),ct.byref(info))
    w=F(1); go(w,-1); l=int(w[0]); go(F(l),l); assert info.value==0
    return (ar+1j*ai)/be
def zeros(L,g,equil='S',tol=0.):
    A,B,C,D=(g[x].copy(order='F') for x in 'ABCD'); n,m=B.shape;p=C.shape[0]
    af=F(n+m,n+min(m,p)); bf=F(n+p,n+m); iz,kr,kl=I(n),I(max(n,m)+1),I(max(n,p)+1); r=[IR() for _ in range(5)]; info=IR(); iw=I(max(m,p))
    def go(w,l): L('ab08nd',equil,n,m,p,A,n,B,n,C,p,D,p,*r,iz,kr,kl,af,n+m,bf,n+p,tol,iw,w,l,info)
    w=F(1); go(w,-1); l=int(w[0]); go(F(l),l); assert info.v==0,info.v
    nu,rank=r[0].v,r[1].v
    t=time.perf_counter(); z=dggev(nu,af,n+m,bf,n+p) if nu else np.zeros(0,complex)
    return z,rank
for name in sys.argv[1].split(','):
    g=load(name); big=name.startswith('ssm')
    for k in os.environ.get('LIBS','c'):
        L=Lib(k); tm,(z,r)=timeit(lambda:zeros(L,g),0 if big else 1.,2 if big else 5)
        print('RES',json.dumps({'key':f'zeros/{name}/{k}',**tm})); print('N',name,k,len(z),'rank',r)
        np.stack([z.real,z.imag],1).tofile(f'{S}out/zeros.{name}.{k}.f64')
