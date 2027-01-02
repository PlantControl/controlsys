from gen import *; rng=np.random.default_rng(1)
for n in (20,50,100,200):
    k=n//2; q=n//4; r=n-k-q; A,B,C,D=chain(k)if k%2==0 else chain(k-1)
    k=len(A); r=n-k-q
    def stab(s):
        X=rng.standard_normal((s,s)); return X/np.linalg.norm(X,2)*.5-np.eye(s)
    Z=np.zeros; A3=np.block([[A,Z((k,q)),Z((k,r))],[Z((q,k)),stab(q),Z((q,r))],[Z((r,k)),Z((r,q)),stab(r)]])
    A3[k+q:,:k]=rng.standard_normal((r,k))*.1
    B3=np.vstack([B,Z((q,2)),rng.standard_normal((r,2))]); C3=np.hstack([C,rng.standard_normal((2,q)),Z((2,r))])
    T,_=np.linalg.qr(rng.standard_normal((n,n))); save(f'minr{n}',0,A=T@A3@T.T,B=T@B3,C=C3@T.T,D=D); print(n,'minimal order',k)
for n in (10,20,50,100):
    A,B,C,_=chain(n); Bd=np.zeros((n,2)); Bd[n//2+n//4,0]=1; Bd[n//2+1,1]=1
    Bp=np.hstack([Bd,np.zeros((n,2)),B]); Cp=np.vstack([C,np.zeros((2,n)),C]); Dp=np.zeros((6,6)); Dp[2:4,4:6]=.5*np.eye(2); Dp[4:6,2:4]=.1*np.eye(2)
    save(f'gp{n}',0,A=A,B=Bp,C=Cp,D=Dp)
u=rng.standard_normal((2,2000)); save('u',0,U=u)
