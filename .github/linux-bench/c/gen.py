import json,os,numpy as np,scipy.linalg as sl
R=os.environ['CMPDIR']+'/prob/'
def save(name,dt,**m):
    meta={'dt':dt,'mats':{}}
    for k,v in m.items():
        v=np.atleast_2d(np.asarray(v,float)); v=np.ascontiguousarray(v); v.tofile(f'{R}{name}.{k}.f64'); meta['mats'][k]=list(v.shape)
    json.dump(meta,open(f'{R}{name}.json','w'))
def chain(n,feed=True):
    k=n//2; A=np.zeros((n,n))
    for i in range(k):
        A[i,k+i]=1; mass=1+.5*(i%3)
        def add(j,s): A[k+i,j]+=s/mass; A[k+i,k+j]+=.05*s/mass
        add(i,-4)
        if i>0: add(i,-4); add(i-1,4)
        if i<k-1: add(i,-3); add(i+1,3)
    B=np.zeros((n,2)); B[k,0]=1; B[n-1,1]=1
    C=np.zeros((2,n)); C[0,0]=1; C[1,k-1]=1
    return A,B,C,(np.diag([.1,.2]) if feed else np.zeros((2,2)))
if __name__=='__main__':
    for n in (20,50,100,200):
        A,B,C,D=chain(n); save(f'chain{n}',0,A=A,B=B,C=C,D=D)
        save(f'chain0_{n}',0,A=A,B=B,C=C,D=0*D)
        M=sl.expm(np.block([[A,B],[np.zeros((2,n+2))]])*.2)
        save(f'dchain{n}',.2,A=M[:n,:n],B=M[:n,n:],C=C,D=D)
