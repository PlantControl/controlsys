"""Alternating rounds of Go and Fortran SLICOT; prints environment, medians, answer differences."""
import ctypes, json, os, platform, statistics as st, subprocess, sys
import numpy as np
S=os.environ['CMPDIR']; HERE=os.path.dirname(os.path.abspath(__file__)); BUD=os.environ.get('BUD','0.3'); ROUNDS=int(os.environ.get('ROUNDS','5'))
NP=os.cpu_count(); OB=f'{S}/build/f/libopenblas.so.0'
ONLY=os.environ.get('ONLY'); R='poles care dare lyap dlyap gramf h2 hinf hsv balred minreal freq c2d tustin sim place h2syn hinfsyn'.split()
if ONLY: R=ONLY.split(',')
Z='chain50,chain0_50,chain100,chain0_100,chain200,chain0_200'
# name: (kind, threads)
V={'f1':('f',1),f'f{NP}':('f',NP),'go1':('go',1),f'go{NP}':('go',NP)}
PROBE='import ctypes,sys;l=ctypes.CDLL(sys.argv[1]);l.openblas_get_config.restype=l.openblas_get_corename.restype=ctypes.c_char_p;print(l.openblas_get_num_threads(),l.openblas_get_config().decode(),"core",l.openblas_get_corename().decode())'
def env(t): return dict(os.environ,OPENBLAS_NUM_THREADS=str(t),OMP_NUM_THREADS=str(t),CMP=Z,GOMAXPROCS=str(t),LAPACK=OB,LIBS='f',BUD=BUD,WORK=','.join(R),NS='50,100,200')
lscpu=subprocess.run('lscpu',capture_output=True,text=True).stdout
info={'machine':platform.machine(),'cpus':NP,'lscpu':[' '.join(l.split()) for l in lscpu.splitlines() if l.startswith(('Model name','Vendor','Thread(s)','L1d','L2','L3'))],
 'simd':sorted({f for l in lscpu.splitlines() if l.startswith('Flags') for f in l.split() if f.startswith(('avx','fma','sve','asimddp'))})}
for v,(k,t) in V.items():
    if k=='f':
        info[v]=subprocess.run([sys.executable,'-c',PROBE,OB],env=env(t),capture_output=True,text=True,check=True).stdout.strip()
        assert int(info[v].split()[0])==t,info[v]
info['go']=subprocess.run(['go','version',f'{S}/go.test'],capture_output=True,text=True).stdout.strip()
print('ENV',json.dumps(info),flush=True)
T={}; err={}; outs={}
names=list(V)
for r in range(ROUNDS):
    for v in names[r%len(names):]+names[:r%len(names)]:
        k,t=V[v]
        cmds=[[f'{S}/go.test','-test.run','^TestCmp(Work|Zeros)$','-test.timeout','60m']] if k=='go' else [[sys.executable,'work.py',','.join(R),'50,100,200',BUD],[sys.executable,'zeros.py',Z]]
        for cmd in cmds:
          p=subprocess.run(cmd,env=env(t),cwd=os.environ['GITHUB_WORKSPACE'] if k=='go' else HERE+'/c',capture_output=True,text=True)
          if p.returncode: print(v,'exit',p.returncode,p.stdout[-800:],p.stderr[-1500:],flush=True); sys.exit(1)
          for l in p.stdout.splitlines():
            if not l.startswith('RES '): continue
            d=json.loads(l[4:]); key,lib=d['key'].rsplit('/',1)
            if key.startswith('zeros/'):
                m=key[6:]; key=('zerosD0/'+m[7:] if m.startswith('chain0_') else 'zeros/'+m[5:])
                if lib=='go-nocheck': key=key.replace('/','_nocheck/')
            if d.get('err'): err[key,v]=d['err']
            if 'med' in d: T.setdefault((key,v),[]).append(d['med']*1e3)
        print('round',r,v,'load',os.getloadavg()[0],flush=True)
json.dump({'env':info,'t':{f'{k}|{v}':x for (k,v),x in T.items()},'err':{f'{k}|{v}':e for (k,v),e in err.items()}},open(f'{S}/result.json','w'))
def diff(key):
    n,s=key.split('/')
    if n.startswith('zeros'):
        m=('chain0_' if 'D0' in n else 'chain')+s; a,b=[np.fromfile(f'{S}/out/zeros.{m}.{x}.f64').reshape(-1,2)@[1,1j] for x in('go','f')]
        if len(a)!=len(b): return f'count {len(a)} {len(b)}'
        if not len(a): return 'none'
        return f'{max(np.abs(a-x).min() for x in b)/np.abs(b).max():.1e}'
    if n=='place': return 'not unique'
    a=np.fromfile(f'{S}/out/{n}.{s}.go.f64'); b=np.fromfile(f'{S}/out/{n}.{s}.f.f64')
    if n=='gramf':
        k=int(s); a=a.reshape(k,k); b=b.reshape(k,k); a=min((a.T@a,a@a.T),key=lambda x:abs(x-b@b.T).max() if 0 else min(abs(x-b@b.T).max(),abs(x-b.T@b).max())); b=min((b@b.T,b.T@b),key=lambda x:abs(x-a).max())
    if n=='poles': a=np.sort_complex(a.reshape(-1,2)@[1,1j]); b=np.sort_complex(b.reshape(2,-1).T@[1,1j])
    if n in('h2syn','hinfsyn'):
        def resp(x):
            k=round((-4+(16+4*(len(x)-5))**.5)/2); A,B,C,D=x[1:1+k*k].reshape(k,k),x[1+k*k:][:2*k].reshape(k,2),x[1+k*k+2*k:][:2*k].reshape(2,k),x[-4:].reshape(2,2)
            return np.array([C@np.linalg.solve(1j*w*np.eye(k)-A,B)+D for w in np.logspace(-2,1,30)])
        ga,gb=a[0],b[0]; a,b=resp(a),resp(b); return f'K(jw) {np.abs(a-b).max()/np.abs(b).max():.1e} gamma {ga:.6g} {gb:.6g}'
    if n in('balred','hinf'): a,b=a[:1],b[:1]
    if a.shape!=b.shape: return f'shape {a.shape} {b.shape}'
    return f'{np.abs(a-b).max()/max(np.abs(b).max(),1e-300):.1e}'
print('\n| routine/n |',' | '.join(names),'| go/f best | diff |'); print('|---'*(len(names)+3)+'|')
for key in sorted({k for k,_ in T},key=lambda k:(int(k.split('/')[1]),k)):
    m={v:st.median(T[key,v]) for v in names if (key,v) in T}
    c=[f'{m[v]:.3g} ({min(T[key,v]):.3g}-{max(T[key,v]):.3g})'+('!' if (key,v) in err else '') if v in m else 'ERR' for v in names]
    f=[m[v] for v in m if V[v][0]=='f']; g=[m[v] for v in m if V[v][0]=='go']
    try: d=diff(key)
    except Exception as e: d=repr(e)[:60]
    print('|',key,'|',' | '.join(c),'|',f'{min(g)/min(f):.2f}' if f and g else '-','|',d,'|')
for k,e in err.items(): print('ERR',k,e[:200])
