import ctypes as ct,numpy as np,json,os,time
S=os.environ['CMPDIR']+'/'
class Ref:
    def __init__(s,v=0,t=ct.c_int): s.c=t(v)
    @property
    def v(s): return s.c.value
def IR(v=0): return Ref(v)
def DR(v=0.): return Ref(v,ct.c_double)
class Lib:
    def __init__(s,kind,path=None):
        s.kind=kind; s.h=ct.CDLL(path or S+('build/c2/libctrlsys.dylib' if kind=='c' else 'build/f/libslicotf.dylib'))
    def __call__(s,name,*args,ret=None):
        f=getattr(s.h,name if s.kind=='c' else name+'_'); f.restype=ret; a=[];n=0
        for x in args:
            if isinstance(x,str): a.append(ct.c_char_p(x.encode())); n+=1
            elif isinstance(x,Ref): a.append(ct.byref(x.c))
            elif isinstance(x,np.ndarray): a.append(x.ctypes.data_as(ct.c_void_p))
            elif isinstance(x,(int,np.integer)): a.append(ct.c_int(x) if s.kind=='c' else ct.byref(ct.c_int(x)))
            else: a.append(ct.c_double(x) if s.kind=='c' else ct.byref(ct.c_double(x)))
        if s.kind=='f': a+= [ct.c_size_t(1)]*n
        return f(*a)
def load(name):
    m=json.load(open(f'{S}prob/{name}.json'))
    return {k:np.asfortranarray(np.fromfile(f'{S}prob/{name}.{k}.f64').reshape(v)) for k,v in m['mats'].items()}|{'dt':m['dt']}
def F(*s): return np.zeros(s,order='F')
def I(n): return np.zeros(max(1,n),dtype=np.int32)
_lap=ct.CDLL(os.environ.get('LAPACK','/System/Library/Frameworks/Accelerate.framework/Accelerate'))
def timeit(f,budget=1.5,minrep=3,maxrep=200):
    t=[];s=time.perf_counter(); r=f()
    while len(t)<minrep or (time.perf_counter()-s<budget and len(t)<maxrep):
        a=time.perf_counter(); r=f(); t.append(time.perf_counter()-a)
    return dict(min=min(t),med=float(np.median(t)),reps=len(t)),r
