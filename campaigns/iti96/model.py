"""Portable first-pass diagnostics and frozen LDPC endpoint (not a payload decoder)."""
import numpy as np

N = 36102
SIGMA = 10**(-12.25/20)
MODES = ("MMM","LMM","LLL")
PHYSICAL = ("low","nominal","high","step")
TAU = .2
E = (np.arange(32)[:,None] >> np.arange(4,-1,-1)) & 1
SRC, DST = np.arange(32)//2, np.arange(32)%16
VALID = ~np.all(E[:,:-1]!=E[:,1:],axis=1)
SCALE = np.pi/4/np.arcsin(1-2*.15/1.3)
def step(t):return .5+.5*np.sin(np.pi/2*np.clip(t/SCALE,-1.,1.))
def mean4(bits):
    u,v,w,s=np.moveaxis(2*np.asarray(bits,dtype=float)-1,-1,0)
    return .15*v+w+.15*s+1.3*((w-v)*(step(.5+TAU*(u!=v))-step(.5))+(s-w)*(step(-.5+TAU*(v!=w))-step(-.5)))
MU=mean4(E[:,1:])
def means(grid):
    return mean4(np.lib.stride_tricks.sliding_window_view(np.pad(grid,((0,0),(2,1))),4,axis=1))
def adjacent(v,coef):
    z=np.zeros_like(v);z[1:]+=coef*v[:-1];z[:-1]+=coef*v[1:];return z
def wave(grid,noise,scenario):
    gain={"low":.30,"nominal":.35,"high":.40,"step":np.where(np.arange(grid.shape[1])<grid.shape[1]//2,.30,.40)}[scenario]
    return means(grid)+adjacent(2*grid.astype(float)-1,gain)+SIGMA*noise
def detect(y,guard):
    rows,width=y.shape
    gamma=np.zeros((width+1,rows,32));gamma[1:]=(y.T[:,:,None]-MU)**2/(2*SIGMA**2)
    pin=np.vstack([guard.T,np.ones(rows,bool)])
    gamma[:,:,1::2]=np.where(pin[:,:,None],np.inf,gamma[:,:,1::2]);gamma[:,:,~VALID]=np.inf
    fw=np.full((width+1,rows,16),np.inf);fw[0,:,0]=0
    for j in range(width):
        z=fw[j][:,SRC]+gamma[j];fw[j+1]=np.minimum(z[:,:16],z[:,16:])
    b=np.zeros((rows,16));ll=np.zeros_like(y)
    for j in range(width,-1,-1):
        z=gamma[j]+b[:,DST]
        if j<width:
            costs=fw[j][:,SRC]+z;ll[:,j]=costs[:,::2].min(axis=1)-costs[:,1::2].min(axis=1)
        b=np.minimum(z[:,::2],z[:,1::2])
    return ll
class Decoder:
    def __init__(self,rows,cols):
        self.rows=rows.astype(np.intp);self.cols=cols.astype(np.intp)
        deg=np.bincount(self.rows,minlength=480);assert len(deg)==480 and min(deg)>=2
        self.starts=np.r_[0,deg.cumsum()[:-1]]
    def syndrome(self,w):
        return int((np.add.reduceat(w[self.cols].astype(int),self.starts)%2).sum())
    def run(self,llr,limit):
        prior=np.clip(llr,-60,60);post=prior.copy();msg=np.zeros(len(self.cols))
        for it in range(limit+1):
            w=(post>0).astype(np.uint8);sy=self.syndrome(w)
            if sy==0 or it==limit:return post,w,it,sy
            v=np.clip(post[self.cols]-msg,-60,60);mag=np.abs(v);m=np.minimum.reduceat(mag,self.starts)
            eq=mag==m[self.rows];cnt=np.add.reduceat(eq.astype(int),self.starts)
            m2=np.minimum.reduceat(np.where(eq,np.inf,mag),self.starts)
            cm=np.where(eq&(cnt[self.rows]==1),m2[self.rows],m[self.rows]);sign=np.where(v>0,-1.,1.)
            new=-.75*np.multiply.reduceat(sign,self.starts)[self.rows]*sign*cm
            msg=.5*msg+.5*new;post=prior.copy();post+=np.bincount(self.cols,weights=msg,minlength=N)
def receive(y,ids,f):
    """No transmitter, noise, physical gain, or true labels are arguments."""
    active=ids>=0;guard=~active
    def vec(v):
        out=np.empty(N);out[ids[active]]=v[active];return out
    def soft(v):
        out=np.full(active.shape,-1.);out[active]=np.tanh(.5*v[ids[active]]);return out
    hard=np.where(y>=0,1.,-1.);hard[guard]=-1.
    first={};prev={};out={}
    gain={'M':.35,'L':.30}
    for k in MODES:
        if k[0] not in first:
            res=y-adjacent(hard,gain[k[0]])
            first[k[0]]=(detect(res,guard),res)
        if k[:2] not in prev:
            ll=vec(detect(y-adjacent(soft(vec(first[k[0]][0])),gain[k[1]]),guard))
            prev[k[:2]]=soft(f.run(ll,20)[0])
        ll=vec(detect(y-adjacent(prev[k[:2]],gain[k[2]]),guard))
        _,w,it,sy=f.run(ll,40);out[k]=(ll>0,w,it,sy)
    return first,out
