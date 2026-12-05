# Offline fitting rig (analysis only): which head forms can learn the close-up's in-place change, given the shifted
# close-up and the action directly. Reports loss / copy-last on the fresh set by event (and respond in the crib).
import numpy as np, torch, torch.nn as nn, sys, time
torch.manual_seed(0); torch.set_num_threads(4)
EV=["switch","navigate","reveal","widget","respond","scroll","move","static"]
def load(name):
    X=np.fromfile(f".local/06b3/rig-{name}-x.f32",dtype=np.float32).reshape(-1,3,768); M=np.fromfile(f".local/06b3/rig-{name}-m.f32",dtype=np.float32).reshape(-1,8)
    t=lambda a: torch.tensor(a)
    act=np.zeros((len(M),5),np.float32); act[np.arange(len(M)),M[:,0].astype(int)]=1; act[:,3]=M[:,1]; act[:,4]=1
    img=lambda a: t(a).reshape(-1,16,16,3).permute(0,3,1,2).contiguous()
    return dict(base=img(X[:,0]),sh=img(X[:,1]),y=img(X[:,2]),act=t(act),ev=M[:,3].astype(int),room=M[:,4].astype(int))
tr,te=load("train"),load("test")
class FC(nn.Module):
    def __init__(s,h=64): super().__init__(); s.a=nn.Linear(768+5,h); s.o=nn.Linear(h,768); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,sh,act): return sh+torch.tanh(s.o(nn.functional.leaky_relu(s.a(torch.cat([sh.flatten(1),act],1))))).reshape(-1,3,16,16)
class Local(nn.Module):
    def __init__(s,C=16,centre=False,k2=3,layers=2):
        super().__init__(); s.centre=centre; s.c1=nn.Conv2d(3,C,3,padding=1); s.pos=nn.Parameter(torch.zeros(C,16,16)); s.a1=nn.Linear(5+(3 if centre else 0),C,bias=False)
        s.mid=nn.ModuleList([nn.Conv2d(C,C,k2,padding=k2//2) for _ in range(layers-1)]); s.am=nn.ModuleList([nn.Linear(5,C,bias=False) for _ in range(layers-1)])
        s.o=nn.Conv2d(C,3,1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s,sh,act):
        a=torch.cat([act,sh[:,:,7,7]],1) if s.centre else act
        x=torch.relu(s.c1(sh)+s.pos+s.a1(a)[:,:,None,None])
        for c,l in zip(s.mid,s.am): x=torch.relu(c(x)+l(act)[:,:,None,None])
        return sh+torch.tanh(s.o(x))
class Gated(nn.Module):  # per-cell colour map applied where a mask says so: out = sh + m * (f(colour, action) - sh)
    def __init__(s,C=16):
        super().__init__(); s.net=Local(C,centre=True); s.net.o=nn.Conv2d(C,4,1); nn.init.zeros_(s.net.o.weight); nn.init.zeros_(s.net.o.bias)
    def forward(s,sh,act):
        a=torch.cat([act,sh[:,:,7,7]],1); x=torch.relu(s.net.c1(sh)+s.net.pos+s.net.a1(a)[:,:,None,None])
        for c,l in zip(s.net.mid,s.net.am): x=torch.relu(c(x)+l(act)[:,:,None,None])
        o=s.net.o(x); return sh+torch.tanh(o[:,:3])
def score(m,d,sel):
    with torch.no_grad(): p=m(d["sh"][sel],d["act"][sel]) if m else d["sh"][sel]
    return (((p-d["y"][sel])**2).sum()/((d["base"][sel]-d["y"][sel])**2).sum()).item()
def report(name,m,extra=""):
    g=lambda e,room=None: np.where((te["ev"]==EV.index(e))&((te["room"]==room) if room is not None else True))[0]
    print(f"{name:34} respond {score(m,te,g('respond')):.3f} (crib {score(m,te,g('respond',0)):.3f} toys {score(m,te,g('respond',1)):.3f})  widget {score(m,te,g('widget')):.3f}  move {score(m,te,g('move')):.3f}  reveal {score(m,te,g('reveal')):.3f}  nav {score(m,te,g('navigate')):.3f}  all {score(m,te,np.arange(len(te['ev']))):.3f} {extra}",flush=True)
def fit(m,passes,lr=5e-4,batch=1,n=None):
    opt=torch.optim.Adam(m.parameters(),lr=lr); N=n or len(tr["ev"])
    for p in range(passes):
        perm=torch.randperm(len(tr["ev"]))[:N] if p or n else torch.arange(N)
        for i in range(0,N,batch):
            j=perm[i:i+batch]; loss=((m(tr["sh"][j],tr["act"][j])-tr["y"][j])**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m
report("oracle shift only",None)
print("train events:",{e:int((tr["ev"]==i).sum()) for i,e in enumerate(EV)})
arms={"fc64":lambda:FC(64),"fc256":lambda:FC(256),"local16":lambda:Local(16),"local16+centre":lambda:Local(16,True),"local32+centre x3":lambda:Local(32,True,3,3),"local16+centre 1x1 mid":lambda:Local(16,True,1,2)}
which=sys.argv[1].split(",") if len(sys.argv)>1 else list(arms)
for name in which:
    for passes,batch,lr in [(2,1,5e-4),(40,32,1e-3)]:
        t=time.time(); m=fit(arms[name](),passes,lr,batch); report(f"{name} {passes}p b{batch}",m,f"[{time.time()-t:.0f}s]")
