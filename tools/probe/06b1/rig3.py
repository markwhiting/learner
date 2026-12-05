# Rig 3: same data and the same number of transitions trained on as a life; what about HOW the updates are made?
import sys, time, numpy as np, torch
a=sys.argv[1]; sys.argv=[sys.argv[0],"none"]
exec(open(".local/06b3/rig.py").read().split("report(\"oracle shift only\"")[0])
def stream(m,lr=5e-4,rb=1,eps=1e-8,opt="adam",decay=False,online=True,seed=0,replays=250):
    g=torch.Generator().manual_seed(seed); N=len(tr["ev"])
    o=torch.optim.Adam(m.parameters(),lr=lr,eps=eps) if opt=="adam" else torch.optim.SGD(m.parameters(),lr=lr,momentum=0.9)
    def step(j):
        l=((m(tr["sh"][j],tr["act"][j])-tr["y"][j])**2).mean(); o.zero_grad(); l.backward(); o.step()
    for t in range(N):
        if decay:
            for pg in o.param_groups: pg["lr"]=lr*(1-0.9*t/N)
        if online: step(torch.tensor([t]))
        if (t+1)%250==0:
            lo=max(0,t+1-2000); idx=lo+torch.randint(0,t+1-lo,(replays,),generator=g)
            for k in range(0,replays,rb): step(idx[k:k+rb])
    return m
cfg={"base":dict(),"replay b32":dict(rb=32),"replay b32 x2 lr":dict(rb=32,lr=1e-3),"lr1e-4":dict(lr=1e-4),"lr decay to 10%":dict(decay=True),"eps1e-5":dict(eps=1e-5),"eps1e-4":dict(eps=1e-4),"eps1e-3":dict(eps=1e-3),"eps1e-3 lr2e-3":dict(eps=1e-3,lr=2e-3),"sgd0.05":dict(opt="sgd",lr=0.05),"sgd0.2":dict(opt="sgd",lr=0.2),"sgd1":dict(opt="sgd",lr=1.0),
     "replay b32, 1000 replays":dict(rb=32,replays=1000),"replay only b32 x2":dict(rb=32,replays=500,online=False)}
for cn in a.split(","):
    for seed in (0,1,2):
        torch.manual_seed(seed); t=time.time(); m=stream(Local(16,True),seed=seed,**cfg[cn]); report(f"{cn} s{seed}",m,f"[{time.time()-t:.0f}s]")
