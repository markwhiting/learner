# Rig 4: how much replay, and of what, does a click's effect need? Total transitions trained on = 1 + replays/250 lives' worth.
import sys, time, numpy as np, torch
a=sys.argv[1]; sys.argv=[sys.argv[0],"none"]
exec(open(".local/06b3/rig.py").read().split("report(\"oracle shift only\"")[0])
def stream(m,mode,replays,lr=5e-4,decay=False,seed=0):
    g=torch.Generator().manual_seed(seed); opt=torch.optim.Adam(m.parameters(),lr=lr); N=len(tr["ev"]); last=torch.zeros(N)
    def step(j):
        l=((m(tr["sh"][j],tr["act"][j])-tr["y"][j])**2).mean(); opt.zero_grad(); l.backward(); opt.step(); last[j]=l.item()
    for t in range(N):
        if decay:
            for pg in opt.param_groups: pg["lr"]=lr*(1-0.9*t/N)
        step(torch.tensor([t]))
        if (t+1)%250==0:
            idx=torch.randint(0,t+1,(replays,),generator=g) if mode=="uniform" else torch.multinomial(last[:t+1]+1e-8,replays,replacement=True,generator=g)
            for j in idx: step(j.reshape(1))
    return m
mode,dec=a.split(":")
for replays in (250,750,1750):
    for seed in (0,1):
        torch.manual_seed(seed); t=time.time(); m=stream(Local(16,True),mode,replays,decay=dec=="decay",seed=seed); report(f"{mode} {dec} x{1+replays//250} s{seed}",m,f"[{time.time()-t:.0f}s]")
