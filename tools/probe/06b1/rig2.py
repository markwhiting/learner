# Rig 2: with the learner's budget (each transition once, then 250 replays per 250 steps), does it matter WHICH
# transitions are replayed? Uniform over the last 2,000 (the learner today), or in proportion to their last loss.
import sys, time, numpy as np, torch
sys.argv=[sys.argv[0],"none"]+sys.argv[1:]
exec(open(".local/06b3/rig.py").read().split("report(\"oracle shift only\"")[0])
def stream(m,mode,lr=5e-4,window=2000,power=1.0,replays=250,seed=0):
    g=torch.Generator().manual_seed(seed); opt=torch.optim.Adam(m.parameters(),lr=lr); N=len(tr["ev"]); last=torch.zeros(N)
    def step(j):
        l=((m(tr["sh"][j],tr["act"][j])-tr["y"][j])**2).mean(); opt.zero_grad(); l.backward(); opt.step(); last[j]=l.item()
    for t in range(N):
        step(torch.tensor([t]))
        if (t+1)%250==0:
            lo=max(0,t+1-window) if window else 0
            if mode=="uniform": idx=lo+torch.randint(0,t+1-lo,(replays,),generator=g)
            else: idx=lo+torch.multinomial((last[lo:t+1]+1e-8)**power,replays,replacement=True,generator=g)
            for j in idx: step(j.reshape(1))
    return m
arms={"local16":lambda:Local(16),"local16+centre":lambda:Local(16,True),"fc64":lambda:FC(64)}
cfg=[("uniform last2000",dict(mode="uniform")),("by-loss last2000",dict(mode="loss")),("by-loss whole life",dict(mode="loss",window=0)),("by-sqrt-loss whole life",dict(mode="loss",window=0,power=0.5)),("uniform whole life",dict(mode="uniform",window=0)),("by-loss whole life lr2e-3",dict(mode="loss",window=0,lr=2e-3)),("by-loss whole, 500 replays",dict(mode="loss",window=0,replays=500))]
for name in sys.argv[2].split(","):
    for cn,kw in cfg:
        for seed in (0,1):
            torch.manual_seed(seed); t=time.time(); m=stream(arms[name](),seed=seed,**kw); report(f"{name} | {cn} s{seed}",m,f"[{time.time()-t:.0f}s]")
