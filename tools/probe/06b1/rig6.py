# Rig 6: does a longer life get there by itself? Four times the scripted experience, each transition once + 250 uniform replays per 250.
import sys, time, numpy as np, torch
a=sys.argv[1]; seed=int(sys.argv[2]); sys.argv=[sys.argv[0],"none"]
exec(open(".local/06b3/rig.py").read().split("report(\"oracle shift only\"")[0])
tr=load("train4")
torch.manual_seed(seed); g=torch.Generator().manual_seed(seed); m=Local(16,a=="centre") if a!="fc" else FC(64); o=torch.optim.Adam(m.parameters(),lr=5e-4); N=len(tr["ev"])
def step(j):
    l=((m(tr["sh"][j],tr["act"][j])-tr["y"][j])**2).mean(); o.zero_grad(); l.backward(); o.step()
for t in range(N):
    step(torch.tensor([t]))
    if (t+1)%250==0:
        for j in torch.randint(max(0,t+1-2000),t+1,(250,),generator=g): step(j.reshape(1))
    if (t+1)%12800==0: report(f"{a} s{seed} after {t+1}",m)
