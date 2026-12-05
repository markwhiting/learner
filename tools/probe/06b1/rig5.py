# Rig 5: a head with more structure: "what is under the cursor changes colour as a whole". Cells whose colour matches
# the cell under the cursor (a soft match with a learned width) all move by one colour change computed from that
# colour and the action. Alone, and added to the local head. Life budget: each transition once + 250 uniform replays.
import sys, time, numpy as np, torch, torch.nn as nn
a=sys.argv[1]; sys.argv=[sys.argv[0],"none"]
exec(open(".local/06b3/rig.py").read().split("report(\"oracle shift only\"")[0])
class Obj(nn.Module):
    def __init__(s,h=16,local=0):
        super().__init__(); s.f=nn.Linear(8,h); s.o=nn.Linear(h,3); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias); s.logw=nn.Parameter(torch.tensor(-4.0)); s.local=Local(local,True) if local else None
    def forward(s,sh,act):
        c=sh[:,:,7,7]; d=torch.tanh(s.o(torch.relu(s.f(torch.cat([act,c],1)))))*2
        mask=torch.exp(-((sh-c[:,:,None,None])**2).sum(1,keepdim=True)/torch.exp(s.logw))
        base=s.local(sh,act) if s.local else sh
        return base+mask*d[:,:,None,None]
def stream(m,lr=5e-4,seed=0,replays=250,decay=False):
    g=torch.Generator().manual_seed(seed); N=len(tr["ev"]); o=torch.optim.Adam(m.parameters(),lr=lr)
    def step(j):
        l=((m(tr["sh"][j],tr["act"][j])-tr["y"][j])**2).mean(); o.zero_grad(); l.backward(); o.step()
    for t in range(N):
        if decay:
            for pg in o.param_groups: pg["lr"]=lr*(1-0.9*t/N)
        step(torch.tensor([t]))
        if (t+1)%250==0:
            for j in torch.randint(0,t+1,(replays,),generator=g): step(j.reshape(1))
        if t+1 in (2500,6400,12800): report(f"   {a} at {t+1}",m)
    return m
arms={"obj":lambda:Obj(),"obj+local16":lambda:Obj(local=16),"obj+local8":lambda:Obj(local=8),"obj lr2e-3":lambda:Obj()}
for seed in (0,1,2):
    torch.manual_seed(seed); t=time.time(); m=stream(arms[a](),seed=seed,lr=2e-3 if "lr2e-3" in a else 5e-4); report(f"{a} s{seed}",m,f"width {torch.exp(m.logw).item():.4f} [{time.time()-t:.0f}s]")
