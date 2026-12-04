# Summarise probe outputs: python3 summ.py PREFIX [PREFIX...]  (files .local/06b/PREFIX-s*.json or .local/06a/…)
import json,glob,sys
def last_fresh(ws):
    for w in reversed(ws):
        if "fresh" in w: return w
    return None
for pre in sys.argv[1:]:
    files=sorted(glob.glob(f".local/06b2/{pre}-s*.log")+glob.glob(f".local/06a/{pre}-s*.log"))
    print(f"== {pre}")
    for f in files:
        ws=[json.loads(l) for l in open(f) if l.startswith('{"step"')]; d={"seed":f.split("-s")[-1].split(".")[0]}; w=last_fresh(ws)
        if not w: print("  ",f.split("-s")[-1][:1],"no fresh yet, step",ws[-1]["step"] if ws else 0); continue
        fr=w["fresh"]; ev=fr["events"]
        g=lambda k:"/".join(f"{x:.2f}" if x is not None else "-" for x in (fr[k] if k in fr else ev[k]))
        print(f"  s{d['seed']} step {w['step']:>5} cu {w['cu']:>6}  random {g('random')}  probe {g('probe')}  move {g('move')}  scroll {g('scroll')}  respond {g('respond')}  reveal {g('reveal')}  switch {g('switch')}  widget {g('widget')}  nav {g('navigate')}")
