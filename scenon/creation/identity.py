"""One source identity, its independent sightings, and a reversible design choice."""
from collections import defaultdict
import numpy as np


def partition(poses):
    """Preserve an entire temporal block plus a disjoint spread of look directions."""
    p=np.asarray(poses,float)
    n=len(p)
    if n<10 or p.shape!=(n,4,4) or not np.isfinite(p).all():
        raise ValueError("need ten calibrated poses")
    start=int(n*.55)
    block=list(range(start,start+int(np.ceil(n*.1))))
    centers=p[:,:3,3]
    scale=max(.001,np.linalg.norm(np.ptp(centers,axis=0)))
    x=np.column_stack([centers/scale,.6*p[:,:3,2]])
    dist=np.linalg.norm(x[:,None]-x[None,:],axis=-1)
    pool=[i for i in range(n) if i not in block]
    def take(indices,k):
        picked=[]
        for _ in range(k):
            i=max(pool,key=lambda j:dist[j,indices+picked].min())
            picked.append(i)
            pool.remove(i)
        return picked
    spread=take(block,max(2,round(.13*n)))
    guard=take(block+spread,max(2,round(.21*n)))
    return dict(fit=pool,guard=sorted(guard),block=block,spread=sorted(spread),
                test=block+sorted(spread))


def plan(seeds,tracks):
    """Design cues come from observation. No vocabulary or per-scene score weights."""
    seeds=list(seeds)
    ids={s["uid"] for s in seeds}
    if len(ids)!=len(seeds) or ids!=set(tracks):
        raise ValueError("seed/track mismatch")
    owners=defaultdict(list)
    for s in seeds:
        if not s["label"].strip() or not s["target"].strip():
            raise ValueError("missing source or destination")
        owners[s["target"]].append(s)
    result=[]
    for s in seeds:
        uid=s["uid"]
        t=tracks[uid]
        mode=s.get("role","detail")
        group=s["target"]
        if mode not in {"editable","detail","repeat","motif"}:
            raise ValueError(mode)
        if len(owners[group])>1 and any(z.get("role")!="repeat" for z in owners[group]):
            raise ValueError("cannot absorb independent instance")
        if not t["confirmed"]:
            action,why="defer","insufficient independent sightings"
        elif mode=="editable":
            action,why="keep","preserve independent edit"
        elif mode=="motif" and s.get("substitute") and s.get("allow_replace") is True:
            action,why="replace","permitted motif change with location retained"
        elif mode=="repeat" and sum(bool(tracks[z["uid"]]["confirmed"]) for z in owners[group])>1:
            action,why="merge","repeat set with individual evidence"
        else:
            action,why="simplify","preserve silhouette and position"
        result.append(dict(**s,action=action,reason=why,groups=[] if action=="defer" else [group],
                           point=t["point"],best=t["best"]))
    return result


def summarize(audit):
    """Give each source instance the same weight. Publish missing denominators."""
    observed=[r for r in audit.values() if r["visible"]]
    scores=[r["matched"]/r["visible"] for r in observed]
    return dict(total=len(audit),visible=len(observed),matched=sum(r["matched"]>0 for r in observed),
                repeated=sum(r["matched"]>=2 for r in observed),
                mean=float(np.mean(scores)) if scores else None,
                deferred=sum(r["action"]=="defer" for r in audit.values()))


def decide(history, candidate):
    """Keep the existing global vetoes. Compare object support separately from lighting."""
    from .critique import advance
    row=advance(history,candidate)
    accepted=[v for v in history if v["accepted"]]
    row["guard_delta"]=None
    if accepted:
        prev=accepted[-1]["report"]
        for key in ("views","size","player","routes","palette","essential","lighting"):
            if prev["brief"][key]!=candidate["brief"][key]:
                raise ValueError("brief changed")
        def change(key):
            a,b=[r["semantic"][key]["mean"] for r in (prev,candidate)]
            if (a is None)!=(b is None):
                raise ValueError("denominator changed")
            return 0. if a is None else b-a
        delta=change("guard")
        row["guard_delta"]=delta
        if delta<-.005:
            row["reasons"].append("guard identity regressed")
        if row["reasons"]==["below minimum gain"] and delta>=.01 and change("fit")>=-.01:
            row["reasons"]=[]
        row["accepted"]=not row["reasons"]
        row["active"]=row["id"] if row["accepted"] else prev["id"]
    row["stall"]=0 if row["accepted"] else (history[-1]["stall"] if history else 0)+1
    row["stop"]="budget" if len(history)>=3 else ("two unsuccessful revisions" if row["stall"]>=2 else None)
    return row
