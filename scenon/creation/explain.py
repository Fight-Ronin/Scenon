"""Explain signed multi-view evidence by testing edits to an editable scene.

Missing evidence can indicate an unmodelled object, a displaced existing one,
or a damaged surface. Labels here describe hypotheses, not semantic truth.
"""
import numpy as np

from scenon.core.scene import load_geometry
from .verify import render as _render  # Also imported by the 7.3 visibility report.


def _extent(bounds):
    a, b = np.asarray(bounds)
    return (a+b)/2, b-a


def _valid(view):
    valid = np.isfinite(view.depth) & (view.depth > 0)
    if view.mask is not None:
        valid &= view.mask
    return valid


def _credit(z, target, tolerance):
    return np.where(np.isfinite(z) & (z > 0),
                    np.maximum(0, 1-abs(z-target)/(3*tolerance)), 0.)


def _inside(view, z, bounds, margin):
    """Points inside the *original* world-space issue. Independent of new visibility."""
    h,w = z.shape
    y,x = np.mgrid[:h,:w]
    k=view.K
    p=view.cam_to_world
    test=np.isfinite(z) & (z>0)
    safe=np.where(test,z,0)
    rays=np.stack([(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones_like(x)],axis=-1)
    xyz=(rays*safe[...,None])@p[:3,:3].T+p[:3,3]
    return test & np.all((xyz>=np.asarray(bounds[0])-margin) &
                         (xyz<=np.asarray(bounds[1])+margin),axis=-1)


def compare(before, after, views, issues, *, tolerance=.09, margin=.04):
    """Paired observations in fixed volumes. Include damage left at the old site."""
    if not 0 < tolerance < np.inf or not 0 <= margin < np.inf:
        raise ValueError("invalid spatial thresholds")
    models=[load_geometry(file)[0] for file in (before,after)]
    issues=list(issues)
    stats={i["id"]:{} for i in issues}
    if len(stats)!=len(issues):
        raise ValueError("duplicate issue id")
    for v in views:
        z0,z1=[_render(v,m.vertices,m.faces)[0] for m in models]
        quality=[_credit(z,v.depth,tolerance) for z in (z0,z1)]
        valid=_valid(v)
        for issue in issues:
            source=v.depth if issue["kind"]=="missing" else z0
            mask=valid & _inside(v,source,issue["bounds"],margin)
            n=int(mask.sum())
            if n>=4:
                a,b=[float(q[mask].mean()) for q in quality]
                stats[issue["id"]][v.name]=dict(pixels=n,before=a,after=b,gain=b-a)
    out={}
    for key,rows in stats.items():
        gains=[r["gain"] for r in rows.values()]
        out[key]=dict(views=rows,count=len(rows),support=sum(g>.01 for g in gains),
                      harm=sum(g<-.01 for g in gains),
                      gain=float(np.mean(gains)) if gains else None)
    return out


def _paired(issue, excess, groups, voxel):
    center, span = _extent(issue["bounds"])
    matches={}
    for old in excess:
        shared=set(issue["views"]) & set(old["views"])
        if len(shared)<2:
            continue
        for uid, count in old["owners"].items():
            if uid not in groups or count<.25*old["pixels"]:
                continue
            group=groups[uid]
            pos, size=_extent(group["bounds"])
            radius=max(voxel,np.linalg.norm(size))
            dist=np.linalg.norm(pos-center)
            if dist>max(1.2,2.5*radius) or dist<voxel*.6:
                continue
            size_ratio=(np.linalg.norm(span)+voxel)/(radius+voxel)
            if not .26<size_ratio<2.3:
                continue
            fraction=group["excess"]/max(1,group["pixels"])
            if fraction<.09:
                continue
            a,_=_extent(old["bounds"])
            score=count/max(1,old["pixels"])*fraction*min(size_ratio,1/size_ratio)
            delta=center-a
            if uid not in matches or score>matches[uid][0]:
                matches[uid]=(score,old,delta)
    return sorted(matches.items(),key=lambda x:-x[1][0])


def _test_shift(mesh, selected, views, delta, tolerance, focus, cached):
    """Compare keep/copy/move by rasterizing the same instance at both sites."""
    ids=np.unique(mesh.faces[selected])
    verts=mesh.vertices[ids]
    faces=np.searchsorted(ids,mesh.faces[selected])
    measurements={}
    for v in views:
        key=v.name
        if key not in cached:
            full=_render(v,mesh.vertices,mesh.faces)[0]
            rest=(_render(v,mesh.vertices,mesh.faces[~selected])[0] if (~selected).any()
                  else np.full(v.depth.shape,np.inf))
            old=_render(v,verts,faces)[0]
            cached[key]=[np.where(z>0,z,np.inf) for z in (full,rest,old)]
        full,rest,old=cached[key]
        new=_render(v,verts+delta,faces)[0]
        new=np.where(new>0,new,np.inf)
        base=_credit(full,v.depth,tolerance)
        copy=_credit(np.minimum(full,new),v.depth,tolerance)
        move=_credit(np.minimum(rest,new),v.depth,tolerance)
        visible=_valid(v)
        src=visible & np.isfinite(old) & (old<=full+.002)
        dst=visible & _inside(v,v.depth,focus,.035)
        changed=visible & (src | (new<full) | dst)
        if src.sum()<3 or dst.sum()<3:
            continue
        measurements[key]=dict(
            source_gain=float((move-copy)[src].mean()),
            target_gain=float((move-base)[dst].mean()),
            move_gain=float((move-base)[changed].mean()),
            copy_gain=float((copy-base)[changed].mean()))
    return measurements


def diagnose(path, views, detections, *, tolerance=.09, voxel=.06, budget=16):
    """Allocate expensive tests by support. No object names, classes or RGB priors.

    A successful move must predict improvements at *both* sites in multiple
    cameras. A failure to pair is only a search cue for the authoring agent.
    """
    if tolerance<=0 or voxel<=0 or budget<0:
        raise ValueError("invalid diagnostic parameters")
    lookup={v.name:v for v in views}
    mesh,owners,_,ids=load_geometry(path)
    items=detections["clusters"]
    extra=[c for c in items if c["kind"]=="excess"]
    missing=[c for c in items if c["kind"]=="missing"]
    def priority(c):
        return np.sqrt(c["pixels"]*len(c["views"]))/(3 if c["scale"]=="large" else 1)
    answers=[]
    used=0
    for issue in sorted(missing,key=priority,reverse=True):
        center,span=_extent(issue["bounds"])
        pairs=_paired(issue,extra,detections["groups"],voxel)
        answer=dict(id=issue["id"],priority=float(priority(issue)),bounds=issue["bounds"],
                    cameras=list(issue["views"]),tests=[],uid=None,paired=None,
                    kind="missing" if issue["scale"]=="local" else "surface")
        if pairs:
            answer["kind"]="unresolved"
        for uid,(_,old,delta) in pairs[:2]:
            if used>=budget:
                break
            used+=1
            common=set(old["views"]) & set(issue["views"])
            order=sorted(common,key=lambda n:(-min(old["views"][n]["pixels"],
                         issue["views"][n]["pixels"]),n))
            seq=[lookup[key] for key in order[:6]]
            selected=owners==ids.index(uid)
            pos,size=_extent(detections["groups"][uid]["bounds"])
            cached={}
            for shift in (delta,center-pos):
                rows=_test_shift(mesh,selected,seq,shift,tolerance,issue["bounds"],cached)
                if not rows:
                    continue
                metrics={k:float(np.mean([r[k] for r in rows.values()]))
                         for k in next(iter(rows.values()))}
                votes=sum(r["target_gain"]>.04 and r["source_gain"]>.015
                          and r["move_gain"]>r["copy_gain"]+.005 for r in rows.values())
                ok=(votes>=max(2,len(rows)*.6) and metrics["move_gain"]>.045
                    and metrics["move_gain"]>metrics["copy_gain"]+.01)
                answer["tests"].append(dict(uid=uid,paired=old["id"],delta=shift.tolist(),
                    cameras=rows,votes=votes,supported=bool(ok),**metrics))
        winners=[r for r in answer["tests"] if r["supported"]]
        if winners:
            best=max(winners,key=lambda r:r["move_gain"])
            answer.update(kind="misplaced",uid=best["uid"],paired=best["paired"],
                          translation=best["delta"])
        answers.append(answer)
    return dict(hypotheses=answers,attempted_pairs=used,excess=[c["id"] for c in extra])


def local_support(fit, guard):
    """Evidence for a small repair, subject to the global safety vetoes."""
    if not fit or fit.keys()!=guard.keys():
        return False
    for report,threshold in ((fit,.10),(guard,.06)):
        for row in report.values():
            deltas=[v["gain"] for v in row["views"].values()]
            if (sum(x>.01 for x in deltas)<2 or min(deltas)<-.12
                    or np.mean(deltas)<threshold):
                return False
    return True


def advance_local(history, candidate, evidence):
    """Apply the existing policy, with a narrow exception for local gains."""
    from .critique import advance
    row=advance(history,candidate)
    row["local"]=evidence
    row["local_exception"]=False
    if row["reasons"]!=["below minimum gain"] or row["gain"]<-.001 or not evidence:
        return row
    previous=next(s for s in reversed(history) if s["accepted"])
    spent={k for r in history if r.get("local_exception") for k in r["local"]["fit"]}
    if (not set(evidence["ids"]).issubset(candidate["fit"]["groups"]) or not evidence["ids"]
            or candidate["guard"]["score"]-previous["report"]["guard"]["score"]<-.002
            or spent.intersection(evidence["fit"])
            or not local_support(evidence["fit"],evidence["guard"])):
        return row
    stop=None
    if len(history)+1>=7:
        stop="budget"
    elif (history[-1]["accepted"] and history[-1]["gain"] is not None
          and history[-1]["gain"]<.006):
        stop="two marginal gains"
    row.update(local_exception=True,accepted=True,active=candidate["id"],
               reasons=[],stall=0,stop=stop)
    return row
