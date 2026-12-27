"""Small, explicit constraints for repair of static editable scenes in metres."""
from copy import deepcopy

import numpy as np

from scenon.core.layout import _links, check


def repair(scene,edges,shifts,*,neighbors=False,reference=None):
    """Apply editable translations. Propagate rigid links, back off, or roll back.

    Explicit incompatible child translations are not silently overridden.
    Returns an independent scene and the full sequence of measured attempts.
    """
    edges=list(edges)
    shifts={k:np.array(v,dtype=float) for k,v in shifts.items()}
    if not shifts.keys()<=scene.instances.keys() or any(
            v.shape!=(3,) or not np.isfinite(v).all() for v in shifts.values()):
        raise ValueError("invalid translation")
    raw=dict(shifts)
    links=[(a,b) for k,a,b in _links(scene,edges) if k=="attach"]
    for _ in range(len(links)):
        for a,b in links:
            if a in shifts and b not in shifts:
                shifts[b]=shifts[a]
    attempts=[]
    for ratio in (1.,.5,.25,.125,.0625,0.):
        trial=deepcopy(scene)
        for key,v in shifts.items():
            trial.instances[key].transform[:3,3]+=ratio*v
        verdict=check(trial,edges,scene)
        if neighbors and ratio and verdict["passed"]:
            from .neighbors import inspect
            # Check newly acquired contacts and cumulative drift from the draft.
            for key, prior in (("neighbors", scene), ("baseline", reference)):
                if prior is None or (key == "baseline" and prior is scene):
                    continue
                verdict[key] = inspect(prior, trial)
                if not verdict[key]["passed"]:
                    verdict["passed"] = False
                    break
        attempts.append(dict(fraction=ratio,**verdict))
        if verdict["passed"] or not ratio:
            return trial,dict(fraction=ratio,carried=sorted(shifts.keys()-raw.keys()),
                              passed=verdict["passed"],attempts=attempts)
