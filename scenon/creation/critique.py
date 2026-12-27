"""Compare playable worlds under a fixed brief. No subject vocabulary.

The caller owns candidate directories and should keep geometry, renders, input
settings and code next to the report. Never ask this policy to select on test.
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .verify import inspect


def partition(poses):
    """Contiguous test, farthest-first challenges in translation + direction space."""
    p = np.asarray(poses, float)
    n = len(p)
    if p.shape != (n, 4, 4) or n < 6 or not np.isfinite(p).all():
        raise ValueError("need at least six calibrated poses")
    start = int(.55*n)
    test = list(range(start, start + math.ceil(.20*n)))
    pool = sorted(set(range(n)) - set(test))
    pos = p[:, :3, 3]
    span = max(float(np.linalg.norm(np.ptp(pos, axis=0))), .001)
    feat = np.c_[pos/span, .55*p[:, :3, 2]]
    distances = np.linalg.norm(feat[:, None] - feat[None], axis=2)
    guards = [max(pool, key=lambda j: distances[j, pool].mean())]
    while len(guards) < max(2, round(len(pool)*.30)):
        guards.append(max((i for i in pool if i not in guards),
                          key=lambda i: min(distances[i, guards])))
    return {"fit": sorted(set(pool)-set(guards)), "guard": guards, "test": test}


def examine(path, views, *, tolerance=.15):
    """Include fixed spatial cells to expose losses hidden by changes in visibility."""
    return inspect(path, views, tolerance=tolerance, cells=True)


def challenge_order(fit, guard_views, incumbent):
    """Prioritize new rays near the largest *changed* visible residuals.

    Rank without observing guard RGB or depth. Even low-ranked checks are run
    for an accepted candidate. Returned camera names double as an audit trail.
    """
    guards = list(guard_views)
    if incumbent is None:
        return [g.name for g in guards]
    targets = Counter()
    for view, row in fit["views"].items():
        old = incumbent["fit"]["views"][view]
        for cell, info in row["cells"].items():
            delta = abs(info["score"]-old["cells"][cell]["score"])
            targets[info["owner"]] += delta*(1-info["score"]+.1)
    focus = [uid for uid, value in targets.most_common() if value and uid in fit["groups"]][:5]

    def priority(v):
        score = 0.
        for uid in focus:
            mid = np.mean(fit["groups"][uid]["bounds"], axis=0)
            a = (mid-v.cam_to_world[:3,3]) @ v.cam_to_world[:3,:3]
            if a[2] <= 0:
                continue
            uv = (v.K @ a)[:2]/a[2]
            dist = np.linalg.norm(uv/np.array(v.depth.shape[::-1])-.5)
            score += targets[uid]/(1+dist*dist*8)
        return score
    return [g.name for g in sorted(guards, key=priority, reverse=True)]


def _unit(x):
    if not 0 <= float(x) <= 1:
        raise ValueError("invalid metric")
    return float(x)


def _validate(report):
    if not report.get("brief") or not report.get("id"):
        raise ValueError("missing brief or candidate id")
    for key in ("fit", "guard", "art"):
        part = report[key]
        if not part["views"]:
            raise ValueError("missing views")
        _unit(part["score"])
        for view in part["views"].values():
            _unit(view["score"])
            if key != "art":
                _unit(view["coverage"])
                if not view["cells"]:
                    raise ValueError("empty spatial evidence")
                for cell in view["cells"].values():
                    _unit(cell["score"])
    if set(report["fit"]["views"]) & set(report["guard"]["views"]):
        raise ValueError("fit/guard overlap")
    _unit(report["play"]["score"])
    if type(report["play"]["passed"]) is not bool:
        raise ValueError("missing game verdict")


def _loss(old, new):
    if old["brief"] != new["brief"]:
        raise ValueError("brief changed")
    views, cells = [], []
    for key in ("fit", "guard", "art"):
        a,b = old[key],new[key]
        if a["views"].keys()!=b["views"].keys() or a.get("tolerance")!=b.get("tolerance"):
            raise ValueError("incompatible cameras or tolerance")
        for name, v in a["views"].items():
            q = b["views"][name]
            if key == "art":
                views.append((v["score"]-q["score"], key, name, "score"))
                continue
            if v["evidence"] != q["evidence"] or v["cells"].keys()!=q["cells"].keys():
                raise ValueError("observation changed")
            for metric in ("score", "coverage"):
                views.append((v[metric]-q[metric], key, name, metric))
            for k, u in v["cells"].items():
                t=q["cells"][k]
                cells.append(dict(drop=u["score"]-t["score"], split=key, camera=name,
                                  cell=k, before=u["owner"], after=t["owner"],
                                  signed_m=t["signed_m"]))
    return sorted(views, reverse=True), sorted(cells, key=lambda r:-r["drop"])


def utility(report):
    # Visual proxies cannot compensate for a failed operation or geometry veto.
    return sum(weight*_unit(report[k]["score"]) for k,weight in
               (("fit",.25),("guard",.35),("art",.25),("play",.15)))


def choose(candidate, incumbent=None, anchor=None):
    """Compare against incumbent AND first feasible draft to limit slow drift."""
    _validate(candidate)
    reasons = []
    if not candidate["play"]["passed"]:
        reasons.append("route or interaction failed")
    if candidate.get("visual_veto"):
        reasons.append("visual defect: "+candidate["visual_veto"])
    for uid in candidate["brief"].get("essential", []):
        if uid not in candidate["fit"]["groups"]:
            reasons.append("missing essential "+uid)
    gain = None
    witnesses = {}
    if incumbent is not None:
        gain = utility(candidate)-utility(incumbent)
        for old in (incumbent,anchor or incumbent):
            if old["id"] in witnesses:
                continue
            views,cells = _loss(old,candidate)
            witnesses[old["id"]] = dict(worst_cells=cells[:4],worst_views=views[:4])
            for drop,key,cam,metric in views:
                if drop > (.09 if key=="art" else .03):
                    reasons.append(f"{old['id']} {key} {cam} {metric} regressed")
            if cells[0]["drop"] > .20:
                reasons.append(f"{old['id']} local geometry lost")
            for key,limit in (("guard",.012),("fit",.025),("art",.035),("play",.02)):
                if old[key]["score"]-candidate[key]["score"] > limit:
                    reasons.append(f"{old['id']} {key} mean regressed")
        if gain < .003:
            reasons.append("below minimum gain")
    return dict(id=candidate["id"], accepted=not reasons, reasons=reasons,
                gain=gain, utility=utility(candidate), witnesses=witnesses)


def advance(history, candidate):
    """Return a new immutable decision row. Only feasible worlds become active."""
    if history and history[-1]["stop"]:
        raise ValueError("session stopped")
    if any(item["id"]==candidate["id"] for item in history):
        raise ValueError("repeated candidate")
    accepted=[s for s in history if s["accepted"]]
    incumbent=accepted[-1]["report"] if accepted else None
    row=choose(candidate,incumbent,accepted[0]["report"] if accepted else None)
    active=candidate if row["accepted"] else incumbent
    stall=0 if row["accepted"] else (history[-1]["stall"] if history else 0)+1
    stop=None
    if len(history)+1>=7:
        stop="budget"
    elif active and stall>=2:
        stop="two unsuccessful revisions"
    elif active and row["accepted"] and row["gain"] is not None and row["gain"]<.006:
        previous=history[-1]
        if previous["accepted"] and previous["gain"] is not None and previous["gain"]<.006:
            stop="two marginal gains"
    return dict(**row,report=candidate,active=active["id"] if active else None,stall=stall,stop=stop)


def submit(folder, candidate):
    """Single writer. One atomic journal file per attempt, no moving GLB copies."""
    root=Path(folder)
    root.mkdir(exist_ok=True,parents=True)
    history=[json.loads(p.read_text()) for p in sorted(root.glob("step-*.json"))]
    row=advance(history,candidate)
    dest=root/f"step-{len(history)+1:02d}.json"
    if dest.exists():
        raise ValueError("inconsistent journal")
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row,allow_nan=False,indent=2)+"\n")
    tmp.replace(dest)
    return {k:v for k,v in row.items() if k!="report"}
