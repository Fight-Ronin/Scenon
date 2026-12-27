"""Single-pass, dependency-aware translation repair of an editable Scene."""
from copy import deepcopy

import numpy as np

from scenon.core.layout import check, groups
from .relations import repair


def prepare(scene, edges, shifts):
    """Expand rigid moves in both directions. Slide loads along fixed surfaces."""
    edges = list(edges)
    parts = groups(scene, edges, shifts)
    moves = {k: np.array(v, dtype=float) for k, v in shifts.items()}
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in moves.values()):
        raise ValueError("invalid translation")
    rigid = [e for e in edges if e["kind"] == "attach"]
    for assembly in groups(scene, rigid, moves):
        requested = [moves[k] for k in assembly if k in moves]
        # Conflicting explicit requests are left intact for the relation veto.
        if any(not np.array_equal(v, requested[0]) for v in requested):
            continue
        normals = []
        for edge in edges:
            if (edge["kind"] != "attach" and edge["child"] in assembly
                    and not any(edge["parent"] in p for p in parts)):
                normals.append([0, 1, 0] if edge["kind"] == "support" else edge["normal"])
        v = requested[0]
        if normals:
            n = np.asarray(normals, float)
            v = v - np.linalg.pinv(n) @ (n @ v)
        moves.update({k: v for k in assembly})
    return [{k: moves[k].tolist() for k in part if k in moves} for part in parts]


def select(scene, edges, shifts, review, *, batch=False, neighbors=False):
    """Return a fresh scene and replayable decisions. review(trial, step) -> list[str].

    With neighbors=True, inspect undeclared local geometry before scoring.
    Review receives the full candidate and a copy of the step for read-only
    scoring. An empty list accepts. Errors abort without mutating the input.
    """
    edges = list(edges)
    parts = prepare(scene, edges, shifts)
    if not check(scene, edges, scene)["passed"]:
        raise ValueError("invalid baseline")
    if batch and parts:
        parts = [{k: v for part in parts for k, v in part.items()}]
    active = deepcopy(scene)
    history = []
    for i, part in enumerate(parts, 1):
        trial, trace = repair(active, edges, part, neighbors=neighbors, reference=scene)
        actual = {k: (v.transform[:3, 3] - active.instances[k].transform[:3, 3]).tolist()
                  for k, v in trial.instances.items() if not np.allclose(
                      v.transform[:3, 3], active.instances[k].transform[:3, 3], atol=1e-8, rtol=0)}
        step = dict(index=i, requested=sorted(shifts.keys() & part.keys()),
                    proposed=part, applied=actual, fraction=trace["fraction"])
        if not actual or not trace["passed"]:
            reasons = ["no feasible movement"]
        elif not check(trial, edges, scene)["passed"]:
            reasons = ["relationship drift"]
        else:
            reasons = review(deepcopy(trial), deepcopy(step))
            if not isinstance(reasons, list) or not all(isinstance(r, str) and r for r in reasons):
                raise ValueError("review must return a list of reasons")
        history.append(dict(**step, accepted=not reasons, reasons=reasons, trace=trace))
        if not reasons:
            active = trial
    return active, history
