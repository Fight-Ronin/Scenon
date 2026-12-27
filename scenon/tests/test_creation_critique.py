from copy import deepcopy

import numpy as np
import pytest

from scenon.creation.critique import advance, choose, partition, submit


def report(name, geom=.6, art=.7):
    def side(i):
        cell=dict(score=geom,owner="Panel",signed_m=0.)
        v=dict(score=geom,evidence=[i],coverage=.9,cells={"0,0":cell})
        return dict(views={i:v},score=geom,groups={"Panel":{}})
    return dict(id=name,brief=dict(essential=["Panel"]),fit=side("a"),guard=side("b"),
                art=dict(score=art,views={"c":{"score":art}}),play=dict(score=1.,passed=True))


def test_fold_separation():
    for n in range(6,42):
        p=np.tile(np.eye(4),(n,1,1))
        p[:,0,3]=np.arange(n)
        ids=partition(p)
        assert ids==partition(p)
        assert sorted(sum(ids.values(),[]))==list(range(n))
        assert len(ids["test"])>=n*.2 and len(ids["guard"])>=2
        assert np.all(np.diff(ids["test"])==1)


def test_invention_and_hard_constraints():
    a=report("a")
    b=report("b",.593,.8)
    assert choose(b,a)["accepted"]
    b["play"]["passed"]=False
    assert not choose(b,a)["accepted"]
    b["play"]["passed"]=True
    b["guard"]["views"]["b"]["cells"]["0,0"]["score"]=.39
    assert not choose(b,a)["accepted"]
    b=report("b",.62)
    b["visual_veto"]="unreadable cut"
    assert not choose(b,a)["accepted"]
    b["fit"]["groups"].clear()
    assert not choose(b)["accepted"]


def test_evidence_drift():
    for reset in ("view","brief","nan"):
        a=report("a")
        b=deepcopy(a)
        if reset=="view":
            b["guard"]["views"]["b"]["evidence"]=[3]
        elif reset=="brief":
            b["brief"]["other"]=1
        else:
            b["art"]["score"]=float("nan")
        with pytest.raises(ValueError):
            choose(b,a)


def test_anchor_and_stop(tmp_path):
    a=report("a")
    b=report("b",.59,.78)
    c=report("c",.58,.86)
    assert choose(c,b)["accepted"]
    assert not choose(c,b,a)["accepted"]
    for item in (a,b,c):
        row=submit(tmp_path,item)
    assert row["active"]=="b" and not row["stop"]
    assert submit(tmp_path,report("d"))["stop"]
    with pytest.raises(ValueError):
        submit(tmp_path,report("e"))


def test_marginal_gain_and_budget():
    for step,limit in ((.007,3),(.02,7)):
        rows=[]
        for j in range(limit):
            rows.append(advance(rows,report(str(j),.6+j*step)))
        assert rows[-1]["stop"] and rows[-1]["accepted"]
