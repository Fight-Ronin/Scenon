from pathlib import Path
import numpy as np
import pytest
from scenon.creation.construct import World
from scenon.creation.verify import View
from scenon.creation.explain import compare, diagnose, local_support, advance_local
from scenon.creation.residuals import detect
from scenon.tests.test_creation_critique import report


def _observations():
    for i,x in enumerate([-.12,0.,.12]):
        pose=np.eye(4)
        pose[0,3]=x
        u,v=np.meshgrid(np.arange(100),np.arange(80))
        z=np.full(u.shape,3.)
        z[(abs((u-50)*2/100+x)<.23)&(abs((v-40)*2/100)<.25)]=2.
        yield View(str(i),np.array([[100,0,50],[0,100,40],[0,0,1.]]),pose,z)


def _model(out,x):
    w=World()
    with w.group("Back"):
        w.box([0,0,3.1],[5,5,.2],"cccccc")
    if x is not None:
        with w.group("Front"):
            w.box([x,0,2.05],[.46,.5,.1],"888888")
    w.save(out)
    return out/"world.glb"


@pytest.mark.parametrize("offset,expected",[(None,"missing"),(.63,"misplaced")])
def test_intervention(tmp_path,offset,expected):
    a=_model(tmp_path/"a",offset)
    b=_model(tmp_path/"b",0.)
    views=list(_observations())
    d=detect(a,views)
    answer=diagnose(a,views,d)["hypotheses"][0]
    assert answer["kind"]==expected
    r=compare(a,b,views,d["clusters"])
    assert local_support(r,r)
    assert not local_support(compare(b,a,views,d["clusters"]),r)
    if offset:
        assert answer["uid"]=="Front"
        assert abs(answer["translation"][0]+offset)<.05


def test_exception_and_veto():
    a=advance_local([],report("a"),None)
    q={"region":{"views":{"1":{"gain":.13},"2":{"gain":.2}}}}
    data=dict(fit=q,guard=q,ids=["Panel"])
    b=advance_local([a],report("b"),data)
    assert b["local_exception"] and b["accepted"]
    assert not advance_local([a,b],report("c"),data)["accepted"]
    bad=report("bad")
    bad["play"]["passed"]=False
    assert not advance_local([a],bad,data)["accepted"]
