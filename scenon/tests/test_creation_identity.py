import numpy as np
import pytest
from scenon.creation.identity import plan,partition,summarize


def test_split():
    for n in (10,36,161):
        p=np.repeat(np.eye(4)[None],n,axis=0)
        p[:,0,3]=np.arange(n)
        result=partition(p)
        assert result==partition(p)
        assert sorted(result["test"]+result["fit"]+result["guard"])==list(range(n))
        assert result["test"]==result["block"]+result["spread"]


def test_ownership_and_permission():
    seeds=[dict(uid=str(i),label="a",role=r,target=t,substitute="b")
           for i,(r,t) in enumerate(zip(["repeat","repeat","editable","motif","detail"],"aabcd"))]
    tracks={s["uid"]:dict(confirmed=True,point=[0,0,0],best=["1","2"]) for s in seeds}
    assert [r["action"] for r in plan(seeds,tracks)]==["merge","merge","keep","simplify","simplify"]
    seeds[3]["allow_replace"]=True
    tracks["1"]["confirmed"]=False
    assert [r["action"] for r in plan(seeds,tracks)]==["simplify","defer","keep","replace","simplify"]
    seeds[2]["target"]="a"
    with pytest.raises(ValueError):plan(seeds,tracks)


def test_abstention_not_rewarded():
    rows={"a":dict(matched=30,visible=30,action="keep"),"b":dict(matched=0,visible=1,action="defer")}
    assert summarize(rows)["mean"]==.5
    assert summarize({})["mean"] is None


def test_decision_replays_and_keeps_vetoes():
    from scenon.creation.identity import decide
    from scenon.tests.test_creation_critique import report
    def candidate(uid,match):
        r=report(uid)
        r["brief"].update(views=[],player={},routes=[],palette=[],size=[],lighting={})
        r["semantic"]={k:dict(mean=match) for k in ("guard","fit")}
        return r
    first=decide([],candidate("a",.5))
    better=decide([first],candidate("b",.55))
    assert better["accepted"]
    c=candidate("c",.8)
    c["play"]["passed"]=False
    veto=decide([first,better],c)
    assert not veto["accepted"]
    last=decide([first,better,veto],candidate("d",.53))
    assert last["active"]=="b" and last["stop"]=="budget"
