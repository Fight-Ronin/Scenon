import numpy as np
import pytest
from scenon.core.scene import Scene
from scenon.creation.construct import World
from scenon.creation.relations import repair,check


def fixture(tmp_path):
    w=World()
    for uid,y,size in [("Table",.4,[1,.8,1]),("Book",.85,[.3,.1,.3]),("Page",.901,[.27,.002,.27])]:
        with w.group(uid):
            w.box([0,y,0],size,"667788")
    w.save(tmp_path)
    return Scene.load(tmp_path)


def test_support_and_backoff(tmp_path):
    s=fixture(tmp_path)
    e=[dict(kind="support",parent="Table",child="Book")]
    assert check(s,e)["passed"]
    for d in ([.6,0,0],[0,.05,0],[0,-.05,0]):
        new,log=repair(s,e,{"Book":d})
        assert log["passed"] and 0<log["fraction"]<1 and not log["attempts"][0]["passed"]
        assert check(new,e,s)["passed"]


def test_contact_and_attachment(tmp_path):
    s=fixture(tmp_path)
    e=[dict(kind="contact",parent="Book",child="Page",normal=[0,1,0]),
       dict(kind="attach",parent="Book",child="Page")]
    new,log=repair(s,e,{"Book":[.3,0,0]})
    assert log["fraction"]==1 and log["carried"]==["Page"]
    assert np.allclose(new.instances["Page"].transform[:3,3]-s.instances["Page"].transform[:3,3],[.3,0,0])
    assert repair(s,e,{"Page":[.1,0,0]})[1]["fraction"]==0
    new.instances["Page"].transform[:2,:2]=[[0,-1],[1,0]]
    assert not check(new,e,s)["passed"]


def test_air_gap_and_invalid(tmp_path):
    s=fixture(tmp_path)
    e=[dict(kind="contact",parent="Book",child="Page",normal=[0,1,0])]
    s.instances["Page"].transform[1,3]+=.012
    assert not check(s,e)["passed"]
    with pytest.raises(ValueError):check(s,e+e)
    with pytest.raises(ValueError):repair(s,e,{"Book":[np.nan,0,0]})
    with pytest.raises(ValueError):check(s,[dict(e[0],normal=[0,0,0])])
