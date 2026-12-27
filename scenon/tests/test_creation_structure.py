import numpy as np
import pytest

from scenon.creation.structure import lattice, plane


def test_planes():
    p = np.random.default_rng(123).normal(size=(100,3))
    p[:75,1] = 3 + .001*p[:75,2]
    r = plane(p,.02,preferred=[0,1,0])
    assert r["support"] == list(range(75))
    assert r["offset"] == pytest.approx(3,abs=.001)
    with pytest.raises(ValueError):
        plane(np.ones((4,3)),.02)
    with pytest.raises(ValueError):
        plane(p[:75],.02,preferred=[1,0,0])


def test_repeat():
    r = lattice([3.01,1,2,5,6,4.31],.04)
    assert r["pitch"] == pytest.approx(1,abs=.01)
    assert r["slots"] == [1,2,0,None,3,4]
    assert r["missing"] == [3] and r["rejected"] == [5]
    with pytest.raises(ValueError):
        lattice([1,1,1],.1)
