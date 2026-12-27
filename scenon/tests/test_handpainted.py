from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from scenon.style import handpainted as pack


IDS = "oak_planks warm_plaster hearth_stone woven_rug linen_fabric painted_wood foliage_cluster glazed_ceramic brushed_brass"


@pytest.mark.parametrize("key", IDS.split())
def test_periodic_recipe(key):
    first = pack.bake(key)
    assert first is pack.bake(key)
    assert set(first) == {"albedo", "normal", "orm"}
    pack._bake.cache_clear()
    second = pack.bake(key)
    assert second == first
    assert first != pack.bake(key, seed=52)
    for slot, data in first.items():
        im = Image.open(BytesIO(data))
        assert im.size == (512, 512) and im.mode == "RGB" and im.format == "PNG"
        assert sha256(im.tobytes()).digest() == sha256(Image.open(BytesIO(second[slot])).tobytes()).digest()
        a = np.array(im, dtype="f4")
        for axis in (0, 1):
            wrap = abs(a.take(0, axis)-a.take(-1, axis))
            assert wrap.mean() < 2.25*abs(np.diff(a, axis=axis)).mean() + .1
        if slot == "albedo":
            # Restrained pigment values and no directional lighting gradient.
            assert 50 < a.min() < a.max() <= 250
            luma = a.mean(2)
            assert luma.std() > 4
            for ramp in np.indices(luma.shape):
                assert abs(np.corrcoef(luma.ravel(), ramp.ravel())[0, 1]) < .36
        elif slot == "normal":
            n = a/127.5 - 1
            assert n[:, :, 2].min() > 0
            assert np.allclose(np.linalg.norm(n, axis=2), 1, atol=.008)
            assert n[:, :, :2].std() > .006
        else:
            assert a[:, :, 0].std() > 1 and a[:, :, 1].std() > 1
            assert bool(a[:, :, 2].mean() > 200) == (key == "brushed_brass")


def test_coverage():
    assert set(pack.RECIPES) == set(IDS.split())
    assert len({pack.bake(k)["albedo"] for k in pack.RECIPES}) == 9
    with pytest.raises(ValueError):
        pack.bake("unknown")


def test_explicit_family_conflict():
    with pytest.raises(ValueError, match="family"):
        pack.resolve("brushed_brass", "fabric", "Chair")


@pytest.mark.parametrize("key, low, deviation", [
    ("hearth_stone", 170, 16), ("warm_plaster", 200, 6), ("woven_rug", 180, 12),
])
def test_large_surface_value_and_contrast(key, low, deviation):
    rgb = np.asarray(Image.open(BytesIO(pack.bake(key)["albedo"])), dtype=float)
    value = rgb.mean(axis=2)
    assert np.quantile(value, .01) >= low
    assert value.std() <= deviation
