"""Perceptual color and shared-image isolation contracts."""
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from scenon.core.glb import append_bytes, encode_glb, load_glb, view_bounds
from scenon.style.color import (harmonize_base_color, harmonize_glb_textures, harmonize_texture_oklab,
                                hex_to_linear_rgb, linear_albedo_mean, linear_rgb_to_oklab,
                                oklab_to_linear_rgb, srgb_u8_to_linear_f32)


@pytest.mark.parametrize("target", ["#b9aa97", "#21120d"])
def test_retarget_effective_teal_without_flattening_brushwork(target):
    image = np.array([[[151, 183, 167], [216, 218, 203], [249, 246, 225]]], dtype="u1")
    pixels = srgb_u8_to_linear_f32(image)
    mean = linear_albedo_mean(Image.fromarray(image))
    np.testing.assert_allclose(mean, pixels.mean((0, 1)), atol=1e-7)
    factor = [.087, .402, .386, .76]
    result = harmonize_base_color(factor, mean, target)
    assert result == harmonize_base_color(factor, mean, target)
    assert result[3] == factor[3] and all(0 <= x <= 1 for x in result)
    before, after = (pixels * f[:3] for f in (factor, result))
    swatch = linear_rgb_to_oklab(hex_to_linear_rgb(target))
    def error(rgb):
        return np.linalg.norm(linear_rgb_to_oklab(rgb.mean((0, 1))) - swatch)
    assert error(after) < .06 * error(before)
    np.testing.assert_allclose(after / after.mean((0, 1)), before / before.mean((0, 1)))


def test_identity_alpha_contrast_and_repeatability():
    image = np.random.default_rng(85).integers(0, 256, (41, 43, 4), dtype="u1")
    original = image.copy()
    linear = srgb_u8_to_linear_f32(image[..., :3])
    lab = linear_rgb_to_oklab(linear)
    np.testing.assert_allclose(oklab_to_linear_rgb(lab), linear, atol=3e-6)
    palette = ["#ff00ff", "19a66e"]
    same = harmonize_texture_oklab(image, palette, strength=0)
    assert np.array_equal(same, image) and not np.shares_memory(same, image)
    result = harmonize_texture_oklab(image, palette, strength=1)
    assert np.array_equal(result, harmonize_texture_oklab(image, palette, strength=1))
    assert np.array_equal(original, image) and not np.array_equal(result, image)
    np.testing.assert_array_equal(result[...,3], image[...,3])
    changed = linear_rgb_to_oklab(srgb_u8_to_linear_f32(result[...,:3]))
    np.testing.assert_allclose(lab[...,0], changed[...,0], atol=.003)


@pytest.mark.parametrize("strength,palette", [(-.01,["abcdef"]), (1.01,["abcdef"]), (np.nan,["abcdef"]),
                                               (.3,[]), (.3,["#abc"]), (.3,["##ff0000"]), (.3,["#zzz999"])])
def test_invalid(strength, palette):
    with pytest.raises(ValueError):
        harmonize_texture_oklab(np.zeros((3,2,4),"u1"), palette, strength=strength)
    with pytest.raises(ValueError):
        harmonize_texture_oklab(np.zeros((3,2,3),"u1"), ["abcdef"])


def test_shared_base_color_and_data_images():
    binary = bytearray()
    doc = dict(asset={"version":"2.0"}, buffers=[{}], bufferViews=[], textures=[], images=[], materials=[])
    for i in range(3):
        buf = BytesIO()
        Image.new("RGBA",(5,9),(130,100,49+i,72)).save(buf, "PNG")
        doc["images"].append(dict(bufferView=append_bytes(doc,binary,buf.getvalue()), mimeType="image/png"))
        doc["textures"].append(dict(source=i))
    doc["textures"].append(dict(source=0, sampler=0))
    doc["samplers"] = [{}]
    for i in [0,0,3]:
        pbr = dict(baseColorTexture=dict(index=i,texCoord=1), metallicRoughnessTexture=dict(index=1),
                   baseColorFactor=[.5,.6,.7,1.])
        doc["materials"].append(dict(normalTexture=dict(index=0), occlusionTexture=dict(index=1),
                                     emissiveTexture=dict(index=2), pbrMetallicRoughness=pbr))
    source = encode_glb(doc,binary)
    prior = sha256(source).digest()
    palette = ["#29bfea"]
    assert harmonize_glb_textures(source,palette,strength=0) == source
    raw = harmonize_glb_textures(source,palette)
    assert raw == harmonize_glb_textures(source,palette) and sha256(source).digest() == prior
    updated, data = load_glb(raw)
    assert data[:len(binary)] == binary and len(updated["images"]) == 4
    assert updated["images"][:3] == doc["images"]
    for i, mat in enumerate(updated["materials"]):
        info = mat["pbrMetallicRoughness"]["baseColorTexture"]
        texture = updated["textures"][info["index"]]
        assert texture["source"] == 3
        assert ("sampler" in texture) == (i==2)
        info["index"] = [0,0,3][i]
        assert mat == doc["materials"][i]
    offset, length = view_bounds(updated, data, updated["images"][3]["bufferView"])
    pixels = np.asarray(Image.open(BytesIO(data[offset:offset+length])))
    assert np.all(pixels[...,3] == 72) and pixels[0,0,2] > 49


def test_extension_normal_keeps_original_image():
    buf, binary = BytesIO(), bytearray()
    Image.new("RGBA", (9, 5), (130, 100, 49, 255)).save(buf, "PNG")
    doc = dict(asset={"version": "2.0"}, buffers=[{}], bufferViews=[], textures=[dict(source=0)])
    doc["images"] = [dict(bufferView=append_bytes(doc, binary, buf.getvalue()), mimeType="image/png")]
    doc["materials"] = [dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),
                             extensions=dict(KHR_materials_clearcoat=dict(clearcoatNormalTexture=dict(index=0))))]
    updated, data = load_glb(harmonize_glb_textures(encode_glb(doc, binary), ["#20acee"]))
    mat = updated["materials"][0]
    assert mat["extensions"] == doc["materials"][0]["extensions"]
    assert updated["textures"][0]["source"] == 0 and updated["images"][0] == doc["images"][0]
    assert data[:len(binary)] == binary
    clone = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    assert updated["textures"][clone]["source"] == 1
