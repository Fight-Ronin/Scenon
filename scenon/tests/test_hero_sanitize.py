"""Generated hero cleanup and strict import/fit regressions."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from scenon.core import glb
from scenon.core.json_io import read
from scenon.create import assets
from scenon.create.compile import compile_spec
from scenon.creation import hero
from scenon.creation.hero_sanitize import sanitize_generated_glb
from scenon.delivery.textures import texture_manifest
from scenon.tests.test_hero_assets import room


def _dirty(*, alpha=255, edge=32, fmt="PNG"):
    # A tetrahedron and one collapsed face, rotated 90 degrees about Z.
    binary = bytearray()
    hints = {"KHR_materials_ior": {"ior": 1.5}, "KHR_materials_specular": {}}
    pbr = dict(baseColorTexture=dict(index=0, extensions={"VENDOR_hint": {}}),
               baseColorFactor=[1, .9, .8, 1], roughnessFactor=.7)
    doc = dict(asset=dict(version="2.0"), extensionsUsed=list(hints), extensionsRequired=list(hints),
               scenes=[dict(nodes=[0])], nodes=[dict(children=[1], translation=[10, 20, 30],
                                                       rotation=[0, 0, 2**-.5, 2**-.5]),
                                                dict(mesh=0, scale=[2, 3, 4])],
               buffers=[{}], bufferViews=[], accessors=[],
               materials=[dict(alphaMode="BLEND", pbrMetallicRoughness=pbr, extensions=hints)],
               samplers=[dict(wrapS=33071, wrapT=33071)], textures=[dict(source=0, sampler=0)])
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "<f4")
    uv = np.array([[0, 0], [1, 0], [0, 1], [.5, .25]], "<f4")
    attrs = dict(POSITION=glb.append_array(doc, binary, pos, "VEC3", 5126, 34962),
                 TEXCOORD_0=glb.append_array(doc, binary, uv, "VEC2", 5126, 34962))
    faces = np.array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, 0, 0, 1], "<u2")
    index = glb.append_array(doc, binary, faces, "SCALAR", 5123, 34963)
    doc["meshes"] = [dict(primitives=[dict(attributes=attrs, indices=index, material=0)])]
    output = BytesIO()
    image = Image.new("RGBA", (edge, edge), (50, 80, 100, alpha))
    if fmt == "JPEG":
        image = image.convert("RGB")
    image.save(output, fmt)
    doc["images"] = [dict(bufferView=glb.append_bytes(doc, binary, output.getvalue()),
                          mimeType="image/" + fmt.lower())]
    return doc, binary


def _prim(doc):
    return doc["meshes"][0]["primitives"][0]


@pytest.mark.parametrize("chunk", [
    b"VP8X\x0a\0\0\0" + bytes(4) + (16383).to_bytes(3, "little") * 2,
    b"VP8X\x0a\0\0\0" + bytes(4) + (4096).to_bytes(3, "little") + bytes(3),
    b"VP8L\x05\0\0\0\x2f" + (4096 << 14).to_bytes(4, "little") + b"\0",
    b"VP8X\x0a\0\0\0" + bytes(8),
])
def test_webp_budget_before_image_open(chunk, monkeypatch):
    doc, binary = _dirty()
    raw = b"RIFF" + (4 + len(chunk)).to_bytes(4, "little") + b"WEBP" + chunk
    doc["images"][0].update(bufferView=glb.append_bytes(doc, binary, raw), mimeType="image/webp")
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("opened unsafe WebP"))
    with pytest.raises(ValueError, match="image budget|WebP"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_webp_pixel_budget_before_image_open(monkeypatch):
    raw = glb.encode_glb(*_dirty(fmt="WEBP"))
    monkeypatch.setattr(hero, "MAX_PIXELS", 1023)
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("opened over-budget WebP"))
    with pytest.raises(ValueError, match="image budget"):
        sanitize_generated_glb(raw)


@pytest.mark.parametrize("mode", ["BLEND", "MASK"])
@pytest.mark.parametrize("alpha,factor,vertex", [
    (0, 1, 1), (255, 0, 1), (255, 1, 0), (204, .8, .75),
    (85, 1, 1), (255, .2, 1), (255, 1, .25),
])
def test_rejects_invisible_effective_alpha(mode, alpha, factor, vertex):
    doc, binary = _dirty(alpha=alpha)
    doc["materials"][0]["alphaMode"] = mode
    doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][3] = factor
    if vertex != 1:
        colors = np.ones((4, 4), "<f4")
        colors[:, 3] = vertex
        _prim(doc)["attributes"]["COLOR_0"] = glb.append_array(doc, binary, colors, "VEC4", 5126, 34962)
    with pytest.raises(ValueError, match="^Hero material has no visible opaque/cutout surface after alpha conversion$"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


@pytest.mark.parametrize("mode", ["BLEND", "MASK"])
@pytest.mark.parametrize("factor,cutoff", [(1, .5), (.25, .25), (1, 1), (0, 0)])
def test_visible_cutout_preserves_inclusive_cutoff(mode, factor, cutoff):
    doc, binary = _dirty()
    mat = doc["materials"][0]
    mat.update(alphaMode=mode, alphaCutoff=cutoff)
    mat["pbrMetallicRoughness"]["baseColorFactor"][3] = factor
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    (_, result, _), = hero._decode(clean)[0]
    if mode == "BLEND" and factor == 1:
        assert result["alphaMode"] == "OPAQUE" and "alphaCutoff" not in result
    else:
        assert result["alphaMode"] == "MASK" and result["alphaCutoff"] == cutoff


@pytest.mark.parametrize("mode", ["BLEND", "MASK"])
@pytest.mark.parametrize("cutoff", [-.01, 1.01, True, .8])
def test_rejects_invalid_or_unreachable_cutoff(mode, cutoff):
    doc, binary = _dirty(alpha=191)
    doc["materials"][0].update(alphaMode=mode, alphaCutoff=cutoff)
    with pytest.raises(ValueError, match="material|Material"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_mask_rejects_invisible_accent_even_with_visible_albedo_elsewhere():
    doc, binary = _mixed()
    doc["materials"][1].update(alphaMode="MASK", alphaCutoff=.75)
    with pytest.raises(ValueError, match="no visible"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_mask_rejects_transparent_grayscale_texture():
    doc, binary = _dirty()
    doc["materials"][0]["alphaMode"] = "MASK"
    png = BytesIO()
    Image.new("LA", (16, 16), (255, 0)).save(png, "PNG")
    doc["images"][0]["bufferView"] = glb.append_bytes(doc, binary, png.getvalue())
    with pytest.raises(ValueError, match="no visible"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


@pytest.mark.parametrize("opaque_width", [1, 32, 64])
def test_blend_uses_resized_cutout_alpha(opaque_width):
    doc, binary = _dirty()
    image = Image.new("RGBA", (64, 64))
    image.paste((255, 255, 255, 255), (0, 0, opaque_width, 64))
    png = BytesIO()
    image.save(png, "PNG")
    doc["images"][0]["bufferView"] = glb.append_bytes(doc, binary, png.getvalue())
    raw = glb.encode_glb(doc, binary)
    if opaque_width == 1:
        with pytest.raises(ValueError, match="no visible"):
            sanitize_generated_glb(raw, max_image_edge=16)
        return
    clean = sanitize_generated_glb(raw, max_image_edge=16)
    (_, mat, _), = hero._decode(clean)[0]
    if opaque_width == 64:
        assert mat["alphaMode"] == "OPAQUE" and "alphaCutoff" not in mat
    else:
        assert mat["alphaMode"] == "MASK" and mat["alphaCutoff"] == .5


@pytest.mark.parametrize("alpha,factor", [(255, .5), (252, .99)])
def test_blend_inclusive_cutoff_and_combined_opaque_threshold(alpha, factor):
    doc, binary = _dirty(alpha=alpha)
    doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][3] = factor
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    (_, mat, _), = hero._decode(clean)[0]
    assert mat["alphaMode"] == "MASK" and mat["alphaCutoff"] == .5


@pytest.mark.parametrize("contributor", ["factor", "vertex"])
def test_blend_with_opaque_texture_and_translucent_color(contributor):
    doc, binary = _dirty()
    if contributor == "factor":
        doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][3] = .75
    else:
        colors = np.ones((4, 4), "<f4")
        colors[-1, 3] = .75
        _prim(doc)["attributes"]["COLOR_0"] = glb.append_array(doc, binary, colors, "VEC4", 5126, 34962)
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    (_, mat, _), = hero._decode(clean)[0]
    assert mat["alphaMode"] == "MASK" and mat["alphaCutoff"] == .5


@pytest.mark.parametrize("width,component,value", [(3, 0, -.01), (4, 3, 1.01)])
def test_invalid_vertex_color(width, component, value):
    doc, binary = _dirty()
    colors = np.ones((4, width), "<f4")
    colors[1, component] = value
    _prim(doc)["attributes"]["COLOR_0"] = glb.append_array(doc, binary, colors, f"VEC{width}", 5126, 34962)
    with pytest.raises(ValueError, match="COLOR_0"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


@pytest.mark.parametrize("defect", ["mesh budget", "primitive budget", "morph targets", "Invalid hero attributes"])
def test_unreachable_mesh_inventory_checked_before_accessor_scan(defect, monkeypatch):
    doc, binary = _dirty()
    prim = _prim(doc)
    if defect == "mesh budget":
        doc["meshes"].extend([dict(primitives=[prim])] * 512)
    elif defect == "primitive budget":
        doc["meshes"].append(dict(primitives=[prim] * 1024))
    elif defect == "Invalid hero attributes":
        doc["meshes"].append(dict(primitives=[dict(prim, attributes=[])]))
    else:
        doc["meshes"].append(dict(primitives=[dict(prim, targets=[{"POSITION": 0}])]))
    monkeypatch.setattr(glb, "accessor_layout", lambda *args: pytest.fail("accessor scan before inventory check"))
    with pytest.raises(ValueError, match=defect):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


@pytest.mark.parametrize("counts", [(8193,), (4096, 4096)])
def test_unreachable_attributes_count_toward_document_budget(counts, monkeypatch):
    doc, binary = _dirty()  # The reachable primitive already has two attributes.
    for count in counts:
        attrs = {f"_CUSTOM_{i}": 0 for i in range(count)}
        doc["meshes"].append(dict(primitives=[dict(attributes=attrs)]))
    monkeypatch.setattr(glb, "accessor_layout", lambda *args: pytest.fail("accessor scan before inventory check"))
    with pytest.raises(ValueError, match="attribute budget"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def _mixed():
    doc, binary = _dirty()
    doc["materials"].append(dict(emissiveFactor=[.8, .2, 0], doubleSided=True, alphaMode="BLEND",
                                 pbrMetallicRoughness=dict(baseColorFactor=[1, .4, .2, .7])))
    prim = _prim(doc)
    attrs = dict(POSITION=prim["attributes"]["POSITION"])
    doc["meshes"][0]["primitives"].append(dict(prim, attributes=attrs, material=1))
    return doc, binary


def test_default_material_accent_still_requires_a_textured_primitive():
    doc, binary = _mixed()
    del doc["meshes"][0]["primitives"][1]["material"]
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    (_, _, base_maps), (_, mat, maps) = hero._decode(clean)[0]
    assert "albedo" in base_maps and not maps
    assert mat == dict(alphaMode="OPAQUE", pbrMetallicRoughness=dict(
        baseColorFactor=[1, 1, 1, 1], roughnessFactor=1.0, metallicFactor=0.0))
    del _prim(doc)["material"]
    del doc["materials"]
    with pytest.raises(ValueError, match="Expected a textured hero with albedo"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


@pytest.mark.parametrize("name", ["KHR_materials_unknown_required", "KHR_materials_pbrSpecularGlossiness",
                                  "KHR_materials_unlit", "KHR_draco_mesh_compression"])
def test_required_extension_must_be_explicitly_supported(name):
    doc, binary = _dirty()
    doc["extensionsRequired"].append(name)
    with pytest.raises(ValueError, match="Unsupported required GLB extension"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_emissive_accent_without_uvs_and_surviving_albedo():
    doc, binary = _mixed()
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    (_, base, maps), (values, accent, empty) = hero._decode(clean)[0]
    assert "albedo" in maps and base["alphaMode"] == "OPAQUE"
    assert not empty
    np.testing.assert_array_equal(values["TEXCOORD_0"], np.tile([[0, 0], [1, 0], [0, 1]], (4, 1)))
    assert accent == dict(doc["materials"][1], alphaMode="MASK", alphaCutoff=.5)
    # A textured material on a collapsed face is insufficient.
    _prim(doc)["indices"] = glb.append_array(doc, binary, np.zeros(3, "<u4"), "SCALAR", 5125, 34963)
    with pytest.raises(ValueError, match="Expected a textured hero with albedo"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_texture_using_only_secondary_chart_keeps_authored_coordinates():
    doc, binary = _dirty()
    attrs = _prim(doc)["attributes"]
    attrs["TEXCOORD_1"] = attrs.pop("TEXCOORD_0")
    doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 1
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    (values, mat, _), = hero._decode(clean)[0]
    assert mat["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] == 1
    np.testing.assert_array_equal(values["TEXCOORD_0"], values["TEXCOORD_1"])


def test_solid_accent_preserves_authored_uvs_and_rejects_collapsed_chart():
    doc, binary = _mixed()
    attrs = doc["meshes"][0]["primitives"][1]["attributes"]
    uv = np.array([[0, 0], [2, 0], [0, 2], [2, 2]], "<f4")
    attrs["TEXCOORD_0"] = glb.append_array(doc, binary, uv, "VEC2", 5126, 34962)
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    indices = glb.array(doc, binary, _prim(doc)["indices"]).ravel()[:-3]
    np.testing.assert_array_equal(hero._decode(clean)[0][1][0]["TEXCOORD_0"], uv[indices])
    uv[3] = [1, 1]  # Only the final surviving triangle collapses.
    attrs["TEXCOORD_0"] = glb.append_array(doc, binary, uv, "VEC2", 5126, 34962)
    with pytest.raises(ValueError, match="Degenerate solid accent UV"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_mixed_chair_exports_without_solid_accent_uvs(room, tmp_path):
    path = Path(hero.__file__).parent / "endfield_hero_library/ef_dining_chair_01.glb"
    doc, binary = glb.load_glb(path)
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            if doc["materials"][prim["material"]]["extras"]["family"] == "emissive":
                del prim["attributes"]["TEXCOORD_0"]
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    spec, binding, _ = room
    binding["style"] = "endfield"
    uid = "DiningChair"
    data = assets.procedural_plan(binding, spec).data
    fit = hero.fit_asset(clean, binding["objects"][0]["span_xyz"])
    data["assets"][uid].update(route=assets.CLOUD, normalization=fit, source_sha256=sha256(clean).hexdigest())
    plan = hero.AssetPlan.freeze(data, {uid: clean})
    scene = compile_spec(spec, tmp_path, binding, "endfield", asset_plan=plan)
    rows = texture_manifest(scene / "world.glb", read(scene / "world.json"))
    chair = [row for row in rows.values() if row["uid"] == uid]
    assert any("albedo" in row["maps"] for row in chair)
    assert any(not row["maps"] and any(row["factors"]["emission"]) for row in chair)


@pytest.mark.parametrize("invalid", [dict(emissiveFactor=[1, 2, 0]), dict(doubleSided=1), dict(alphaMode="bad"),
                                     dict(pbrMetallicRoughness=dict(baseColorFactor=[0, 1, 0, -1]))])
def test_invalid_solid_accent(invalid):
    doc, binary = _mixed()
    doc["materials"][1].update(invalid)
    with pytest.raises(ValueError):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


@pytest.mark.parametrize("name", ["ef_dining_chair_01", "ef_lamp_floor_01", "ef_chest_case_01"])
def test_endfield_solid_emission_survives(name):
    raw = (Path(hero.__file__).parent / "endfield_hero_library" / (name + ".glb")).read_bytes()

    def accents(data):
        return [mat["emissiveFactor"] for _, mat, maps in hero._decode(data)[0]
                if "albedo" not in maps and "emissiveFactor" in mat]

    expected = accents(raw)
    assert expected and accents(sanitize_generated_glb(raw)) == expected


@pytest.mark.parametrize("alpha,mode", [(255, "OPAQUE"), (249, "MASK"), (250, "OPAQUE")])
def test_dirty_scene_becomes_single_loadable_hero(alpha, mode):
    raw = glb.encode_glb(*_dirty(alpha=alpha, edge=2560))
    clean = sanitize_generated_glb(bytearray(raw), max_image_edge=256)
    assert len(clean) <= hero.MAX_HERO_BYTES
    doc, binary = glb.load_glb(clean)
    assert doc["nodes"] == [dict(mesh=0, name="hero")]
    assert doc["scenes"] == [dict(nodes=[0])]
    assert not {"extensionsUsed", "extensionsRequired"} & doc.keys()
    assert doc["samplers"] == [dict(wrapS=10497, wrapT=10497)]
    assert doc["images"][0]["mimeType"] == "image/png"
    assert glb.embedded_image(doc, binary, 0).startswith(b"\x89PNG")
    surfaces, extras = hero._decode(clean)
    assert extras == dict(up="+Y", front="-Z", units="m", sanitized=True)
    (values, mat, maps), = surfaces
    with Image.open(BytesIO(maps["albedo"])) as image:
        assert image.size == (256, 256)
    assert "extensions" not in mat and "extensions" not in mat["pbrMetallicRoughness"]["baseColorTexture"]
    assert mat["pbrMetallicRoughness"]["roughnessFactor"] == .7
    assert mat["alphaMode"] == mode
    assert mat.get("alphaCutoff") == (.5 if mode == "MASK" else None)
    points = values["POSITION"]
    assert points.shape == (12, 3)
    np.testing.assert_allclose(points.min(0), [7, 20, 30])
    np.testing.assert_allclose(points.max(0), [10, 22, 34])
    np.testing.assert_allclose(np.linalg.norm(values["NORMAL"], axis=1), 1, atol=1e-6)
    span = np.array([3., 2., 4.])
    assert hero.fit_asset(clean, span)["uniform_scale"] == pytest.approx(1)
    # With ratios 1, 1, 13/9 the clipped short axes land exactly at 110%.
    target = span * [1, 1, 13 / 9]
    fitted = hero.fit_asset(clean, target)
    assert max(abs(fitted["span_xyz"] / target - 1)) == pytest.approx(.1)
    target[2] += .0001
    with pytest.raises(ValueError, match="10%"):
        hero.fit_asset(clean, target)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_shared_image_optional_maps_and_preserved_axes(fmt):
    doc, binary = _dirty(fmt=fmt)
    if fmt == "WEBP":
        doc["extensionsUsed"].append("EXT_texture_webp")
        doc["extensionsRequired"] = ["EXT_texture_webp"]
        doc["textures"] = [dict(extensions={"EXT_texture_webp": dict(source=0)})]
    doc["asset"]["extras"] = dict(up="+Z", front="+X", units="cm")
    attrs = _prim(doc)["attributes"]
    attrs["TEXCOORD_1"] = attrs["TEXCOORD_0"]
    colors = np.tile(np.array([.25, .5, 1, 1], "<f4"), (4, 1))
    attrs["COLOR_0"] = glb.append_array(doc, binary, colors, "VEC4", 5126, 34962)
    mat = doc["materials"][0]
    mat.update(alphaMode="MASK", alphaCutoff=.4, normalTexture=dict(index=0, scale=.8, texCoord=1),
               occlusionTexture=dict(index=0), emissiveTexture=dict(index=0), emissiveFactor=[.1, .2, .3])
    mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = dict(index=0)
    doc["nodes"].append(dict(mesh=0))
    doc["scenes"][0]["nodes"].append(2)
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    out, _ = glb.load_glb(clean)
    assert len(out["images"]) == len(out["textures"]) == 1
    assert "extensionsRequired" not in out and out["textures"][0]["source"] == 0
    assert out["images"][0]["mimeType"] == "image/png"
    surfaces, extras = hero._decode(clean)
    assert extras == dict(up="+Z", front="+X", units="cm", sanitized=True)
    assert len(surfaces) == 2
    for values, mat, maps in surfaces:
        assert set(maps) == {"albedo", "orm", "normal", "emission"}
        assert all(data.startswith(b"\x89PNG") for data in maps.values())
        assert mat["normalTexture"] == dict(index=0, texCoord=1, scale=.8)
        assert mat["alphaMode"] == "MASK" and mat["alphaCutoff"] == .4
        np.testing.assert_array_equal(values["TEXCOORD_0"], values["TEXCOORD_1"])
        np.testing.assert_array_equal(values["COLOR_0"][0], colors[0])


@pytest.mark.parametrize("normal", [(0, 0, 0), (np.nan, 1, 1), (1, 1, 0)])
def test_repair_or_transform_normals(normal):
    doc, binary = _dirty()
    normals = np.tile(np.array(normal, "<f4"), (4, 1))
    _prim(doc)["attributes"]["NORMAL"] = glb.append_array(doc, binary, normals, "VEC3", 5126, 34962)
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    result = hero._decode(clean)[0][0][0]["NORMAL"]
    assert np.isfinite(result).all()
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-6)
    if normal[0] == 1:
        np.testing.assert_allclose(result[0], np.array([-2, 3, 0]) / np.sqrt(13), atol=1e-6)


def test_opposing_faces_still_have_unit_normals():
    doc, binary = _dirty()
    faces = np.array([0, 1, 2, 0, 2, 1], "<u4")
    _prim(doc)["indices"] = glb.append_array(doc, binary, faces, "SCALAR", 5125, 34963)
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary))
    values = hero._decode(clean)[0][0][0]
    np.testing.assert_allclose(np.linalg.norm(values["NORMAL"], axis=1), 1)


def test_implicit_accessors_checked_before_materialization():
    doc, binary = _dirty()
    index = _prim(doc)["attributes"]["POSITION"]
    doc["accessors"][index] = dict(type="VEC3", componentType=5126, count=hero.MAX_VERTICES + 1)
    with pytest.raises(ValueError, match="vertex budget"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_unindexed_and_degenerate_primitives_and_invalid_metadata():
    doc, binary = _dirty()
    doc["asset"]["extras"] = dict(up="-Z", front="+Z", units="m")
    prim = _prim(doc)
    degenerate = glb.append_array(doc, binary, np.zeros(3, "<u4"), "SCALAR", 5125, 34963)
    doc["meshes"][0]["primitives"].append(dict(prim, indices=degenerate))
    del prim["indices"]
    for index in prim["attributes"].values():
        doc["accessors"][index]["count"] = 3
    clean = sanitize_generated_glb(glb.encode_glb(doc, binary), up="-X", front="+Z", units="mm")
    surfaces, extras = hero._decode(clean)
    assert len(surfaces) == 1 and len(surfaces[0][0]["POSITION"]) == 3
    assert extras == dict(up="-X", front="+Z", units="mm", sanitized=True)


@pytest.mark.parametrize("defect", [
    "skins", "animations", "KHR_draco_mesh_compression", "EXT_meshopt_compression", "unknown",
    "untextured", "missing_uv", "bad_uv", "uv_transform", "reflected", "cycle", "depth",
    "nodes", "accessors", "surfaces", "all_degenerate", "nonfinite", "targets", "mode", "bad_index",
])
def test_reject_invalid_source(defect):
    doc, binary = _dirty()
    prim = _prim(doc)
    pbr = doc["materials"][0]["pbrMetallicRoughness"]
    if defect in ("skins", "animations"):
        doc[defect] = [{}]
    elif defect in ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "unknown"):
        doc["extensionsRequired"].append(defect)
    elif defect == "untextured":
        pbr.pop("baseColorTexture")
    elif defect == "missing_uv":
        del prim["attributes"]["TEXCOORD_0"]
    elif defect == "bad_uv":
        pbr["baseColorTexture"]["texCoord"] = 1
    elif defect == "uv_transform":
        pbr["baseColorTexture"]["extensions"]["KHR_texture_transform"] = dict(offset=[.2, .5])
    elif defect == "reflected":
        doc["nodes"][1]["scale"][0] = -1
    elif defect == "cycle":
        doc["nodes"][1]["children"] = [0]
    elif defect == "depth":
        doc["nodes"] = [dict(children=[i + 1]) for i in range(hero.MAX_DEPTH)] + [dict(mesh=0)]
    elif defect in ("nodes", "accessors"):
        doc[defect].extend([{}] * (4096 if defect == "nodes" else 8192))
    elif defect == "surfaces":
        doc["meshes"][0]["primitives"] *= 513
    elif defect in ("all_degenerate", "bad_index"):
        idx = np.full(3, 0 if defect == "all_degenerate" else 4, "<u4")
        prim["indices"] = glb.append_array(doc, binary, idx, "SCALAR", 5125, 34963)
    elif defect == "nonfinite":
        binary[:4] = np.float32(np.nan).tobytes()
    elif defect == "targets":
        prim["targets"] = []
    elif defect == "mode":
        prim["mode"] = 5
    with pytest.raises(ValueError):
        sanitize_generated_glb(glb.encode_glb(doc, binary))


@pytest.mark.parametrize("kwargs", [dict(up="Y"), dict(front="-Y"), dict(units="ft"),
                                     dict(max_image_edge=15), dict(max_image_edge=4097)])
def test_configuration(kwargs):
    with pytest.raises(ValueError):
        sanitize_generated_glb(glb.encode_glb(*_dirty()), **kwargs)


def test_input_and_repeated_texture_budgets():
    for raw in ("asset.glb", bytes(hero.MAX_HERO_BYTES + 1)):
        with pytest.raises(ValueError, match="oversized"):
            sanitize_generated_glb(raw)
    doc, binary = _dirty(edge=2048)
    doc["meshes"][0]["primitives"] *= 5
    with pytest.raises(ValueError, match="image budget"):
        sanitize_generated_glb(glb.encode_glb(doc, binary))
