import numpy as np
import pytest
import trimesh as tm

from scenon.creation.construct import World, _tube


def test_program(tmp_path):
    w = World()
    with w.group("Item", (2,1,0), np.pi/2, origin="observed", evidence=["0:5,6"]):
        with w.local((0,0,1)):
            w.box((0,0,0),(1,1,1),"#808080","unlit")
    with w.group("Other"):
        w.ball((0,0,0),(.2,.3,.4),"ffccff")
        w.rod((0,0,0),(0,1,0),.02,"ffffff")
        w.box((0,0,0),(1,2,3),"ff0000",r=.1)
        w.pipe([(0,0,0),(0,0,1),(1,1,1)],.04,"eeffdd")
    for _ in range(2):
        meta = w.save(tmp_path)
        s = tm.load_scene(tmp_path/"world.glb",process=False)
        assert set(s.geometry) == set(meta["parts"])
        assert sum(len(m.faces) for m in s.geometry.values()) == meta["triangles"]
        pose,key = s.graph["Item_unlit"]
        m = s.geometry[key].copy().apply_transform(pose)
        assert np.allclose(m.bounds.mean(0),[3,1,0])
        assert np.all(m.visual.vertex_colors == [55,55,55,255])


def test_ids():
    w = World()
    with pytest.raises(ValueError), w.group("NoRef",origin="observed"):
        pass
    with pytest.raises(ValueError), w.group("Part"):
        w.box((0,0,0),(0,1,1),"cc4444")
    with w.group("Part"):
        w.box((0,0,0),(1,1,1),"cc4444")
    with pytest.raises(ValueError), w.group("Part"):
        pass
    with pytest.raises(ValueError), w.group("Bad"):
        w.box((0,0,0),(1,1,1),"cc4444","typo")


def test_sweep():
    m = _tube([(0,0,0),(0,1,0),(1,1,0),(1,1,1)],.03,10,.2)
    assert m.is_volume


def test_physical_coordinates_and_batches(tmp_path):
    from scenon.core.glb import array, load_glb
    from scenon.core.scene import Scene

    w = World("genshin")
    with w.group("Floor", at=(1., 0, -.4), yaw=.58):
        with w.local(scale=(2, 1, 2)):
            w.box((0, -.1, 0), (2, .2, 2), "ffdd99", "wood")
            w.box((0, -.4, 0), (2, .2, 2), "ffdd99", "wood", material_id="painted_wood")
            w.box((0, -.7, 0), (2, .2, 2), "eeeeee", "wood")
    with w.group("Chair", yaw=.67):
        w.rod((0, 0, 0), (0, 1, 0), .06, "ffffff", "metal")
        w.pipe([(1, 0, 0), (1, 1, 0), (2, 1, 0)], .02, "ffffff")
        w.ball((1, 1, 1), (.3, .42, .23), "ffffff", "foliage")
    meta = w.save(tmp_path)
    scene = Scene.load(tmp_path)
    assert len(scene.instances["Floor"].parts) == 3
    assert meta["parts"]["Floor_wood_0"]["material_id"] == "oak_planks"
    assert meta["parts"]["Floor_wood_1"]["material_id"] == "painted_wood"
    doc, binary = load_glb(tmp_path/"world.glb")
    assert len(doc["images"]) == 12 and all("uri" not in im for im in doc["images"])
    for root in doc["scenes"][0]["nodes"]:
        node = doc["nodes"][root]
        for i in node["children"]:
            child = doc["nodes"][i]
            assert child.keys() == {"name", "mesh"}
            prim, = doc["meshes"][child["mesh"]]["primitives"]
            attrs = {k: array(doc, binary, v) for k, v in prim["attributes"].items()}
            n, t = attrs["NORMAL"], attrs["TANGENT"]
            assert np.allclose((n*t[:, :3]).sum(1), 0, atol=1e-5)
            assert np.allclose(np.linalg.norm(t[:, :3], axis=1), 1)
            assert set(abs(t[:, 3])) == {1}
            uv = attrs["TEXCOORD_0"]
            if node["name"] == "Floor":
                top = n[:, 1] > .99
                pos = attrs["POSITION"][top]+node["translation"]
                tile = meta["parts"][child["name"]]["tile_m"]
                assert np.allclose(uv[top]*tile, pos[:, [0, 2]], atol=1e-6)
            if child["name"] == "Chair_metal_0":
                side = abs(n[:, 1]) < .1
                assert np.ptp(uv[side, 0]) == pytest.approx(1/.4)
                assert np.ptp(uv[side, 1]) == pytest.approx(24*.06*np.sin(np.pi/12)/.4)


@pytest.mark.parametrize("family", ["wood", "unlit"])
def test_texture_manifest_enforces_authored_style(tmp_path, family):
    from scenon.core.json_io import read, write
    from scenon.delivery.config import prepare
    from scenon.delivery.textures import texture_manifest

    world = World("endfield")
    with world.group("Chair"):
        world.box((0, 0, 0), (1, 1, 1), "ffffff", family)
    world.save(tmp_path, style="genshin", views=[dict(eye=[0, 1, 2], at=[0, 1, 0])],
               player=dict(feet=[0, 0, 2], at=[0, 1, 0], height=1.65, radius=.18, walk_m=1))
    config = read(tmp_path / "world.json")
    path = tmp_path / "world.glb"
    assert config["texture_manifest"]["style"] == "genshin"
    expected = texture_manifest(path, dict(config, style="genshin"))
    with pytest.raises(ValueError, match="style mismatch.*genshin.*endfield"):
        texture_manifest(path, dict(config, style="endfield"))
    for target in ("toon", "ink"):
        with pytest.raises(ValueError, match=f"style mismatch.*genshin.*{target}"):
            prepare(tmp_path, tmp_path / "wrong", target)
    write(tmp_path / "world.json", {k: v for k, v in config.items() if k != "style"})
    with pytest.raises(ValueError, match="style mismatch.*genshin.*toon"):
        prepare(tmp_path, tmp_path / "wrong", "toon")
    del config["texture_manifest"]["style"]
    write(tmp_path / "world.json", config)
    with pytest.raises(ValueError, match="style mismatch.*genshin.*endfield"):
        prepare(tmp_path, tmp_path / "wrong", "endfield")
    # Pre-P2.5 exports have neither declaration. The bake seed is not a style tag.
    del config["style"]
    write(tmp_path / "world.json", config)
    assert texture_manifest(path, dict(config, style="endfield")) == expected
    _, legacy, models = prepare(tmp_path, tmp_path / "legacy", "genshin")
    assert texture_manifest(models[0], legacy) == expected


def test_imported_charts_and_mirror_sign(tmp_path):
    from scenon.core.glb import array, load_glb

    m = tm.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], process=False)
    chart = np.array([[.1, .2], [.84, .2], [.1, .95]])
    m.visual = tm.visual.TextureVisuals(uv=chart)
    second = 1-chart*[1, -1]-[0, 1]
    w = World()
    with w.group("Card"):
        for i in (0, 1):
            w.put(m, "ffdd99", "wood", uv1=second, uv_sets={"normal": i, "orm": 1-i})
    w.save(tmp_path, style="genshin")
    doc, blob = load_glb(tmp_path/"world.glb")
    for i, mesh in enumerate(doc["meshes"]):
        prim, = mesh["primitives"]
        attrs = {k: array(doc, blob, v) for k, v in prim["attributes"].items()}
        assert np.allclose(attrs["TEXCOORD_0"], chart*[1, -1]+[0, 1])
        assert np.allclose(attrs["TEXCOORD_1"], 1-chart)
        assert np.all(attrs["TANGENT"][:, 3] == (-1 if not i else 1))
        assert doc["materials"][prim["material"]]["normalTexture"]["texCoord"] == i


@pytest.mark.parametrize("style", ["ink", "toon"])
def test_original_export_is_vertex_paint(tmp_path, style):
    from scenon.core.glb import load_glb
    w = World()
    with w.group("Floor"):
        w.box((0, 0, 0), (1, 1, 1), "bcd012", "wood", material_id="unknown")
    w.save(tmp_path)
    legacy = (tmp_path/"world.glb").read_bytes()
    w.save(tmp_path, style=style)
    assert (tmp_path/"world.glb").read_bytes() == legacy
    doc, _ = load_glb(tmp_path/"world.glb")
    assert "images" not in doc and "textures" not in doc
    assert set(doc["meshes"][0]["primitives"][0]["attributes"]) == {"POSITION", "NORMAL", "COLOR_0"}
    with pytest.raises(ValueError, match="material_id"):
        w.save(tmp_path, style="genshin")


def test_local_grain_follows_edits_and_shared_wall_origin(tmp_path):
    from scenon.core.glb import array, load_glb
    w = World("genshin")
    for i in range(2):
        with w.group(f"Beam{i}", (i+1, 0, -1), i*.67):
            w.box([0, 0, 0], [.1, 1.4, .1], "fafafa", "wood")
    with w.group("WallNorth", (1.37, .5, -1)):
        for x, color in [(0., "fafafa"), (1., "ffaaaa")]:
            w.box((x, 0, 0), (1, 1, .2), color)
    w.save(tmp_path)
    doc, blob = load_glb(tmp_path/"world.glb")
    attrs = [{k: array(doc, blob, i) for k, i in m["primitives"][0]["attributes"].items()}
             for m in doc["meshes"]]
    assert np.allclose(attrs[0]["TEXCOORD_0"], attrs[1]["TEXCOORD_0"])
    assert np.ptp(attrs[0]["TEXCOORD_0"][:, 0])*2.4 == pytest.approx(1.4)
    for a in attrs[2:]:
        front = a["NORMAL"][:, 2] > .99
        xy = a["POSITION"][front, :2]+[1.87, .5]
        assert np.allclose(a["TEXCOORD_0"][front]*[2, -2], xy)


def test_textured_base_icosahedron(tmp_path):
    from scenon.core.glb import array, load_glb

    w = World("genshin")
    with w.group("Stone", yaw=.36):
        w.ball((0, 0, 0), (.2, .4, .3), "eeeeee", subdivisions=0)
    assert w.save(tmp_path)["triangles"] == 20
    doc, binary = load_glb(tmp_path/"world.glb")
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    t = array(doc, binary, attrs["TANGENT"])
    np.testing.assert_allclose(np.linalg.norm(t[:, :3], axis=1), 1., atol=1e-5)
    assert np.all(abs(t[:, 3]) == 1)


@pytest.fixture
def triangle_glb(tmp_path):
    from scenon.core.glb import load_glb, save_glb

    points = np.eye(3, dtype="<f4")
    binary = points.tobytes().ljust(146, b"\0") + np.arange(3, dtype="<u2").tobytes()
    doc = dict(asset={"version": "2.0"}, scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name="Tri", mesh=0)],
               meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, TEXCOORD_0=1), indices=2)])],
               buffers=[{}], bufferViews=[dict(buffer=0, byteLength=36, target=34962),
                                          dict(buffer=0, byteOffset=146, byteLength=6, target=34963)],
               accessors=[dict(bufferView=0, count=3, componentType=5126, type="VEC3",
                               min=[0, 0, 0], max=[1, 1, 1]),
                          dict(count=3, componentType=5123, type="VEC2", normalized=True),
                          dict(bufferView=1, count=3, componentType=5123, type="SCALAR")])
    path = tmp_path/"triangle.glb"
    save_glb(path, doc, binary)
    return path, *load_glb(path)


def test_implicit_zero_accessor(triangle_glb):
    from scenon.core.glb import array
    from scenon.core.scene import load_geometry

    path, doc, binary = triangle_glb
    uv = array(doc, binary, 1)
    np.testing.assert_array_equal(uv, np.zeros((3, 2), dtype=np.float32), strict=True)
    assert len(load_geometry(path)[0].faces) == 1
    doc["accessors"][1]["sparse"] = {}
    with pytest.raises(ValueError, match="sparse"):
        array(doc, binary, 1)


def test_accessor_alignment_by_usage(triangle_glb):
    from scenon.core.glb import array

    _, doc, binary = triangle_glb
    np.testing.assert_array_equal(array(doc, binary, 2).ravel(), [0, 1, 2])
    doc["bufferViews"][1]["byteOffset"] = 145
    with pytest.raises(ValueError, match="alignment"):
        array(doc, binary, 2)
    # Even without an ARRAY_BUFFER target, a vertex attribute needs four-byte alignment.
    doc["bufferViews"].append(dict(buffer=0, byteOffset=36, byteLength=16))
    doc["accessors"][1].update(bufferView=2, byteOffset=2)
    with pytest.raises(ValueError, match="alignment"):
        array(doc, binary, 1)
