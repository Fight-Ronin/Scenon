"""Organic Creation solids, style-specific GLBs and real headless garden delivery."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import trimesh as tm

from scenon.core.glb import array, load_glb
from scenon.core.scene import Scene
from scenon.core.style_spec import list_builtin_themes, load_style_spec
from scenon.create import batch_author, looks
from scenon.create.author import _add_part, _world_organics, compile_anime_spec, compile_spec
from scenon.create.compile import _outdoor_horizon
from scenon.creation import construct, organic
from scenon.creation.restyle import active_theme_pack
from scenon.delivery import build
from scenon.tests.test_delivery import settings
from scenon.tests.test_genshin_delivery import godot
from scenon.world.blender.roundtrip import unpack


CENTER = np.array([1.2, -.35, 4.1])
SIZE = [1.7, 1.2, 1.6]
PATH = [[0, 0, 0], [.04, .4, -.1], [-.12, .91, 0], [.13, 1.4, .2]]
CROWN = dict(op="canopy", at=[0, 1.57, .08], size=SIZE, seed=28, color="#78a853", rot=[7, 31, -6])
TRUNK = dict(op="branch", path=PATH, r0=.14, r1=.045, n=12, color="#915539", rot=[0, 32, 0])
STONE = dict(op="rock", at=[.5, .16, .1], size=[.5, .32, .6], color="#998c7f", rot=[0, -17, 0])
GARDEN = dict(groups=[
    dict(uid="Floor", parts=[dict(op="box", at=[0, -.1, 0], size=[6, .2, 6], color="#95a766")]),
    dict(uid="Garden", at=[1.45, 0, 0], yaw=13, parts=[CROWN, TRUNK, STONE]),
])
BINDING = dict(objects=[], relations=[])


def _solid(mesh):
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    assert np.all(mesh.area_faces > 1e-10)
    assert np.isfinite(mesh.vertices).all()
    for normals in (mesh.face_normals, mesh.vertex_normals):
        assert np.allclose(np.linalg.norm(normals, axis=1), 1)


def _frames(mesh, n=None):
    uv = construct._planar(mesh, np.eye(3), bool(n), 0)
    if n:
        construct._arc_uv(mesh, uv, ("rings", n), np.eye(3), True)
    normal = (mesh.vertex_normals[mesh.faces.ravel()] if mesh.metadata.get("custom_normals")
              else construct.normals(mesh))
    tangent = construct._tangents(mesh.triangles, normal, uv)
    assert np.all(abs(tangent[:, 3]) == 1)
    assert np.allclose(np.linalg.norm(tangent[:, :3], axis=1), 1)
    assert np.allclose((normal * tangent[:, :3]).sum(1), 0, atol=1e-6)


@pytest.mark.parametrize("builder,args", [
    (organic.canopy, (CENTER, SIZE)), (organic.rock, (CENTER, SIZE)),
    (organic.branch, (PATH, .15, .03)),
])
def test_seeded_solid(builder, args):
    a, b, c = (builder(*args, seed=i) for i in (12, 12, 13))
    for attr in ("vertices", "faces", "vertex_normals"):
        assert getattr(a, attr).tobytes() == getattr(b, attr).tobytes()
    assert not np.array_equal(a.vertices, c.vertices)


@pytest.mark.parametrize("density,count", [(1, 9), (2, 15), (3, 23)])
@pytest.mark.parametrize("size", [SIZE, [.8, 3.5, .8], [4.5, 1.4, .9], [5, 1, .5], [.05]*3])
def test_dome(density, count, size):
    for seed in (0, 16, 58):
        mesh = organic.canopy(CENTER, size, density=density, seed=seed)
        _solid(mesh)
        assert mesh.body_count == count and len(mesh.faces) == 80*count
        np.testing.assert_allclose(mesh.bounds, CENTER + np.outer([-.5, .5], size), atol=1e-10)
        assert mesh.metadata["custom_normals"]
        normal = mesh.vertex_normals[mesh.faces.ravel()]
        assert np.all((normal * mesh.face_normals.repeat(3, axis=0)).sum(1) > .2)
        dome = tm.unitize((mesh.vertices - CENTER + [0, .12*size[1], 0]) / (.5*np.asarray(size)))
        dome = dome[mesh.faces.ravel()]
        assert (normal*dome).sum() > (construct.normals(mesh)*dome).sum()
        _frames(mesh)


@pytest.mark.parametrize("density", [-1, 0, 4, 8, True, 2.0])
def test_invalid_density(density):
    with pytest.raises(ValueError, match="density"):
        organic.canopy(CENTER, SIZE, density=density)


@pytest.mark.parametrize("builder,kwargs", [
    (organic.canopy, dict(center=[0, False, 0], size=SIZE)),
    (organic.canopy, dict(center=CENTER, size=[1, True, 1])),
    (organic.canopy, dict(center=CENTER, size=SIZE, seed=True)),
    (organic.rock, dict(center=CENTER, size=SIZE, crispness=True)),
    (organic.rock, dict(center=CENTER, size=SIZE, seed=np.bool_(False))),
    *[(organic.branch, dict(dict(path=PATH, r0=.09, r1=.04), **{key: value}))
      for key, value in (("path", [[0, 0, 0], [True, 1, 0]]), ("r0", True), ("r1", True),
                         ("flare", False), ("gnarl", False), ("n", True), ("seed", False))],
])
def test_no_boolean_numbers(builder, kwargs):
    with pytest.raises(ValueError):
        builder(**kwargs)


@pytest.mark.parametrize("r0,r1", [(.16, .04), (.12, .12), (.05, .2)])
def test_taper_and_buttress(r0, r1):
    path = [[0, 0, 0], [0, 2, 0]]
    straight, flared = [organic.branch(path, r0, r1, gnarl=0, flare=f) for f in (0, .5)]
    for mesh in (straight, flared):
        _solid(mesh)
        _frames(mesh, 10)
        rings = mesh.vertices.reshape(-1, 10, 3)
        assert len(rings) >= 6
        radius = np.linalg.norm(rings[:, :, [0, 2]], axis=2)
        t = rings[:, :, 1]/2
        taper = r0 + (r1-r0)*t**.85
        if mesh is straight:
            np.testing.assert_allclose(radius, taper)
        else:
            assert np.all(radius[0] > r0)
            np.testing.assert_allclose(radius[t >= .25], taper[t >= .25])
        assert np.allclose(mesh.face_normals[-16:-8], [0, -1, 0])
        assert np.allclose(mesh.face_normals[-8:], [0, 1, 0])
        side = mesh.triangles_center[:-16, [0, 2]] * mesh.face_normals[:-16, [0, 2]]
        assert np.all(side.sum(1) > 0)


@pytest.mark.parametrize("path", [PATH, [[0, 0, 0], [1, 1, -1]], [[0, 0, 0], [0, 1, 0], [1, 1, 0]]])
@pytest.mark.parametrize("n", [6, 10, 16])
def test_swept_branch(path, n):
    for seed in (0, 3, 34):
        mesh = organic.branch(path, .09, .04, n=n, seed=seed, gnarl=.3, flare=.6)
        _solid(mesh)
        assert len(mesh.vertices) % n == 0 and len(mesh.faces) == 2*len(mesh.vertices)-4
        assert len(mesh.vertices) >= 6*n
        _frames(mesh, n)
        # Even a deeply fluted rim must have consistently oriented fan triangles.
        for fan in np.split(mesh.face_normals[-2*(n-2):], 2):
            assert np.allclose(fan, fan[0])


def test_tight_elbow_keeps_side_faces_outward():
    mesh = organic.branch([[0, 0, 0], [0, .5, 0], [.2, .5, 0]], .25, .035, seed=1)
    _solid(mesh)
    centers = mesh.vertices.reshape(-1, 10, 3).mean(1)
    radial = mesh.triangles_center - centers[mesh.faces // 10].mean(1)
    assert np.all((radial * mesh.face_normals).sum(1)[:-16] > 0)
    _frames(mesh, 10)


def _strict_intersections(mesh):
    """Count edges piercing the interior of nonincident triangles."""
    edges, faces = mesh.edges_unique, mesh.faces
    segments, triangles = mesh.vertices[edges], mesh.triangles
    overlaps = ((segments.max(1)[:, None] >= triangles.min(1)) &
                (segments.min(1)[:, None] <= triangles.max(1))).all(2)
    i, j = np.where(overlaps)
    separate = ~(edges[i, :, None] == faces[j, None, :]).any(axis=(1, 2))
    a, b = segments[i[separate]].transpose(1, 0, 2)
    p, q, r = triangles[j[separate]].transpose(1, 0, 2)
    # Solve p + u*(q-p) + v*(r-p) = a + t*(b-a) for each candidate.
    matrix = np.stack((q-p, r-p, a-b), axis=2)
    mask = abs(np.linalg.det(matrix)) > 1e-14
    u, v, t = np.linalg.solve(matrix[mask], (a-p)[mask, :, None])[:, :, 0].T
    eps = 1e-8
    return np.count_nonzero((u > eps) & (v > eps) & (u+v < 1-eps) & (t > eps) & (t < 1-eps))


@pytest.mark.parametrize("end,seed", [([.3, 0, 0], 0), ([.38, .38, 0], 198)])
def test_hairpin_clearance(end, seed):
    path = [[0, 0, 0], [0, 1, 0], end]
    mesh = organic.branch(path, .09, .04, seed=seed)
    _solid(mesh)
    assert _strict_intersections(mesh) == 0


def test_hairpin_too_tight():
    with pytest.raises(ValueError, match="self-intersecting branch path"):
        organic.branch([[0, 0, 0], [0, 1, 0], [.04, 0, 0]], .09, .04)


def test_segment_distance():
    # Crossing, skew interiors, overlapping parallel projections and endpoint minima.
    a = np.zeros((4, 3))
    b = a + [1, 0, 0]
    c = np.array([[.5, -1, 0], [.3, -1, .125], [.7, .25, 0], [1.3, .4, 0]])
    d = np.array([[.5, 1, 0], [.3, 1, .125], [-1, .25, 0], [2, 1, 0]])
    np.testing.assert_allclose(organic._segment_distance(a, b, c, d), [0, .125, .25, .5])


@pytest.mark.parametrize("width,tip", [(.08, .08), (.2, .05)])
def test_nonadjacent_segment_clearance(width, tip):
    path = [[0, 0, 0], [0, 1, 0], [width, 1, 0], [tip, .1, 0]]
    mesh = organic.branch(path, .09, .04, seed=0)
    _solid(mesh)
    assert _strict_intersections(mesh) == 0
    spine = organic._spine(path, np.random.default_rng(0), .1, minimum=.01)
    radius = np.linalg.norm(mesh.vertices.reshape(-1, 10, 3) - spine[:, None], axis=2)
    assert radius.min() >= .01 - 1e-12
    widest = radius.max(1)
    span = np.maximum(widest[:-1], widest[1:])
    arc = np.r_[0, np.linalg.norm(np.diff(spine, axis=0), axis=1).cumsum()]
    i, j = np.triu_indices(len(span), k=2)
    gap = organic._segment_distance(spine[i], spine[i+1], spine[j], spine[j+1])
    folded = arc[j] - arc[i+1] > gap + 1e-12
    assert np.all((span[i] + span[j])[folded] <= .85 * gap[folded] + 1e-12)


def test_random_u_and_s_turns():
    rng = np.random.default_rng(89)
    accepted = [0, 0]
    for seed in range(300):
        width = rng.uniform(.04, .5)
        tip = rng.uniform(-.15, .55)
        y = rng.uniform(-.1, .85) if seed % 2 == 0 else rng.uniform(1.1, 2.1)
        z = 0 if seed % 4 < 2 else rng.uniform(-.16, .16)
        path = [[0, 0, 0], [0, 1, 0], [width, rng.uniform(.8, 1.2), 0], [tip, y, z]]
        try:
            mesh = organic.branch(path, .09, .04, seed=seed)
        except ValueError as exc:
            assert str(exc) == "self-intersecting branch path"
            continue
        accepted[seed % 2] += 1
        assert _strict_intersections(mesh) == 0, (seed, path)
    assert min(accepted) > 75


@pytest.mark.parametrize("crispness", [0., .55, 1.])
def test_grounded_stone(crispness):
    size = [2.3, .16, 1.1]
    for seed in (0, 1, 27):
        mesh = organic.rock(CENTER, size, seed=seed, crispness=crispness)
        _solid(mesh)
        assert len(mesh.faces) == 320 and len(mesh.vertices) == 162
        np.testing.assert_allclose(mesh.bounds, CENTER + np.outer([-.5, .5], size), atol=1e-10)
        base = np.isclose(mesh.triangles[:, :, 1], mesh.bounds[0, 1], atol=1e-12, rtol=0).all(1)
        assert base.sum() >= 3
        assert np.allclose(mesh.face_normals[base], [0, -1, 0])
        _frames(mesh)


@pytest.mark.parametrize("part", [
    dict(op="unknown"), dict(op="canopy"), dict(op="branch"), dict(op="rock"),
    dict(CROWN, size=[1, -1, 1]), dict(CROWN, size=[1, np.inf, 2]),
    dict(CROWN, density=1.5), dict(CROWN, density=True), dict(CROWN, seed=-1),
    dict(TRUNK, path=PATH[:1]), dict(TRUNK, path=[[0, 0, 0]]*2), dict(TRUNK, r0=0),
    dict(TRUNK, at=[True, 0, 0]), dict(TRUNK, at=[0, np.inf, 0]), dict(TRUNK, at=[0, 1]),
    dict(TRUNK, r1=-1), dict(TRUNK, path=[[0, 0, 0], [0, np.nan, 1]]),
    dict(TRUNK, flare=.61), dict(TRUNK, gnarl=-.1), dict(TRUNK, n=17), dict(TRUNK, n=np.inf),
    dict(STONE, rot=[0, float("nan"), 0]), dict(STONE, size=[1, 1, 0]), dict(STONE, crispness=1.1),
    dict(STONE, at=[None, 1, 0]), dict(STONE, seed=True), dict(STONE, seed=1.5),
])
def test_invalid_part(tmp_path, part):
    with pytest.raises(ValueError, match="Invalid part in Plant|Unsupported anime part op"):
        compile_anime_spec(dict(groups=[dict(uid="Plant", parts=[part])]), tmp_path, BINDING, "toon")
    assert not (tmp_path / "world.glb").exists()


def test_default_seed_before_rotation_and_branch_defaults():
    def build(uid, path, rot, **params):
        world = construct.World()
        with world.group(uid):
            _add_part(world, uid, uid, dict(op="branch", path=path, rot=rot, **params), "toon", False)
        return world._pieces[uid]["wood"][0][0].vertices

    plain = build("Plant", PATH, None)
    np.testing.assert_array_equal(plain, build("Plant", PATH, None, r0=.08, r1=.08*.35))
    assert not np.array_equal(plain, build("Twin", PATH, None))
    assert not np.allclose(plain, build("Plant", (np.array(PATH)+1).tolist(), None)-1)
    rotation = [15, 34, -7]
    matrix = tm.transformations.euler_matrix(*np.radians(rotation))[:3, :3]
    pivot = np.mean(PATH, axis=0)
    np.testing.assert_allclose(build("Plant", PATH, rotation), (plain-pivot) @ matrix.T + pivot, atol=1e-10)


def _attributes(path):
    doc, binary = load_glb(path / "world.glb")
    for mesh in doc["meshes"]:
        prim, = mesh["primitives"]
        idx = array(doc, binary, prim["indices"]).ravel()
        yield mesh["name"], {k: array(doc, binary, v)[idx] for k, v in prim["attributes"].items()}


@pytest.mark.parametrize("style", ["genshin", "endfield", "toon", "ink"])
def test_rotated_glb(tmp_path, style):
    meta = compile_anime_spec(GARDEN, tmp_path, BINDING, style)
    scene = Scene.load(tmp_path)
    assert set(scene.instances) == {"Floor", "Garden"}
    assert scene.triangles == meta["triangles"]
    assert len(scene.instances["Garden"].parts) == 3
    source = organic.canopy([0, 0, 0], SIZE, seed=CROWN["seed"])
    rot = tm.transformations.euler_matrix(0, np.radians(13), 0) @ tm.transformations.euler_matrix(
        *np.radians(CROWN["rot"]))
    expected = source.vertex_normals[source.faces.ravel()] @ rot[:3, :3].T
    textured = style in ("genshin", "endfield")
    seen = set()
    for name, attrs in _attributes(tmp_path):
        assert all(np.isfinite(a).all() for a in attrs.values())
        if name.startswith("Garden"):
            record = meta["parts"][name]
            seen.add(record["family"])
            if record["family"] == "foliage":
                np.testing.assert_allclose(attrs["NORMAL"], expected, atol=1e-6)
            if record["family"] == "wood" and textured:
                assert record["projection"] == "rings"
        if textured:
            tangent = construct._tangents(attrs["POSITION"], attrs["NORMAL"].astype(float), attrs["TEXCOORD_0"])
            np.testing.assert_allclose(attrs["TANGENT"], tangent, atol=1e-6)
        else:
            assert set(attrs) == {"POSITION", "NORMAL", "COLOR_0"}
    assert seen == {"wood", "matte", "foliage"}


@pytest.mark.parametrize("style", ["genshin", "toon"])
def test_nonuniform_scale_and_same_colour_batch(tmp_path, style):
    world = construct.World(style)
    crown = organic.canopy(CENTER, SIZE)
    with world.group("Plant"), world.local(scale=(1.2, .9, .8), rotate=(0, .23, -.2)):
        matrix = world._matrix[:3, :3]
        world.canopy(CENTER, SIZE, "699c43")
        world.ball(CENTER, [.1]*3, "699c43", "foliage")
    world.save(tmp_path)
    expected = tm.unitize(crown.vertex_normals @ np.linalg.inv(matrix))[crown.faces.ravel()]
    _, attrs = next(_attributes(tmp_path))
    np.testing.assert_allclose(attrs["NORMAL"][:len(expected)], expected, atol=1e-6)


@pytest.mark.parametrize("style", ["genshin", "toon"])
@pytest.mark.parametrize("scale", [(3, 1, 1), (5, 1, .5), (1, 1e-7, 1e-7)])
def test_scaled_canopy_hemisphere(tmp_path, style, scale):
    world = construct.World(style)
    with world.group("Plant"), world.local(scale=scale, rotate=(0, .23, -.2)):
        world.canopy([0]*3, [1]*3, "699c43", seed=0)
    world.save(tmp_path)
    _, attrs = next(_attributes(tmp_path))
    a, b, c = attrs["POSITION"].astype(float).reshape(-1, 3, 3).transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    assert np.all(np.linalg.norm(cross, axis=1) > 1e-12)
    face = tm.unitize(cross).repeat(3, axis=0)
    normal = attrs["NORMAL"]
    assert np.all((normal * face).sum(1) > .2)
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-6)
    if style == "genshin":
        assert np.all(abs(attrs["TANGENT"][:, 3]) == 1)


@pytest.mark.parametrize("style", ["genshin", "toon"])
def test_canopy_collapses_after_centering(tmp_path, style):
    world = construct.World(style)
    with world.group("Plant"):
        with world.local(scale=(1, 1e-6, 1e-6), rotate=(0, .23, -.2)):
            world.canopy([0]*3, [1]*3, "699c43", seed=0)
        world.box([2]*3, [1]*3, "998c7f")
    with pytest.raises(ValueError, match="degenerate organic triangles after float32 export"):
        world.save(tmp_path)
    assert not (tmp_path / "world.glb").exists()


@pytest.mark.parametrize("style", ["genshin", "toon"])
def test_collapsed_canopy_rejected_at_placement(style):
    world = construct.World(style)
    with pytest.raises(ValueError, match="float32"):
        with world.group("Plant"), world.local(scale=(1, 1e-8, 1e-8), rotate=(.35, .5, .6)):
            world.canopy([0]*3, [1]*3, "699c43", seed=0)


def test_safe_normals_handles_invalid_corners():
    mesh = organic.canopy(CENTER, SIZE)
    face = mesh.face_normals.repeat(3, axis=0)
    normal = -face.copy()
    normal[::3] = np.nan
    normal[1::3] = np.inf
    np.testing.assert_allclose(organic.safe_normals(mesh, normal), face, atol=1e-10)


def test_final_normals_at_float32_threshold():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    normal = [[np.nan, 0, 0], [0, 0, -1], [np.sqrt(.96), 0, .2]]
    out = organic.finalize_normals(points, normal)
    assert out.dtype == np.float32 and np.all(out[:, 2].astype(float) > .2)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError, match="degenerate organic triangles after float32 export"):
        organic.finalize_normals(points * 1e-7, normal)


@pytest.mark.parametrize("theme", list_builtin_themes())
def test_theme_glb(tmp_path, theme):
    spec = load_style_spec(theme)
    with active_theme_pack(spec):
        meta = compile_anime_spec(GARDEN, tmp_path, BINDING, spec.base_style)
    assert meta["texture_manifest"]["images"]
    assert all(np.all(abs(a["TANGENT"][:, 3]) == 1) for _, a in _attributes(tmp_path))


def _native_garden(tmp_path, style):
    parts = [TRUNK, CROWN, STONE, dict(op="box", at=[0, .08, 0], size=[.4, .16, .4], color="#889955")]
    assets = dict(Tree=dict(parts=parts, pitch=.05), Lawn=dict(parts=GARDEN["groups"][0]["parts"]))
    instances = [dict(id="Floor", asset="Lawn"), dict(id="Garden", asset="Tree", at=[1.45, 0, 0])]
    doc = dict(room=dict(assets=assets, instances=instances), items=["Garden"], guide=[], rig=dict(lights=[]))
    original = deepcopy(doc)
    path = compile_spec(doc, tmp_path, BINDING, style)
    assert doc == original
    return path


@pytest.mark.parametrize("style", ["lowpoly", "voxel"])
def test_native_world(tmp_path, style):
    path = _native_garden(tmp_path, style)
    mesh = Scene.load(path).instances["Garden"].world_mesh()
    assert mesh.bounds[1, 1] > 2 and mesh.bounds[0, 1] < .01
    assert len(mesh.faces) > 400 and np.all(mesh.area_faces > 0)
    if style == "voxel":
        assert np.allclose(abs(mesh.face_normals).max(1), 1)
    else:
        assert np.any(abs(mesh.face_normals).max(1) < .9)


@pytest.mark.parametrize("native", ["LowPoly", "Voxel"])
@pytest.mark.parametrize("part", [
    dict(TRUNK, at=[True, 0, 0]), dict(TRUNK, at=[0, 0, np.inf]), dict(TRUNK, r=True),
    dict(TRUNK, radius=.1), dict(CROWN, family="foliage"), dict(STONE, density=1),
    dict(CROWN, repeat={"count": 2}), dict(TRUNK, cut=[]), dict(CROWN, density=4),
    dict(STONE, rot=[0, 1000000, 0]), dict(TRUNK, rot=[0, False, 0]), dict(CROWN, rot=None),
    dict(CROWN, size=[True, 1, 1]), dict(STONE, crispness=False), dict(TRUNK, seed=True),
])
def test_native_strict_fields(native, part):
    with pytest.raises(ValueError):
        _world_organics(dict(Tree=dict(parts=[part])), native)


@pytest.mark.parametrize("style,pitch", [("LowPoly", .025), ("Voxel", .025), ("Voxel", .035), ("toon", .025)])
@pytest.mark.parametrize("branch", [TRUNK, dict(op="branch", path=[[0, 0, 0], [.2, 1, .2]],
                                               r0=.09, r1=.04, seed=0)])
def test_branch_at(style, pitch, branch):
    def vertices(**params):
        part = dict(branch, **params)
        if style == "toon":
            world = construct.World(style)
            with world.group("Tree"):
                _add_part(world, "Tree", "Tree", part, style, False)
            return world._pieces["Tree"]["wood"][0][0].vertices
        asset = dict(parts=[part], pitch=pitch)
        _world_organics(dict(Tree=asset), style)
        return np.vstack([m.vertices for _, m, _ in unpack(asset["blender"][style])])

    expected = vertices() + [2, 0, 0]
    placed = vertices(at=[2, 0, 0])
    assert placed.shape == expected.shape
    if "rot" not in branch or style == "Voxel":
        assert placed.tobytes() == expected.tobytes()
    else:
        np.testing.assert_allclose(placed, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("native,part,weight", [
    ("LowPoly", STONE, 1), ("Voxel", TRUNK, 1),
    ("LowPoly", dict(CROWN, density=1), 9), ("Voxel", dict(CROWN, density=3), 23),
])
def test_native_shared_budget(native, part, weight, monkeypatch):
    def unexpected_voxelization(*args):
        pytest.fail("over-budget asset reached voxelization")

    monkeypatch.setattr("scenon.create.author.blocks", unexpected_voxelization)
    box = dict(op="box", size=[1]*3, color="#abcdef")
    # Leave one fewer slot than the number of solids the organic part needs.
    parts = [dict(box, repeat=dict(count=512)) for _ in range(7)]
    parts.extend([dict(box, repeat=dict(count=513-weight)), part])
    with pytest.raises(ValueError, match="instance budget"):
        _world_organics(dict(Tree=dict(parts=parts)), native)


@pytest.mark.parametrize("style", ["lowpoly", "voxel", "genshin", "toon"])
def test_organic_guidance(style):
    observation = dict(floor_bounds=[-3, 3, -3, 3], ceiling_y=3, has_ceiling=False)
    binding = dict(BINDING, intent="garden", style=style, walk_task=dict(start_xz=[0, 0], end_xz=[1, 1]))
    if style in ("lowpoly", "voxel"):
        prompts = [looks._world_author_prompt(observation, binding)]
    else:
        prompts = [looks._anime_author_prompt(observation, binding),
                   batch_author._worker_batch_prompt(observation, binding, looks._compact_anchors,
                                                     looks._grounded_context_lines)]
    for prompt in prompts:
        assert prompt.count(looks.ORGANIC_PART_GUIDANCE) == 1
        for bound in ("density 1..3", "seed >= 0", "flare 0..0.6", "crispness 0..1"):
            assert bound in prompt


@pytest.mark.parametrize("style", ["genshin", "endfield", "toon", "ink", "lowpoly", "voxel"])
def test_headless_garden(tmp_path, godot, style, monkeypatch):
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        # Sandboxed Godot cannot read Keychain. Use macOS's PEM in this temporary project.
        templates = shutil.copytree(build.TEMPLATES, tmp_path / "templates")
        with (templates / "project.godot").open("a") as project:
            project.write('\n[network]\ntls/certificate_bundle_override="/etc/ssl/cert.pem"\n')
        monkeypatch.setattr(build, "TEMPLATES", templates)
    source, dest = tmp_path / "garden", tmp_path / "delivery"
    if style in ("lowpoly", "voxel"):
        source = _native_garden(tmp_path, style)
    else:
        compile_anime_spec(GARDEN, source, BINDING, style)
    scene = Scene.load(source)
    horizon = _outdoor_horizon(scene, dict(has_ceiling=False, floor_bounds=[-3, 3, -3, 3]), [])
    opts = settings(tmp_path / "garden.json", editable=["Garden"], locked=["Floor"], outdoor_horizon=horizon,
                    probe=dict(uid="Garden", shift=[.1, 0, 0]))
    # launch requires exactly one BAKE PASS / VERIFY PASS per process and rejects ERROR output.
    report = build.deliver(source, dest, style, godot, settings=opts, render=False)
    assert report["bake"]["triangles"] == scene.triangles and report["bake"]["groups"] == 2
    assert report["save"]["passed"] and report["reopen"]["passed"] and report["reopen"]["save_roundtrip"]
    assert report["frames"] == []
    with ZipFile(dest / "Game.zip") as archive:
        assert "Game/horizon.gd" in archive.namelist()
        assert json.loads(archive.read("Game/world.json"))["outdoor_horizon"] == horizon


@pytest.mark.parametrize("count,reason", [(65, "64 points"), (64, "128 expanded stations")])
def test_branch_preallocation_limits(count, reason, tmp_path, monkeypatch):
    path = [[0, i, 0] for i in range(count)]
    monkeypatch.setattr(organic, "_frames", lambda *_: pytest.fail("allocated rings"))
    with pytest.raises(ValueError, match=reason):
        organic.branch(path, .08, .03)
    with pytest.raises(ValueError, match=reason):
        compile_anime_spec(dict(groups=[dict(uid="Tree", parts=[dict(TRUNK, path=path)])]), tmp_path, BINDING, "toon")


def test_branch_triangle_budgets_before_first_mesh(tmp_path, monkeypatch):
    part = dict(TRUNK, path=PATH[:2], n=10)
    groups = [dict(uid=uid, parts=[part]) for uid in ("A", "B")]
    monkeypatch.setattr(organic, "_frames", lambda *_: pytest.fail("allocated rings"))
    monkeypatch.setattr(organic, "MAX_SCENE_BRANCH_TRIANGLES", 351)
    with pytest.raises(ValueError, match="scene branch triangle budget"):
        compile_anime_spec(dict(groups=groups), tmp_path, BINDING, "toon")
    with pytest.raises(ValueError, match="scene branch triangle budget"):
        _world_organics({g["uid"]: g for g in groups}, "LowPoly")
    with pytest.raises(ValueError, match="scene branch triangle budget"):
        _world_organics({"Tree": groups[0]}, "Voxel", [dict(asset="Tree")] * 2)
    monkeypatch.setattr(organic, "MAX_BRANCH_TRIANGLES", 175)
    with pytest.raises(ValueError, match="branch triangle budget"):
        organic.branch(PATH[:2], .1, .05)


def test_long_branch_skips_disjoint_sweeps(monkeypatch):
    monkeypatch.setattr(organic, "_segment_distance", lambda *_: pytest.fail("disjoint segments"))
    _solid(organic.branch([[0, i, 0] for i in range(20)], .01, .005))


def test_restyle_preserves_implicit_organic_families():
    from scenon.creation.restyle import translate_spec

    for source, target in [("toon", "ink"), ("toon", "genshin"), ("genshin", "toon")]:
        translated = translate_spec(GARDEN, source, target, BINDING)
        parts = translated["groups"][1]["parts"]
        assert [p["family"] for p in parts[:2]] == ["foliage", "wood"]
