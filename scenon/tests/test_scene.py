"""Exercise both compilers through the same editable scene."""
import json
import subprocess
import sys

import numpy as np
import pytest
import trimesh as tm

from scenon.core.scene import Instance, Part, Scene, load_geometry
from scenon.creation.construct import World
from scenon.creation.verify import _geometry
from scenon.world.world import assemble


@pytest.mark.parametrize("count", [1, 2])
def test_world_mesh_preserves_vertex_rgba(count):
    colors = np.arange(count * 8 * 4, dtype=np.uint8).reshape(count, 8, 4)
    parts = {}
    for i, rgba in enumerate(colors):
        mesh = tm.creation.box()
        mesh.visual.vertex_colors = rgba
        parts[str(i)] = Part(mesh, {})
    instance = Instance(None, tm.transformations.translation_matrix([3, 2, 1]), parts)
    placed = instance.world_mesh()
    assert placed.visual.kind == "vertex"
    np.testing.assert_array_equal(placed.visual.vertex_colors, colors.reshape(-1, 4))
    np.testing.assert_allclose(placed.bounds.mean(0), [3, 2, 1])
    np.testing.assert_allclose(parts["0"].mesh.bounds.mean(0), [0, 0, 0])


def test_common_edit_and_native_round_trip(tmp_path):
    uid = "Seat_A"
    at = [2, 1, -3]
    table = tm.creation.box([1, .2, .6]).apply_translation([.3, .8, 0])
    leg = tm.creation.box([.2, .7, .2]).apply_translation([.3, .35, 0])
    world = tmp_path / "LowPoly"
    creation = tmp_path / "Creation"
    surface = dict(roughness=.4, collision=False, shadow=False)
    manifest = assemble(world, {"Chair": {"surface": surface}},
                        [dict(id=uid, asset="Chair", yaw=90, at=at)],
                        {"Chair": tm.util.concatenate([table, leg])})

    program = World()
    with program.group(uid, at, np.pi/2, prototype="Chair", collider=False, shadow=False,
                       origin="observed", evidence=["keyframe"], pattern=3):
        program.put(table, "#334455", "wood")
        program.put(leg, "#223344", "metal")
    meta = program.save(creation, player={"walk_m": 2})
    scenes = [Scene.load(folder) for folder in (world, creation)]
    np.testing.assert_allclose(scenes[0].instances[uid].transform, scenes[1].instances[uid].transform)
    np.testing.assert_allclose(scenes[0].to_trimesh().bounds, scenes[1].to_trimesh().bounds, atol=1e-6)
    assert scenes[0].instances[uid].parts[uid].material == {"roughness": .4}
    assert {p.material["family"] for p in scenes[1].instances[uid].parts.values()} == {"wood", "metal"}

    for scene, native, folder in zip(scenes, [manifest, meta], [world, creation], strict=True):
        chair = scene.instances[uid]
        assert chair.prototype == "Chair" and not chair.collision and not chair.shadow
        # Manifest and standalone readers must agree even with an off-centre pivot.
        path = folder / ("Room.glb" if folder == world else "world.glb")
        reference, _, groups, _ = load_geometry(path, [uid])
        assert scene.triangles == groups[uid]["faces"]
        np.testing.assert_allclose(chair.world_mesh().bounds, reference.bounds, atol=1e-6)
        assert scene.save(folder / "copy") == native
        chair.collision = True
        chair.shadow = True
        chair.transform = np.eye(4)
        chair.transform[:3, 3] = [4, 2, 0]
        scene.save(folder / "edited")
        edited = Scene.load(folder / "edited")
        np.testing.assert_allclose(edited.to_trimesh().bounds, [[3.8, 2, -.3], [4.8, 2.9, .3]], atol=1e-6)
        np.testing.assert_allclose(edited.instances[uid].world_mesh().bounds, edited.to_trimesh().bounds)
        assert edited.instances[uid].collision and edited.instances[uid].shadow
        assert edited.instances[uid].options == chair.options
        assert edited.settings == scene.settings
        assert list(edited.instances[uid].parts) == list(chair.parts)


def test_standalone_geometry_preserves_nested_transforms_and_face_owners(tmp_path):
    # Older verification scripts import the private name directly.
    assert _geometry is load_geometry
    model = tm.Scene()
    model.graph.update(frame_to="Z", translation=[2, 0, 0])
    model.graph.update(frame_to="Arm", frame_from="Z", translation=[0, 3, 0])
    model.add_geometry(tm.creation.box(), node_name="Tip", parent_node_name="Arm",
                       transform=tm.transformations.translation_matrix([0, 0, 4]))
    model.add_geometry(tm.creation.box(), node_name="A")
    path = tmp_path / "standalone.glb"
    model.export(path)
    merged, owners, table, names = load_geometry(path)
    assert names == ["A", "Z"]
    np.testing.assert_array_equal(owners, [0] * 12 + [1] * 12)
    np.testing.assert_allclose(merged.triangles[owners == 1].mean(axis=(0, 1)), [2, 3, 4])
    only, owners, inventory, names = load_geometry(path, ["Z", "Z"])
    assert inventory == table and names == ["Z"]
    assert table["Z"] == dict(parts=1, faces=12, bounds=[[1.5, 2.5, 3.5], [2.5, 3.5, 4.5]])
    np.testing.assert_array_equal(owners, np.zeros(len(only.faces)))


def test_collision_stays_in_instance_space(tmp_path):
    mesh = tm.creation.box()
    collider = tm.creation.box([.4, 1, .5])
    assemble(tmp_path, {"Desk": {}}, [dict(id="A", asset="Desk", at=[0, 1, 2])],
             {"Desk": mesh}, {"Desk": collider})
    scene = Scene.load(tmp_path)
    desk = scene.instances["A"]
    assert desk.shadow and desk.collision
    placed = desk.world_mesh()
    np.testing.assert_allclose(placed.bounds, mesh.bounds + [0, 1, 2])
    np.testing.assert_allclose(desk.parts["A"].mesh.bounds, mesh.bounds)
    assert scene.triangles == len(mesh.faces)
    desk.transform[:3, 3] += 2
    scene.save(tmp_path / "next")
    result = Scene.load(tmp_path / "next").instances["A"]
    np.testing.assert_allclose(result.original_collision.bounds, collider.bounds)
    np.testing.assert_allclose(result.transform[:3, 3], [2, 3, 4])
    (tmp_path / "manifest.json").write_text(json.dumps({"Other": {}}))
    with pytest.raises(ValueError, match="instance mismatch"):
        Scene.load(tmp_path)


@pytest.mark.parametrize("filename", ["world.json", "manifest.json"])
def test_duplicate_ids_are_rejected_before_loading_geometry(tmp_path, filename):
    (tmp_path / filename).write_text('{"Seat": {}, "Seat": {}}')
    with pytest.raises(ValueError, match="Duplicate JSON fields"):
        Scene.load(tmp_path)


def test_editors_do_not_require_a_build():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
import scenon.intent.cli
assert "scenon.core.scene" not in sys.modules
from scenon.world import replacement, selective, workspace
from scenon.world.blender import edit_plan
from scenon.world.studio import feedback
assert "scenon.world.job" not in sys.modules
"""], check=True)
