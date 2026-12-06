"""Shared diagnostic command-provider and Godot verification probe for assetize checks and tests."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

from playlatch.core import glb, scene_export, scene_upgrade
from playlatch.core.scene_transfer import mesh_nodes


GODOT_PROBE = '''extends SceneTree

func _initialize():
    call_deferred("verify")

func verify():
    var room = load("res://room.tscn").instantiate()
    root.add_child(room)
    await process_frame
    await physics_frame
    var revision = room.get_node("Geometry/Revision")
    var shell = revision.find_child("RoomShell", true, false)
    var table = revision.find_child("DiningTabletop", true, false)
    assert(shell.get_active_material(0).albedo_texture.get_size() == Vector2(512, 512))
    assert(table.mesh.surface_get_material(0).albedo_texture.get_size() == Vector2(1024, 1024))
    assert(table.material_override.resource_path == "res://tabletop.tres")
    var trigger = table.get_node("Trigger")
    assert(trigger is Area3D and trigger.is_inside_tree() and trigger.monitoring)
    var shape = trigger.get_node("Shape")
    assert(shape is CollisionShape3D and shape.shape is SphereShape3D and not shape.disabled)
    print("ASSETIZE_OK shell=512x512 table=1024x1024 override=res://tabletop.tres trigger=live")
    quit()
'''


def write_canonical_asset(path, gltf_triangles):
    """Center an upright asset, turn it a quarter-turn, and normalize its longest side."""
    lo, hi = gltf_triangles.min(axis=(0, 1)), gltf_triangles.max(axis=(0, 1))
    centered = (gltf_triangles - (lo + hi) / 2) / (hi - lo).max()
    rotated = centered @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])],
               nodes=[dict(mesh=0)], accessors=[], bufferViews=[], buffers=[{}])
    binary = bytearray()
    colors = np.tile([[42, 115, 210], [192, 75, 32]], (len(rotated), 1))[:len(rotated)]
    pos, norm, col, idx, _ = scene_upgrade._triangles_to_gltf_buffers(rotated, colors, np.eye(4), np.zeros(3))
    prim = scene_upgrade._append_primitive(doc, binary, pos, norm, col, idx, None)
    doc["meshes"] = [dict(primitives=[prim])]
    glb.save_glb(path, doc, binary)
    return path


def generate_table(round_arg, feedback_arg, reference=None):
    """Command provider entry point. Only repair after reading the rejected geometry's evidence."""
    env = os.environ
    brief = json.loads(Path(env["PLAYLATCH_BRIEF_JSON"]).read_text())
    assert env["PLAYLATCH_PART_NAME"] == brief["part"]
    assert env["PLAYLATCH_ROUND_IDX"] == round_arg and env["PLAYLATCH_FEEDBACK_JSON"] == feedback_arg
    if feedback_arg:
        feedback = json.loads(Path(feedback_arg).read_text())
        assert round_arg == "2" and feedback["round"] == 1 and feedback["accepted"] is False, feedback
        assert feedback["ext_fs_violation_ratio"] > .2, feedback
        assert len(feedback["diagnostics"]["fs_violation_centroid_local"]) == 3
        assert Path(feedback["diagnostics"]["overlay_path"]).is_file()
    else:
        assert round_arg == "1"

    x, y = np.eye(2)
    w, d = (brief["obb_2d"][key] for key in ("width_m", "length_m"))
    height = brief["height_above_floor_m"]
    if reference:
        # Close the observed curved footprint. Work in a local Z-up frame with the tabletop at zero.
        nodes = mesh_nodes(*glb.load_glb(Path(reference)), np.eye(4))
        table = next(node for node in nodes if node.name == brief["part"])
        points = table.triangles.reshape(-1, 3)[:, [0, 2, 1]].copy()
        points[:, 1] *= -1
        shell = next(node for node in nodes if node.name == "RoomShell")
        floor = np.percentile(shell.triangles[:, :, 1], 1)
        top_z = np.percentile(np.unique(points, axis=0)[:, 2], 90)
        height = top_z - floor
        outline = np.unique(points[:, :2], axis=0)
        outline = outline[ConvexHull(outline).vertices]
        origin = np.r_[outline.mean(axis=0), top_z]
        outline -= origin[:2]
        rim = np.vstack([np.column_stack((outline, np.full(len(outline), z))) for z in (0., -.035)])
        top = scene_upgrade._orient_outward(rim[ConvexHull(rim).simplices])
        support = scene_upgrade._make_box_local(np.zeros(2), .04, .04, x, y, -height, -.035)
        pieces = [top, support]
    else:
        assert Path(env["PLAYLATCH_CUTOUT_PNG"]).is_file()
        pieces = [scene_upgrade._make_box_local(np.zeros(2), w, d, x, y, -.04, 0.)]
        for sx in (-1, 1):
            for sy in (-1, 1):
                center = np.array([sx * (w / 2 - .13), sy * (d / 2 - .14)])
                pieces.append(scene_upgrade._make_box_local(center, .09, .09, x, y, -height, -.04))
    if not feedback_arg:
        overhang = scene_upgrade._make_box_local(np.array([0., -d]), w, 2.3 * d, x, y, -height, -.05)
        pieces.append(overhang)
    local = np.concatenate(pieces)
    destination = Path(env["PLAYLATCH_OUTPUT_GLB"])
    if reference:
        verts = (local + origin).reshape(-1, 3)
        faces = np.arange(len(verts)).reshape(-1, 3)
        normals = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        part = scene_export.MeshPart("Table", verts, faces, normals, np.tile(brief["median_srgb"], (len(faces), 1)))
        scene_export.write_mesh(destination, [part], np.array(brief["capture_to_gltf"]))
    else:
        write_canonical_asset(destination, local @ np.array(brief["capture_to_gltf"])[:3, :3].T)


def command(reference=None):
    args = [sys.executable, "-m", "playlatch.checks.assetize_probe", "--generate", "{round_idx}", "{feedback_json}"]
    if reference:
        args.append(str(reference))
    return args


if __name__ == "__main__":
    if sys.argv[1:2] == ["--generate"]:
        generate_table(*sys.argv[2:])
