"""Run in a disposable Unreal Editor project with legacy FBX import and Python enabled."""
import json
import os
from pathlib import Path
import uuid


def require(test, message):
    if not test:
        raise RuntimeError(message)


def import_fbx(path, destination):
    import unreal as ue

    ui = ue.FbxImportUI()
    ui.set_editor_property("automated_import_should_detect_type", False)
    ui.set_editor_property("mesh_type_to_import", ue.FBXImportType.FBXIT_STATIC_MESH)
    ui.set_editor_property("import_as_skeletal", False)
    ui.set_editor_property("import_materials", True)
    options = ui.get_editor_property("static_mesh_import_data")
    for key, value in dict(combine_meshes=False, transform_vertex_to_absolute=True,
                           auto_generate_collision=False, remove_degenerates=False,
                           convert_scene=True, convert_scene_unit=True,
                           vertex_color_import_option=ue.VertexColorImportOption.REPLACE).items():
        options.set_editor_property(key, value)
    task = ue.AssetImportTask()
    for key, value in dict(filename=str(path), destination_path=destination, automated=True,
                           save=True, options=ui).items():
        task.set_editor_property(key, value)
    ue.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    return [obj for obj in task.get_objects() if isinstance(obj, ue.StaticMesh)]


def test_room(report):
    import unreal as ue

    dest = "/Game/Scenon_" + uuid.uuid4().hex
    level = ue.get_editor_subsystem(ue.LevelEditorSubsystem)
    actors = ue.get_editor_subsystem(ue.EditorActorSubsystem)
    require(level.new_level(dest + "/Map"), "Unable to create level")
    objects = json.loads(report.read_text())["objects"]
    # FBX front-axis choices, constrained to one left-handed conversion per room.
    bases = [(0,1,1,-1), (0,1,-1,1), (1,0,1,1), (1,0,-1,-1)]
    for proxy, stem in ((False, "Room"), (True, "Colliders")):
        rows = [e for e in objects if e["proxy"] == proxy]
        if not rows:
            continue
        meshes = import_fbx(report.parent / (stem+".fbx"), dest + "/" + stem)
        require(len(rows) == len(meshes), f"Expected {len(rows)} meshes, got {len(meshes)}")
        for row in rows:
            uid = row["uid"]
            # A single-mesh FBX can take its name from the file.
            mesh = meshes[0] if len(rows) == 1 else next(
                m for m in meshes if m.get_name() in (uid, stem+"_"+uid))
            require(mesh.get_num_triangles(0) == row["triangles"], uid+" triangles")
            slots = mesh.get_editor_property("static_materials")
            paints = {str(s.get_editor_property("imported_material_slot_name")).lower() for s in slots}
            require(paints == {key.lower() for key in row["palette"]},uid+" paint names")
            box = mesh.get_bounds()
            lo, hi = box.origin - box.box_extent, box.origin + box.box_extent
            def matches(b):
                i,j,s,t = b
                points = [[s*v[i],t*v[j],v[2]] for v in (row["low"],row["high"])]
                return all(abs(100*fn(a)-value)<.2 for fn,vec in ((min,lo),(max,hi))
                           for a,value in zip(zip(*points),(vec.x,vec.y,vec.z)))
            bases = list(filter(matches,bases))
            require(bases,uid+" inconsistent world location, scale or axes")
            enabled = row["collision"] and (proxy or not row["original"])
            if enabled:
                setup = mesh.get_editor_property("body_setup")
                flag = ue.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE
                setup.set_editor_property("collision_trace_flag",flag)
                require(setup.get_editor_property("collision_trace_flag")==flag,uid+" collision trace")
                ue.EditorAssetLibrary.save_loaded_asset(mesh)
            actor = actors.spawn_actor_from_object(mesh, ue.Vector(0,0,0))
            actor.set_actor_label(uid + ("_collision" if proxy else ""))
            component = actor.get_component_by_class(ue.StaticMeshComponent)
            mode = ue.CollisionEnabled.QUERY_AND_PHYSICS if enabled else ue.CollisionEnabled.NO_COLLISION
            component.set_collision_enabled(mode)
            require(component.get_collision_enabled()==mode,uid+" collision enabled")
            if proxy:
                component.set_visibility(False)
                actor.set_actor_hidden_in_game(True)
    require(level.save_current_level(), "Unable to save room")
    ue.log(f"SCENON ROOM OK {report} {dest}")


if __name__ == "__main__":
    import unreal as ue

    reports = sorted(Path(os.environ["SCENON_ROOMS"]).resolve().rglob("checks.json"))
    require(reports, "Missing checks.json")
    for file in reports:
        test_room(file)
    ue.log(f"SCENON UNREAL OK {len(reports)}")
