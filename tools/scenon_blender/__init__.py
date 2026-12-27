"""Blender UI for the Scenon whole-room compiler. No third-party Python packages in Blender."""
bl_info = {
    "name": "Scenon Rooms", "author": "Scenon", "version": (3, 0, 0),
    "blender": (5, 0, 0), "category": "3D View",
    "location": "3D Viewport > Sidebar > Scenon",
    "description": "Generate, revise and export paired Low Poly and Voxel rooms",
}

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
from uuid import uuid4

import bpy
import bpy.utils.previews
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty, IntProperty

from . import local

_task = None
_preview = None
_message = "Ready"
_last = None
_original = None
_session = {}
_settings = {}
_changes = None
_styles = ("LowPoly", "Voxel")
_image_types = (".png", ".jpg", ".jpeg", ".webp")
_icons = None
_approved = None
_approved_room = None


def status():
    return _message


def busy():
    return _task is not None


def _say(message):
    global _message
    _message = str(message)
    print("Scenon:", _message, flush=True)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


class SCENON_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    python: StringProperty(name="Python with scenon[world]", subtype="FILE_PATH")
    godot: StringProperty(name="Godot executable (optional)", subtype="FILE_PATH")

    def draw(self, context):
        self.layout.prop(self, "python")
        self.layout.prop(self, "godot")


def _file_key(value):
    if value:
        try:
            path = Path(bpy.path.abspath(value)).resolve()
            stat = path.stat()
            return (path, stat.st_size, stat.st_mtime_ns)
        except (OSError, ValueError, RuntimeError):
            pass
    return None


def _image_key(context, value):
    root = local.root_of(context.active_object)
    key = _file_key(value)
    return (root.as_pointer(), key) if root and key else None


def _approve_room(self, context):
    global _approved_room
    _approved_room = _room_key(self) if self.consent else None


def _room_key(p):
    attempt = Path(bpy.path.abspath(p.room_replay)) if _resume(p) else None
    return (_file_key(p.source), p.panorama, _file_key(p.room_replay),
            _file_key(str(attempt.with_name("reply.txt"))) if attempt else None)


def _resume(p):
    return Path(p.room_replay).name == "failed.json"


def _approve_image(self, context):
    global _approved
    _approved = _image_key(context, self.target_image) if self.send_image else None


def _invalidate(self, context):
    self.send_parts = self.send_image = False


def _thumbnail(name, value):
    if _icons is not None:
        if name in _icons:
            del _icons[name]
        if value:
            path = Path(bpy.path.abspath(value))
            if path.suffix.lower() in _image_types and path.is_file():
                try:
                    _icons.load(name, str(path), 'IMAGE', force_reload=True)
                except RuntimeError:
                    pass


def _new_image(self, context):
    _invalidate(self, context)
    _thumbnail("target", self.target_image)


def _new_room(self, context):
    self.consent = False
    _thumbnail("room", self.source)


class SCENON_Settings(bpy.types.PropertyGroup):
    brief: StringProperty(name="Edit request",maxlen=2000,update=_invalidate)
    remodel: BoolProperty(name="Remodel",description="Allow replacing, adding and removing parts in both drafts",update=_invalidate)
    feedback: BoolProperty(name="Visual feedback",update=_invalidate,
                           description="Review paired furniture from three angles. Maximum four proposals and four reviews")
    target_image: StringProperty(name="Target furniture", subtype='FILE_PATH', update=_new_image)
    send_image: BoolProperty(name="Send image, brief and parts to Codex",update=_approve_image,
                             description="Send this image, optional brief and the selected furniture's part lists for both styles")
    send_parts: BoolProperty(name="Send brief and part data to Codex")
    reuse_plan: BoolProperty(name="Replay a saved edit plan")
    manual: BoolProperty(name="Manual controls")
    details: BoolProperty(name="Show the original proposal and repairs")
    plan_file: StringProperty(name="Saved plan",subtype="FILE_PATH",update=_invalidate)
    source: StringProperty(name="Source", subtype="FILE_PATH", update=_new_room,
                           description="Room photo, panorama or local design.json")
    room_replay: StringProperty(name="Replay", subtype="FILE_PATH", update=_new_room,
                                 description="Choose design.json for offline replay, or failed.json to resume corrections")
    output: StringProperty(name="Output", subtype="DIR_PATH", description="Parent folder for new projects and snapshots")
    panorama: BoolProperty(name="360° panorama", update=_new_room)
    shape: FloatProperty(name="Shape", description="Shift intermediate heights, keeping the footprint and overall height", default=.30, min=-1, max=1)
    tint: FloatVectorProperty(name="Tint", subtype="COLOR", min=0, max=1, default=(.48,.058,.031))
    use_tint: BoolProperty(name="Tint", default=True)
    strength: FloatProperty(name="Strength", min=0, max=1, default=.78, subtype="FACTOR")
    direction: StringProperty(name="Art", subtype="FILE_PATH", description="Optional local art image or direction.json")
    fbx: BoolProperty(name="FBX", default=True)
    godot: BoolProperty(name="Godot")
    setup: BoolProperty(name="New room")
    consent: BoolProperty(name="Send this photo to Codex", update=_approve_room)


def _prefs():
    entry = bpy.context.preferences.addons.get(__package__)
    return entry.preferences if entry else None


def _binary(key):
    prefs = _prefs()
    value = (getattr(prefs, key, "") if prefs else "") or os.getenv("SCENON_"+key.upper())
    if not value:
        if key == 'python':
            command = shutil.which("scenon")
            if command:
                exe = Path(command).with_name("python.exe" if os.name == "nt" else "python")
                if exe.is_file():
                    value = str(exe)
        else:
            value = shutil.which("godot")
    # Never resolve a virtual environment's python symlink to the system binary.
    if not value or not os.path.isabs(value) or not os.path.isfile(value):
        raise ValueError(f"Set {key.title()} in Scenon Rooms add-on preferences")
    return value


def _project(context):
    scene = context.scene
    style = scene.get("scenon_style")
    if style not in _styles or scene.get("scenon_format") != "scenon.world.v1":
        return None
    if _session.get("id") and _session["id"] == scene.get("scenon_id"):
        return _session.get("project")
    return None


def _remember(context):
    global _settings
    p = context.window_manager.scenon
    _settings = {k: tuple(p.tint) if k=="tint" else getattr(p,k)
                 for k in SCENON_Settings.__annotations__ if k not in ("consent","send_parts","send_image")}
    for k in ("source","output","direction","plan_file","target_image","room_replay"):
        if _settings[k]:
            _settings[k] = bpy.path.abspath(_settings[k])


def _review(project, revision):
    try:
        data = json.loads((project/"review.json").read_text(encoding="utf8"))
        stats = [data[k] for k in ("items","nodes","calls","tokens","samples","repairs")]
        stats.extend(data["triangles"][s] for s in _styles)
        if data["revision"] == revision and all(type(v) is int and v >= 0 for v in stats) and data["mode"] in (
                "photo","panorama","replay","design","export"):
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


@persistent
def _loaded(_):
    global _session, _changes, _preview
    context = bpy.context
    sid = context.scene.get("scenon_id")
    path = Path(bpy.data.filepath)
    if _preview and path.parent.parent != Path(_preview["folder"]):
        _preview = None
    style = context.scene.get("scenon_style")
    folder = path.parent.parent
    if _session.get("id") != sid or (path.parent.name == style and folder != _session.get("project")):
        _session = {}
        _changes = None
        if sid and style in _styles and path.parent.name == style and (folder/"effective/room.json").is_file():
            _session = {"id":sid, "project":folder, "drafts":{}, "review":_review(folder, sid)}
    settings = context.window_manager.scenon
    settings.consent = False
    _invalidate(settings, context)
    for k,v in _settings.items():
        setattr(settings,k,v)
    if not settings.output and _project(context):
        settings.output = str(folder.parent)


def _viewport(context):
    if bpy.app.background or not context.window_manager.windows:
        return None
    window = context.window or context.window_manager.windows[0]
    return max((a for a in window.screen.areas if a.type=='VIEW_3D'),
               key=lambda a:a.width*a.height,default=None)


def _open(path, context, *, keep_view=False):
    # Preserve the artist's actual lens and framing when comparing styles.
    area = _viewport(context)
    root = local.root_of(context.view_layer.objects.active) if keep_view else None
    uid = root.get("instance_id") if root else None
    view = None
    if keep_view and area:
        space = area.spaces.active
        rv = space.region_3d
        view = rv.view_location.copy(),rv.view_rotation.copy(),rv.view_distance,space.lens,rv.view_perspective

    _remember(context)
    if 'FINISHED' not in bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False):
        raise RuntimeError("Could not open "+str(path))
    # Context selection is unavailable in the open_mainfile timer.
    for obj in bpy.context.view_layer.objects:
        if obj.select_get():
            obj.select_set(False)
    bpy.context.view_layer.objects.active = None
    if uid:
        item = next((o for o in bpy.context.scene.objects if o.get("instance_id")==uid),None)
        if item and item.visible_get():
            item.select_set(True)
            bpy.context.view_layer.objects.active = item
    if bpy.app.background:
        return
    fresh = view is None
    if view is None:
        from mathutils import Vector
        project = _project(bpy.context)
        if not project:
            return
        guide = json.loads((project/"effective/guide.json").read_text())
        _,x,y,z,tx,ty,tz,fov = guide[0]
        eye, target = Vector((x,-z,y)), Vector((tx,-tz,ty))
        view = (target, (target-eye).to_track_quat('-Z','Y'), (target-eye).length,
                36/(1.65*math.tan(math.radians(fov)/2)), 'PERSP')
    # After open_mainfile the timer context can lack a window. Wait a tick
    # for Blender to finish restoring screens before applying the camera.
    def frame():
        area = _viewport(bpy.context)
        if not area or Path(bpy.data.filepath) != path:
            return
        space = area.spaces.active
        space.show_region_ui = True
        if fresh:
            space.shading.color_type='MATERIAL'
            space.overlay.show_floor=False
            space.overlay.show_extras=False
            space.overlay.show_axis_x=False
            space.overlay.show_axis_y=False
            space.clip_start=.01
        rv = space.region_3d
        rv.view_location, rv.view_rotation, rv.view_distance, space.lens, mode = view
        rv.view_perspective = 'ORTHO' if mode=='ORTHO' else 'PERSP'
        area.tag_redraw()
    bpy.app.timers.register(frame, first_interval=.08)


def _base(p):
    if not p.output:
        raise ValueError("Choose an output directory")
    folder = Path(bpy.path.abspath(p.output)).expanduser().absolute()
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def _snapshot(context):
    if context.mode != "OBJECT":
        raise ValueError("Return to Object Mode first")
    style = context.scene["scenon_style"]
    drafts = _session["drafts"]
    if "folder" not in _session:
        folder = _base(context.window_manager.scenon)/"Scenon Drafts"/uuid4().hex[:10]
        folder.mkdir(parents=True)
        _session["folder"] = folder
    path = _session["folder"]/(style+"-"+uuid4().hex[:8]+".blend")
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, compress=True, check_existing=False):
        raise RuntimeError("Failed to preserve working copy")
    drafts[style] = path
    _checkpoint(style)
    return path


def _checkpoint(active):
    folder = _session["folder"]
    data = dict(revision=_session["id"], active=active,
                drafts={s:p.resolve().relative_to(folder.resolve()).as_posix() for s,p in _session["drafts"].items()})
    pending = folder/(uuid4().hex+".tmp")
    pending.write_text(json.dumps(data, indent=2), encoding="utf8")
    pending.replace(folder/"session.json")


def _restore(path):
    folder = path.parent.resolve(strict=True)
    if (path.name != "session.json" or path.is_symlink() or path.stat().st_size > 4096
            or folder.parent.name != "Scenon Drafts" or not re.fullmatch("[0-9a-f]{10}",folder.name)):
        raise ValueError("Choose session.json in a Scenon Drafts folder")
    data = json.loads(path.read_text(encoding="utf8"))
    if data["revision"] != _session["id"]:
        raise ValueError("Open the project revision that created these drafts")
    drafts = {}
    for style,name in data["drafts"].items():
        if style not in _styles or not re.fullmatch(
                rf"(?:{style}-[0-9a-f]{{8}}|Proposals-[0-9a-f]{{8}}/[AB]/{style})\.blend",name):
            raise ValueError("Unexpected working copy path")
        file = folder/name
        if not file.is_file() or file.resolve() != file:
            raise ValueError("Missing or linked working copy")
        drafts[style] = file
    if data["active"] not in drafts:
        raise ValueError("Missing active working copy")
    return dict(folder=folder,drafts=drafts,active=data["active"])


def _tint(rgb):
    srgb = (12.92*x if x<=.0031308 else 1.055*x**(1/2.4)-.055 for x in rgb)
    return "#" + "".join(f"{round(x*255):02x}" for x in srgb)


def _start(context, action, recovery=None):
    global _task, _changes
    if busy():
        raise ValueError("Wait for the current job")
    if context.mode != "OBJECT":
        raise ValueError("Return to Object Mode first")
    p = context.window_manager.scenon
    project = _project(context)
    if action != "generate" and not project:
        raise ValueError("Open a generated Room.blend inside its project")
    python = _binary("python")
    job = dict(action=action, blender=bpy.app.binary_path)
    if action == "generate":
        source = Path(bpy.path.abspath(p.source)).resolve()
        if not p.source or not source.is_file():
            raise ValueError("Choose design.json or a source photo")
        visual = source.suffix.lower() != ".json"
        if visual:
            if source.suffix.lower() not in _image_types:
                raise ValueError("Choose a PNG, JPEG or WebP photo")
            if p.room_replay and not _resume(p):
                job["room_replay"] = str(Path(bpy.path.abspath(p.room_replay)).resolve(strict=True))
            elif not p.consent or _approved_room != _room_key(p):
                p.consent = False
                if _resume(p):
                    raise ValueError("Confirm sending the generated scene and error to Codex")
                raise ValueError("Confirm sending this photo to Codex")
            else:
                if _resume(p):
                    job["resume"] = str(Path(bpy.path.abspath(p.room_replay)).resolve(strict=True))
                job["consent"] = True
        p.consent = False
        job.update(source=str(source),panorama=visual and p.panorama)
    else:
        job["project"] = str(project)
    if action in ("generate","export"):
        job["godot"] = _binary("godot") if p.godot else None
        job["review"] = p.godot or not bpy.app.background
        job["output"] = str(_base(p)/(("Room-" if action=="generate" else "Export-")+uuid4().hex[:8]))
    if action == "export":
        job["fbx"] = p.fbx
    if recovery:
        job["edits"] = list(map(str,recovery["drafts"].values()))
    elif action in ("detect","export"):
        _snapshot(context)
        job["edits"] = list(map(str,_session["drafts"].values()))
    root = None
    if action in ("regenerate","propose"):
        root = local.root_of(context.active_object)
        if not root:
            raise ValueError("Select a piece of furniture")
        job.update(uid=root["instance_id"], style=context.scene["scenon_style"],
                   scene_id=_session["id"], shape=p.shape, strength=p.strength,
                   tint=_tint(p.tint) if p.use_tint else "",
                   direction=bpy.path.abspath(p.direction) if p.direction else "")
        if action=="propose":
            image = bpy.path.abspath(p.target_image) if p.remodel and p.target_image else ""
            if image:
                if Path(image).suffix.lower() not in _image_types or not Path(image).is_file():
                    raise ValueError("Choose an existing PNG, JPEG or WebP reference")
                if not p.plan_file and (not p.send_image or not _approved or
                                        _approved != _image_key(context, image)):
                    p.send_image = False
                    raise ValueError("Confirm sending this image, brief and selected parts")
            elif not p.brief.strip():
                raise ValueError("Enter an edit request")
            elif not p.plan_file and not p.send_parts:
                raise ValueError("Confirm sending the brief and part lists")
            send_image = bool(image and not p.plan_file)
            consent = send_image or (not p.plan_file and p.send_parts)
            _invalidate(p, context)
            _snapshot(context)
            job.update(text=p.brief.strip(),consent=consent,remodel=p.remodel,
                       send_views=send_image and p.feedback,
                       target_image=image,send_image=send_image,
                       replay=bpy.path.abspath(p.plan_file) if p.plan_file else "",
                       output=str(_session["folder"]/("Proposals-"+uuid4().hex[:8])),
                       sources={s:str(_session["drafts"].get(s,project/s/"Room.blend")) for s in _styles})
        else:
            _snapshot(context)
    folder = Path(tempfile.mkdtemp(prefix="scenon-job-"))
    path = folder/"job.json"
    path.write_text(json.dumps(job),encoding="utf8")
    env = os.environ.copy()
    for key in ("PYTHONHOME","PYTHONPATH"):
        env.pop(key,None)
    # In a source checkout, use the matching worker even before building a wheel.
    repository = Path(__file__).resolve().parents[2]
    if (repository/"tools/scenon_blender/__init__.py").resolve() == Path(__file__).resolve() and (repository/"scenon/world/blender/addon.py").is_file():
        env["PYTHONPATH"] = str(repository)
    if job.get("consent") and not shutil.which("codex"):
        env["PATH"] = os.pathsep.join([env.get("PATH",""),str(Path.home()/".local/bin"),"/opt/homebrew/bin","/usr/local/bin"])
    with (folder/"log.txt").open("w") as log:
        proc = subprocess.Popen([python,"-m","scenon.world.blender.addon",str(path)],cwd=folder,
                                env=env,stdout=log,stderr=subprocess.STDOUT)
    _task = dict(proc=proc, folder=folder, action=action, project=project, recovery=recovery, scene=context.scene.as_pointer(),
                 filepath=bpy.data.filepath, was_dirty=bpy.data.is_dirty, target=root.as_pointer() if root else None,
                 window=context.window.as_pointer() if context.window else None)
    if root:
        tracked = set()
        for obj in root.children_recursive:
            tracked.add(obj.as_pointer())
            if obj.type == "MESH":
                tracked.add(obj.data.as_pointer())
                for slot in obj.material_slots:
                    if slot.material:
                        tracked.add(slot.material.as_pointer())
                        if slot.material.node_tree:
                            tracked.add(slot.material.node_tree.as_pointer())
        _task["tracked"] = tracked
    _changes = None
    _say({"propose":"Rendering and reviewing…" if job.get("send_views") else "Planning and checking A / B…","generate":"Generating both styles…","regenerate":"Rebuilding "+job.get("uid","")+"…",
          "detect":"Comparing working copies…","export":"Compiling both styles…"}[action])
    if not bpy.app.background:
        bpy.app.timers.register(_tick,first_interval=.2,persistent=True)
    else:
        proc.wait(timeout=900)
        _tick()


class SCENON_OT_apply(bpy.types.Operator):
    bl_idname = "scenon.apply_generated"
    bl_label = "Rebuild Scenon furniture"
    bl_options = {'INTERNAL', 'UNDO'}

    def execute(self, context):
        if not _task or "result" not in _task:
            return {'CANCELLED'}
        result = _task["result"]
        root = local.root_of(context.active_object)
        if _task.get("edited"):
            raise ValueError("Item edited during rebuild. Kept your changes")
        if not root or root.as_pointer() != _task["target"]:
            raise ValueError("Selection changed. Regenerate again")
        count = local.apply(context, result["path"], result["meta"], result["uid"])
        _say(f"{result['uid']}   /   {count} parts rebuilt")
        return {'FINISHED'}


def _complete(task):
    global _last, _original, _changes, _preview
    folder = task["folder"]
    path = folder/"result.json"
    if not path.is_file():
        log = (folder/"log.txt").read_text(errors="replace")
        raise RuntimeError(log.strip()[-260:] or "Worker stopped unexpectedly")
    result = json.loads(path.read_text(encoding="utf8"))
    if not result.get("ok") or task["proc"].returncode:
        if task["action"] == "generate" and result.get("attempt"):
            p = bpy.context.window_manager.scenon
            request = json.loads((folder/"job.json").read_text(encoding="utf8"))
            if (request.get("consent") and task["scene"] == bpy.context.scene.as_pointer()
                    and str(Path(bpy.path.abspath(p.source)).resolve()) == request["source"]
                    and p.panorama == request.get("panorama")):
                p.room_replay = result["attempt"]
        raise RuntimeError(result.get("error", "Worker failed"))
    context = bpy.context
    same = task["scene"] == context.scene.as_pointer() and task["filepath"] == bpy.data.filepath
    if result.get("output"):
        _last = Path(result["output"])
        _original = task["project"] if task["action"] == "export" else None
    if not same:
        _say("File changed. Results were not applied")
        return
    action = task["action"]
    if task.get("recovery"):
        recovery = task["recovery"]
        if bpy.data.is_dirty or context.mode != "OBJECT":
            raise ValueError("Room changed during recovery. Save your work first")
        _open(recovery["drafts"][recovery["active"]],context,keep_view=True)
        _session.update(folder=recovery["folder"],drafts=recovery["drafts"])
        _changes = result["changes"]
        _say(f"Draft recovered   /   {len(_changes)} changed")
    elif action == "generate":
        context.window_manager.scenon.setup = False
        if not bpy.data.is_dirty:
            _open(_last/"LowPoly/Room.blend",context)
            _say("Ready   /   Low Poly + Voxel")
        else:
            _say("Generated. Save current work, then open result")
    elif action == "propose":
        if result.get("unchanged"):
            _say(result["feedback"]["stop"])
            return
        if task.get("edited") or context.mode!="OBJECT" or (bpy.data.is_dirty and not task["was_dirty"]):
            raise ValueError("Room changed while planning. Kept current work")
        _preview = dict(result,style=context.scene["scenon_style"],start=context.scene["scenon_style"])
        try:
            _show_variant(result["preferred"],context)
        except Exception:
            _preview = None
            raise
    elif action == "regenerate":
        task["result"] = result
        window = next((w for w in context.window_manager.windows if w.as_pointer()==task["window"]),None)
        if not window:
            raise ValueError("Window changed. Regenerate again")
        area = next((a for a in window.screen.areas if a.type=='VIEW_3D'),None)
        with context.temp_override(window=window, **({"area":area} if area else {})):
            if 'FINISHED' not in bpy.ops.scenon.apply_generated():
                raise ValueError("Could not replace this item")
    else:
        _changes = result["changes"]
        _say(("Exported both styles" if action=="export" else "Compared")
             +f"   /   {len(_changes)} changed")


def _tick():
    global _task
    if not _task:
        return None
    if _task["proc"].poll() is None:
        return .2
    folder = _task["folder"]
    try:
        _complete(_task)
    except Exception as exc:
        _say("Error: "+str(exc))
        print("Job retained at",folder)
    else:
        shutil.rmtree(folder, ignore_errors=True)
    finally:
        _task = None
    return None


class _Action:
    @classmethod
    def poll(cls, context):
        return not busy() and not _preview and context.mode == 'OBJECT'

    def execute(self, context):
        try:
            _start(context,self.action)
        except Exception as exc:
            _say("Error: "+str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class SCENON_OT_generate(_Action,bpy.types.Operator):
    bl_idname = "scenon.generate"
    bl_label = "Generate room"
    bl_description = "Compile editable Low Poly and Voxel rooms in a new folder"
    action = "generate"


class SCENON_OT_regenerate(_Action,bpy.types.Operator):
    bl_idname = "scenon.regenerate"
    bl_label = "Regenerate selection"
    bl_description = "Replace selected furniture from its project baseline, preserving its pose. A draft is saved first"
    action = "regenerate"


class SCENON_OT_detect(_Action,bpy.types.Operator):
    bl_idname = "scenon.detect"
    bl_label = "Detect changes"
    bl_description = "Compare both working copies to the original project"
    action = "detect"


class SCENON_OT_publish(_Action,bpy.types.Operator):
    bl_idname = "scenon.publish"
    bl_label = "Export both styles"
    bl_description = "Save a separate revision with editable Blender files and lightweight game assets"
    action = "export"


class SCENON_OT_switch(bpy.types.Operator):
    bl_idname = "scenon.switch_style"
    bl_label = "Switch style"
    bl_description = "Save the current working copy and open the paired style. Undo history restarts"

    @classmethod
    def poll(cls, context):
        return not busy() and context.mode=='OBJECT' and bool(_project(context))

    def execute(self, context):
        try:
            old = context.scene["scenon_style"]
            style = "Voxel" if old=="LowPoly" else "LowPoly"
            project = _project(context)
            if _preview:
                if bpy.data.is_dirty:
                    _say("Keep or save preview edits before switching")
                    return {'CANCELLED'}
                _show_variant(_preview["index"],context,style)
                return {'FINISHED'}
            target = _session["drafts"].get(style, project/style/"Room.blend")
            if not target.is_file():
                raise ValueError(f"Missing {style} project")
            _snapshot(context)
            _open(target, context, keep_view=True)
            _say(f"{old} draft saved   /   {style} open")
        except Exception as exc:
            _say("Error: "+str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class _OpenRoom:
    original = False

    @classmethod
    def poll(cls, context):
        return (not busy() and not _preview and context.mode == "OBJECT" and not bpy.data.is_dirty
                and (_original if cls.original else _last) is not None)

    def execute(self, context):
        project = _original if self.original else _last
        style = context.scene["scenon_style"] if _project(context) else "LowPoly"
        path = project/style/"Room.blend"
        if not path.is_file():
            _say("Error: Missing room file")
            return {'CANCELLED'}
        _open(path, context, keep_view=_project(context) in (_original, _last) and bool(_original))
        _say("Opened original" if self.original else "Opened new revision")
        return {'FINISHED'}


class SCENON_OT_open(_OpenRoom, bpy.types.Operator):
    bl_idname = "scenon.open_result"
    bl_label = "Open result"
    bl_description = "Open the new revision after saving any unsaved work"


class SCENON_OT_original(_OpenRoom, bpy.types.Operator):
    bl_idname = "scenon.open_original"
    bl_label = "Open original"
    bl_description = "Open the original project from before the latest export"
    original = True


class SCENON_OT_recover(bpy.types.Operator):
    bl_idname = "scenon.recover"
    bl_label = "Recover drafts"
    bl_description = "Choose session.json from a matching Scenon Drafts folder. Verifies working copies before opening"
    filepath: StringProperty(subtype='FILE_PATH',options={'SKIP_SAVE'})
    filter_glob: StringProperty(default="session.json",options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return bool(_project(context) and not busy() and not _preview
                    and context.mode == "OBJECT" and not bpy.data.is_dirty)

    def invoke(self,context,event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        try:
            recovery = _restore(Path(bpy.path.abspath(self.filepath)))
            _start(context,"detect",recovery)
        except Exception as exc:
            _say("Error: "+str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class SCENON_OT_review(bpy.types.Operator):
    bl_idname = "scenon.open_review"
    bl_label = "Compare room views"
    bl_description = "Open the saved review sheet for this compiled room"

    @classmethod
    def poll(cls, context):
        return bool(context.area and context.area.type == "VIEW_3D" and _project(context)
                    and _session.get("review") and not busy() and not _preview)

    def execute(self, context):
        sheet = _project(context)/"review.jpg"
        if not sheet.is_file() or sheet.is_symlink() or not _review(sheet.parent, _session["id"]):
            _say("Error: Missing local review.jpg")
            return {'CANCELLED'}
        try:
            image = bpy.data.images.load(str(sheet))
        except RuntimeError:
            _say("Error: Could not load review.jpg")
            return {'CANCELLED'}
        area = context.area
        area.type = 'IMAGE_EDITOR'
        space = area.spaces.active
        _session.setdefault("viewers", {})[area.as_pointer()] = (image, space.image, space.show_region_ui)
        space.image = image
        space.show_region_ui = False
        area.tag_redraw()

        def fit():
            try:
                if area.type == 'IMAGE_EDITOR' and area.spaces.active.image == image:
                    region = next(r for r in area.regions if r.type == 'WINDOW')
                    with bpy.context.temp_override(area=area, region=region):
                        bpy.ops.image.view_all(fit_view=True)
            except (ReferenceError, RuntimeError, StopIteration):
                pass
        bpy.app.timers.register(fit, first_interval=.1)
        return {'FINISHED'}


class SCENON_OT_close_review(bpy.types.Operator):
    bl_idname = "scenon.close_review"
    bl_label = "Back to room"
    bl_description = "Return to the 3D view"

    @classmethod
    def poll(cls, context):
        return bool(context.area and context.area.type == 'IMAGE_EDITOR'
                    and context.area.as_pointer() in _session.get("viewers", {}))

    def execute(self, context):
        area = context.area
        image, previous, sidebar = _session["viewers"].pop(area.as_pointer())
        space = area.spaces.active
        space.show_region_ui = sidebar
        try:
            if space.image == image:
                space.image = previous
            if not image.users:
                bpy.data.images.remove(image)
        except ReferenceError:
            pass
        area.type = 'VIEW_3D'
        area.tag_redraw()
        return {'FINISHED'}


def _review_header(self, context):
    if SCENON_OT_close_review.poll(context):
        self.layout.operator("scenon.close_review",icon="BACK")


def _show_variant(index, context, style=None):
    style = style or _preview["style"]
    file = Path(_preview["folder"])/"AB"[index]/(style+".blend")
    _open(file, context, keep_view=True)
    _preview["style"] = style
    _preview["index"] = index
    _say("Preview " + "AB"[index] + "   /   Both styles verified")


class _DropImage:
    filepath: StringProperty(subtype='FILE_PATH',options={'SKIP_SAVE'})
    filter_glob: StringProperty(default=";".join("*"+s for s in _image_types),options={'HIDDEN'})

    def invoke(self,context,event):
        if self.filepath:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        path = Path(bpy.path.abspath(self.filepath)).absolute()
        if path.suffix.lower() not in _image_types or not path.is_file():
            _say("Error: Choose a PNG, JPEG or WebP reference")
            return {'CANCELLED'}
        self.choose(context, path)
        return {'FINISHED'}


class SCENON_OT_drop_room(_DropImage, bpy.types.Operator):
    bl_idname = "scenon.drop_room"
    bl_label = "Scenon Room"
    bl_description = "Preview a room image locally before generating both styles"

    @classmethod
    def poll(cls, context):
        return (not busy() and not _preview and context.mode=="OBJECT"
                and (not _project(context) or context.window_manager.scenon.setup))

    def choose(self, context, path):
        p = context.window_manager.scenon
        p.panorama = False
        p.room_replay = ""
        p.source = str(path)
        if context.area and context.area.type == "VIEW_3D":
            window, area = context.window, context.area
            context.space_data.show_region_ui = True
            # The category is read-only until the sidebar has been drawn.
            def show_room():
                try:
                    region = next(r for r in area.regions if r.type == 'UI')
                    with bpy.context.temp_override(window=window,area=area,region=region):
                        region.active_panel_category = "Scenon"
                        region.tag_redraw()
                except (AttributeError, ReferenceError, RuntimeError, StopIteration):
                    pass
            bpy.app.timers.register(show_room, first_interval=.2)
        _say("Local room image   /   "+path.name)


class SCENON_FH_room(bpy.types.FileHandler):
    bl_idname = "SCENON_FH_room"
    bl_label = "Scenon Room"
    bl_import_operator = "scenon.drop_room"
    bl_file_extensions = ";".join(_image_types)

    @classmethod
    def poll_drop(cls, context):
        return bool(context.area and context.area.type=="VIEW_3D" and SCENON_OT_drop_room.poll(context))


class SCENON_OT_drop_reference(_DropImage, bpy.types.Operator):
    bl_idname = "scenon.drop_reference"
    bl_label = "Scenon Reference"
    bl_description = "Choose an image to guide the selected furniture's shape and finish"

    @classmethod
    def poll(cls,context):
        return (not busy() and not _preview and context.mode=="OBJECT" and bool(_project(context))
                and context.window_manager.scenon.remodel and bool(local.root_of(context.active_object)))

    def choose(self, context, path):
        context.window_manager.scenon.target_image = str(path)
        _say("Local reference   /   "+path.name)


class SCENON_FH_reference(bpy.types.FileHandler):
    bl_idname = "SCENON_FH_reference"
    bl_label = "Scenon Reference"
    bl_import_operator = "scenon.drop_reference"
    bl_file_extensions = ";".join(_image_types)

    @classmethod
    def poll_drop(cls,context):
        return bool(context.area and context.area.type=="VIEW_3D" and context.space_data.show_region_ui
                    and any(r.type=="UI" and r.active_panel_category=="Scenon" for r in context.area.regions)
                    and not context.window_manager.scenon.setup
                    and SCENON_OT_drop_reference.poll(context))


class SCENON_OT_clear_reference(bpy.types.Operator):
    bl_idname = "scenon.clear_reference"
    bl_label = "Clear reference"

    def execute(self,context):
        context.window_manager.scenon.target_image = ""
        _say("Reference cleared")
        return {'FINISHED'}


class SCENON_OT_propose(_Action,bpy.types.Operator):
    bl_idname = "scenon.propose"
    bl_label = "Propose A / B"
    bl_description = "Generate two constrained paired alternatives for this furniture item"
    action = "propose"


class SCENON_OT_variant(bpy.types.Operator):
    bl_idname = "scenon.preview_variant"
    bl_label = "Compare alternatives"
    index: IntProperty(min=0,max=1)

    @classmethod
    def poll(cls, context):
        return bool(_preview) and not busy() and context.mode=="OBJECT"

    def execute(self, context):
        if bpy.data.is_dirty:
            _say("Keep or save preview edits before switching")
            return {'CANCELLED'}
        _show_variant(self.index,context)
        return {'FINISHED'}


class SCENON_OT_accept(bpy.types.Operator):
    bl_idname = "scenon.accept_variant"
    bl_label = "Keep both styles"
    bl_description = "Use this option for both style drafts, leaving the source project unchanged"

    @classmethod
    def poll(cls, context):
        return bool(_preview) and not busy() and context.mode=="OBJECT"

    def execute(self, context):
        global _preview
        version = "AB"[_preview["index"]]
        draft = Path(_preview["folder"])/version
        _session["drafts"].update({s:draft/(s+".blend") for s in _styles})
        _checkpoint(context.scene["scenon_style"])
        _preview = None
        _say("Kept "+version+"   /   Low Poly + Voxel")
        return {'FINISHED'}


class SCENON_OT_revert(bpy.types.Operator):
    bl_idname = "scenon.cancel_variants"
    bl_label = "Restore"
    bl_description = "Return to the working copy from before this request"

    @classmethod
    def poll(cls, context):
        return bool(_preview) and not busy() and context.mode=="OBJECT"

    def execute(self, context):
        global _preview
        if bpy.data.is_dirty:
            _say("Save preview edits first")
            return {'CANCELLED'}
        original = _session["drafts"][_preview["start"]]
        _open(original,context,keep_view=True)
        _preview = None
        _say("Original working copy restored")
        return {'FINISHED'}


def _wrapped(box, text, width):
    import unicodedata
    line = ""
    size = 0
    for char in text:
        n = 2 if unicodedata.east_asian_width(char) in ("F","W") else 1
        if size+n > width:
            box.label(text=line)
            line,size = "",0
        line += char
        size += n
    if line:
        box.label(text=line)


def _agent_panel(col, context, p, root):
    box = col.box()
    box.label(text=_preview["uid"] if _preview else root["instance_id"] if root else "Select furniture",
              icon="OBJECT_DATA")
    width = max(19,int(context.region.width/(8*context.preferences.system.ui_scale))-5)
    reference = p.remodel and p.target_image
    if not _preview:
        box.enabled = bool(root)
        box.prop(p,"remodel",text="Remodel parts",toggle=True,icon="MOD_BUILD")
    if reference:
        row = box.row(align=True)
        if _preview:
            row.label(text=Path(reference).name,icon='IMAGE_DATA')
        else:
            row.operator("scenon.drop_reference",text=Path(reference).name,icon='FILE_FOLDER')
            row.operator("scenon.clear_reference",text="",icon='X')
        if _icons and "target" in _icons:
            row = box.row()
            row.alignment = 'CENTER'
            row.template_icon(icon_value=_icons["target"].icon_id,scale=min(6.5,width/3))
    elif p.remodel and not _preview:
        box.operator("scenon.drop_reference",text="Choose reference",icon='IMAGE_DATA')
        box.label(text="Drop image in 3D View")
        box.label(text="Choose Scenon Reference")
    if not _preview:
        box.prop(p,"brief",text="",icon="GREASEPENCIL",placeholder="Optional brief" if reference else "Edit request")
        if not p.brief and not reference:
            box.label(text="Describe the changes above")
        else:
            _wrapped(box.column(align=True),p.brief[:200],width)
        if p.reuse_plan or p.plan_file:
            box.prop(p,"plan_file",text="Plan")
        if p.plan_file:
            box.label(text="Replay saved plan",icon="FILE_REFRESH")
        elif reference:
            box.prop(p,"feedback",text="Visual feedback",toggle=True,icon="VIEW_CAMERA")
            box.prop(p,"send_image",text="Send to Codex")
            if p.feedback:
                box.label(text="Photo, parts, brief + 6 views")
                box.label(text="Up to 8 calls   /   paired parts")
            else:
                box.label(text="Image + brief + both part lists")
        else:
            box.prop(p,"send_parts",text="Send brief + parts to Codex")
        box.operator("scenon.propose",text="Review & repair" if reference and p.feedback and not p.plan_file else "Propose A / B",icon='LIGHT')
        row=box.row(align=True)
        row.prop(p,"reuse_plan",text="Replay",toggle=True)
        row.prop(p,"manual",text="Sliders",toggle=True)
        return
    row = box.row(align=True)
    i = _preview["index"]
    for k in (0,1):
        label = ("Before","After")[k] if "feedback" in _preview else "AB"[k]
        label += "  ★" if _preview["preferred"]==k else ""
        row.operator("scenon.preview_variant",text=label,depress=i==k).index=k
    opt = _preview["candidates"][i]
    if "feedback" in _preview:
        info=_preview["feedback"]
        box.label(text=f"{len(info['touched'])} parts   ·   {len(info['usage'])} calls")
        box.prop(p,"details",text="Review notes",toggle=True)
        if p.details:
            _wrapped(box.column(align=True),info["stop"],width)
        box.operator("scenon.accept_variant",icon='CHECKMARK')
        box.operator("scenon.cancel_variants",icon='LOOP_BACK')
        box.operator("wm.path_open",text="Views and reports",icon='FILE_FOLDER').filepath = _preview["folder"]
        return
    if _preview["replay"]:
        box.label(text="Saved plan   /   Replay")
    _wrapped(box.column(align=True),opt["title"],width)
    for style, info in opt["styles"].items():
        if "remove" in info:
            box.label(text=f"{style}    −{len(info['remove'])}   +{len(info['added'])}   ·   {len(info['repairs'])} fixes",icon="CHECKMARK")
            continue
        ids = set(info["paint_ids"]) | set(info["mesh_ids"])
        box.label(text=f"{style}    {len(ids)} parts   ·   {len(info['repairs'])} fixes",icon="CHECKMARK")
    changes = opt["styles"][_preview["style"]]
    ratios = sorted({round((v-1)*100,2) for op in changes.get("ops",[]) for v in op.get("scale",[]) if v!=1})
    if ratios:
        box.label(text="Applied scale  " + ", ".join(f"{v:+g}%" for v in ratios[:3]))
    elif "remove" not in changes and changes["repairs"]:
        box.label(text="Shape held   /   Paint only")
    box.prop(p,"details",text="Planner notes",icon="TRIA_DOWN" if p.details else "TRIA_RIGHT",emboss=False)
    if p.details:
        _wrapped(box.column(align=True),opt["reason"],width)
        for message in changes["repairs"][:4]:
            _wrapped(box.column(align=True),message,width)
    box.operator("scenon.accept_variant",icon='CHECKMARK')
    box.operator("scenon.cancel_variants",icon='LOOP_BACK')
    box.operator("wm.path_open",text="Plans and reports",icon='FILE_FOLDER').filepath = _preview["folder"]


def _room_panel(col, p):
    box = col.box()
    box.label(text="01   Generate", icon="IMAGE_DATA")
    box.operator("scenon.drop_room",text="Drop or choose a room photo")
    box.prop(p, "source")
    if p.source and not p.source.lower().endswith(".json"):
        if _icons and "room" in _icons:
            row = box.row()
            row.alignment = 'CENTER'
            row.template_icon(icon_value=_icons["room"].icon_id,scale=6)
        box.prop(p,"panorama")
        box.prop(p,"room_replay",text="Resume" if _resume(p) else "Replay")
        if _resume(p):
            box.label(text="Resume corrections",icon="FILE_REFRESH")
            box.prop(p,"consent",text="Send scene + error to Codex")
        elif p.room_replay:
            box.label(text="Offline   /   Match saved design", icon="FILE_REFRESH")
        else:
            box.prop(p,"consent")
    elif p.source:
        box.label(text="Offline   /   Saved design", icon="FILE_REFRESH")
    box.prop(p,"output")
    box.prop(p,"godot",text="Check route in Godot")
    row = box.row()
    row.scale_y = 1.25
    resume = _resume(p) and not p.source.lower().endswith(".json")
    row.operator("scenon.generate",text="Resume both styles" if resume else "Generate both styles",icon="ADD")


def _review_panel(col):
    data = _session.get("review")
    if not data:
        return
    box = col.box().column(align=True)
    box.label(text="02   Review   /   "+data["mode"].title(), icon="CHECKMARK")
    box.label(text=f"{data['items']} movable   ·   {data['nodes']} objects")
    tris = data["triangles"]
    box.label(text=f"LP {tris['LowPoly']:,}   ·   VX {tris['Voxel']:,} tris")
    box.label(text=f"{data['calls']} calls   ·   {data['tokens']:,} tokens")
    route = f"{data['samples']:,} route samples" if data["samples"] else "Route unchecked"
    box.label(text=f"{data['repairs']} repair calls   ·   {route}")
    if data.get("openings"):
        box.label(text=f"Aligned openings   ·   {data['openings']}", icon="MOD_BOOLEAN")
    if data.get("sheet") == "review.jpg":
        box.operator("scenon.open_review",icon="IMAGE_DATA")


class SCENON_PT_rooms(bpy.types.Panel):
    bl_label = "Scenon Rooms"
    bl_idname = "SCENON_PT_rooms"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Scenon"

    def draw(self, context):
        p = context.window_manager.scenon
        project = _project(context)
        layout = self.layout
        col = layout.column(align=False)
        col.enabled = not busy()
        if project:
            style = context.scene["scenon_style"]
            row = col.row(align=True)
            row.label(text="Low Poly" if style=="LowPoly" else "Voxel", icon='MESH_CUBE')
            row.operator("scenon.switch_style",text="To "+("Voxel" if style=="LowPoly" else "Low Poly"),icon='FILE_REFRESH')
            if not _preview:
                col.prop(p,"setup",text="New room",emboss=False,icon='TRIA_DOWN' if p.setup else 'TRIA_RIGHT')
        if not project or (p.setup and not _preview):
            _room_panel(col, p)
        if project:
            if not _preview and not p.setup:
                _review_panel(col)
                col.label(text="03   Edit", icon="GREASEPENCIL")
            root = local.root_of(context.active_object)
            _agent_panel(col, context, p, root)
            if _preview:
                return
            if p.manual:
                box = col.box()
                box.label(text=root["instance_id"] if root else "Select movable furniture",icon='OBJECT_DATA')
                local_col = box.column(align=True)
                local_col.enabled = bool(root)
                local_col.prop(p,"shape",slider=True)
                local_col.prop(p,"direction")
                row = local_col.row(align=True)
                row.prop(p,"use_tint")
                row.prop(p,"tint",text="")
                local_col.prop(p,"strength",slider=True)
                local_col.separator()
                local_col.operator("scenon.regenerate",icon='MOD_BUILD')
            col.operator("scenon.detect",icon='VIEWZOOM')
            if _changes is not None:
                report = col.box()
                report.label(text=f"Last check   /   {len(_changes)} changed",icon='CHECKMARK')
                for key,tags in list(_changes.items())[:6]:
                    report.label(text=key+"   ·   "+" + ".join(tags))
                if len(_changes)>6:
                    report.label(text=f"+ {len(_changes)-6} more in export")
            box = col.box()
            box.label(text="04   Export", icon="EXPORT")
            if not p.setup:
                box.prop(p,"output")
            row = box.row(align=True)
            row.label(text="GLB + Blend")
            row.prop(p,"fbx")
            row.prop(p,"godot")
            row = box.row()
            row.scale_y = 1.3
            row.operator("scenon.publish",icon='EXPORT')
        state = layout.column(align=True)
        state.alert = _message.startswith("Error:")
        for line in textwrap.wrap(_message, max(24,int(context.region.width/(8*context.preferences.system.ui_scale))))[:6]:
            state.label(text=line,icon='TIME' if busy() else 'INFO')
        if _last and _last.is_dir():
            row = layout.row(align=True)
            row.operator("wm.path_open",text="Show folder",icon='FILE_FOLDER').filepath = str(_last)
            if project != _last:
                row.operator("scenon.open_result",icon='FILE_BLEND')
            elif _original:
                row.operator("scenon.open_original",icon='FILE_BLEND')
            if bpy.data.is_dirty and (project != _last or _original):
                layout.label(text="Save before opening a revision")
        if project:
            row = layout.row(align=True)
            if _session.get("folder"):
                row.operator("wm.path_open",text="Working copies",icon="FILE_BACKUP").filepath = str(_session["folder"])
            row.operator("scenon.recover",icon="FILE_REFRESH")


_classes = (SCENON_Preferences, SCENON_Settings, SCENON_OT_apply, SCENON_OT_generate,
            SCENON_OT_drop_room, SCENON_FH_room, SCENON_OT_review, SCENON_OT_close_review, SCENON_OT_original, SCENON_OT_recover,
            SCENON_OT_drop_reference, SCENON_FH_reference, SCENON_OT_clear_reference,
            SCENON_OT_regenerate, SCENON_OT_detect, SCENON_OT_publish, SCENON_OT_switch,
            SCENON_OT_open, SCENON_OT_propose, SCENON_OT_variant, SCENON_OT_accept, SCENON_OT_revert, SCENON_PT_rooms)


@persistent
def _watch(scene, graph):
    if _task and "tracked" in _task and "result" not in _task:
        for event in graph.updates:
            if ((event.is_updated_geometry or event.is_updated_transform or event.is_updated_shading)
                    and (event.id.original.as_pointer() in _task["tracked"] or (_task["action"]=="propose" and isinstance(event.id.original,(bpy.types.Object,bpy.types.Mesh,bpy.types.Material))))):
                _task["edited"] = True
                break


def register():
    global _icons
    if not bpy.app.background:
        _icons = bpy.utils.previews.new()
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.scenon = PointerProperty(type=SCENON_Settings)
    bpy.types.IMAGE_HT_header.prepend(_review_header)
    bpy.app.handlers.load_post.append(_loaded)
    bpy.app.handlers.depsgraph_update_post.append(_watch)
    # Blender restricts access to context while enabling from Preferences.
    if getattr(bpy.context, "scene", None) is None:
        bpy.app.timers.register(_ready)
    else:
        _loaded(None)


def _ready():
    _loaded(None)


def unregister():
    global _icons
    if _icons is not None:
        bpy.utils.previews.remove(_icons)
        _icons = None
    if bpy.app.timers.is_registered(_ready):
        bpy.app.timers.unregister(_ready)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _loaded in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_loaded)
    bpy.app.handlers.depsgraph_update_post.remove(_watch)
    bpy.types.IMAGE_HT_header.remove(_review_header)
    del bpy.types.WindowManager.scenon
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
