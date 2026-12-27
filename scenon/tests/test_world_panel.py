"""Blender add-on integration with real operators and the external world compiler."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from scenon.tests.test_world_job import design
from scenon.world.agent_edit import _target
from scenon.world.studio.designer import blender_path


ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(blender_path() and (ROOT/"tools/scenon_blender").exists(), "Requires Blender and add-on source")
class RoomPanel(unittest.TestCase):
    def test_paired_drafts_and_publish(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            doc = design()
            doc["room"]["assets"]["Cube"]["parts"].append(
                dict(op="box", at=[0,1.1,0], size=[.5,.2,.5],color="#aaaaaa"))
            (dest/"design.json").write_text(json.dumps(doc))
            photo = dest/"guide.png"
            Image.new("RGB",(40,30),"#dab16a").save(photo)
            _, ref = _target(dict(target_image=photo,remodel=True,replay=True),dest)
            (dest/"reference.json").write_text(json.dumps(ref))
            script = dest/"exercise.py"
            script.write_text("""
import bpy, json, numpy as np, sys
from pathlib import Path
sys.path.insert(0,sys.argv[-1])
import scenon_blender as addon
folder=Path(__file__).parent
addon.register()
def run(op):
    assert 'FINISHED' in getattr(bpy.ops.scenon,op)(),addon.status()
    assert not addon.status().startswith("Error"),addon.status()
p=bpy.context.window_manager.scenon
p.source=str(folder/"design.json")
p.output=str(folder)
p.fbx=False
run("generate")
base=addon._last
c=bpy.context
c.view_layer.objects.active=c.scene.objects["One"].children[0]
catalogs={}
for style in ("LowPoly","Voxel"):
    baseline=base/style/"baseline"
    row=json.loads((baseline/"scene.json").read_text())["objects"][0]
    with np.load(baseline/row["file"]) as data:
        catalogs[style]=[dict(id=i,name=str(n),color=str(data["colors"][i]),
                              lo=data[f"v{i}"].astype(float).min(0).round(5).tolist(),
                              hi=data[f"v{i}"].astype(float).max(0).round(5).tolist())
                         for i,n in enumerate(data["names"])]
options=[dict(title=color,reason="Repaint base",styles={
    s:[dict(ids=[0],color=color)] for s in catalogs}) for color in ("#233445","#227766")]
p.brief="Change the base color"
p.plan_file=str(folder/"plan.json")
Path(p.plan_file).write_text(json.dumps(dict(uid="One",text=p.brief,catalogs=catalogs,
    plan=dict(preferred=1,candidates=options))))
run("propose")
assert addon._preview["replay"] and addon._preview["index"]==1
run("switch_style")
assert c.scene.name=="Voxel"
run("preview_variant")
assert addon._preview["index"]==0
run("cancel_variants")
assert c.scene.name=="LowPoly"
run("detect")
assert addon._changes=={},addon._changes
c.view_layer.objects.active=c.scene.objects["One"].children[0]
p.remodel=True
p.brief="Replace the upper block with two cushions"
options=[dict(title=shape,reason="Split top",groups=[dict(
    remove={s:[1] for s in catalogs},
    add=[[name,shape,"#c89532",x,0,0,x+.5,1,1] for name,x in (("Left",0),("Right",.5))]
)]) for shape in ("rounded","arch")]
Path(p.plan_file).write_text(json.dumps(dict(remodel=True,uid="One",text=p.brief,catalogs=catalogs,
    plan=dict(preferred=0,candidates=options))))
run("propose")
for style in ("LowPoly","Voxel"):
    assert c.scene.name==style
    assert len(c.scene.objects["One"].children)==3
    if style=="LowPoly":
        run("switch_style")
run("cancel_variants")
assert len(c.scene.objects["One"].children)==2
run("detect")
assert addon._changes=={},addon._changes
c.view_layer.objects.active=c.scene.objects["One"].children[0]
p.brief=""
assert 'FINISHED' in bpy.ops.scenon.drop_reference(filepath=str(folder/"guide.png"))
assert p.target_image and not p.send_image
p.send_image=True
p.brief="New instructions"
assert not p.send_image
p.brief=""
options=[dict(title=shape,reason="Rebuild",groups=[
    dict(remove="all",add=[["Body",shape,"#dab16a",0,0,0,1,1,1]])
]) for shape in ("arch","rounded")]
ref=json.loads((folder/"reference.json").read_text())
Path(p.plan_file).write_text(json.dumps(dict(remodel=True,uid="One",text="",catalogs=catalogs,
    reference=ref,plan=dict(preferred=0,candidates=options))))
run("propose")
assert addon._preview["replay"] and len(c.scene.objects["One"].children)==1
run("switch_style")
assert c.scene.name=="Voxel" and len(c.scene.objects["One"].children)==1
run("cancel_variants")
run("detect")
assert addon._changes=={},addon._changes
run("clear_reference")
assert not p.target_image
root=c.scene.objects["One"]
c.view_layer.objects.active=root.children[0]
run("regenerate")
run("switch_style")
assert c.scene.name=="Voxel"
run("switch_style")
assert c.scene.name=="LowPoly"
run("detect")
assert addon._changes=={"One":["Mesh","Paint"]},addon._changes
run("publish")
new=addon._last
assert base!=new and not (new/"Godot").exists()
for style in ("LowPoly","Voxel"):
    name=Path(style)/"Room.glb"
    assert ((base/name).read_bytes()==(new/name).read_bytes()) == (style=="Voxel")
addon.unregister()
print("ROOM PANEL PASS")
""")
            proc = subprocess.run([blender_path(),"-b","--factory-startup","--disable-autoexec",
                                   "--python-exit-code","1","--python",script,"--",ROOT/"tools"],
                                  env=dict(os.environ, SCENON_PYTHON=sys.executable), timeout=180,
                                  capture_output=True,text=True)
            self.assertEqual(proc.returncode,0,proc.stdout[-3000:]+proc.stderr[-1000:])
            self.assertIn("ROOM PANEL PASS",proc.stdout)
