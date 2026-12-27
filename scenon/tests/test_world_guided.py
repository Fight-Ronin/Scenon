"""Image-guided authoring boundaries. No model or remote file access."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
import trimesh as tm

from scenon.world import agent_edit, remodel, world
from scenon.world.blender import edit_plan


class GuidedEditing(TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.path=self.base/"example.png"
        self.req=dict(target_image=self.path,remodel=True,send_image=True,consent=True)
        self.parts=[("Seat",tm.creation.box(),"#804002")]
        self.cats={s:agent_edit.catalog(self.parts) for s in world.STYLES}

    def test_consent_is_separate_and_required_before_loading(self):
        for field in ("consent","send_image","remodel"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                agent_edit._target({**self.req,field:False}, self.base)

    def test_visible_pixels_only(self):
        frame=Image.new("RGBA",(1800,900),(40,120,100,255))
        frame.paste((0,0,0,0),(0,0,150,150))
        exif=Image.Exif()
        exif[274]=6
        exif[315]="private"
        frame.save(self.path,exif=exif)
        target, ref=agent_edit._target(self.req,self.base)
        with Image.open(target) as sent:
            self.assertEqual(sent.size,(720,1440))
            self.assertFalse(sent.getexif())
            self.assertEqual(sent.getpixel((719,0)),(255,255,255))
        self.assertEqual(agent_edit._target(dict(self.req,replay="offline",send_image=False), self.base)[1],ref)
        Image.new("RGBA",(16,16),(0,0,0,0)).save(self.path)
        with self.assertRaisesRegex(ValueError,"Empty"):
            agent_edit._target(self.req,self.base)

    def test_replay_does_not_send_a_changed_target(self):
        Image.new("RGB",(10,10),"blue").save(self.path)
        _,ref=agent_edit._target(self.req,self.base)
        saved=self.base/"plan.json"
        saved.write_text(json.dumps(dict(reference=ref)))
        Image.new("RGB",(10,10),"red").save(self.path)
        with patch.object(agent_edit,"_read_sources",return_value=({},{})), patch.object(edit_plan.author,"request") as send:
            with self.assertRaisesRegex(ValueError,"same target"):
                agent_edit.propose(dict(self.req,replay=saved,uid="Chair",text=""),self.base)
            send.assert_not_called()

    def test_both_attempts_grounded(self):
        prompt=remodel.prompt("",self.cats,image=True)
        with patch.object(edit_plan.author,"request",side_effect=["INVALID",'{"ok":1}']) as send:
            self.assertEqual(edit_plan.request_plan(prompt,lambda x:x,[],images=[self.path]),dict(ok=1))
            self.assertEqual([r.args[1] for r in send.call_args_list],[[self.path],[self.path]])

    def test_full_rebuild_needs_image_and_connected_body(self):
        def choice(shape):
            return dict(title=shape,reason="from reference",groups=[
                dict(remove="all",add=[["pad",shape,"#abcd01",0,0,0,1,1,1]])])
        plan=dict(preferred=0,candidates=[choice("box"),choice("rounded")])
        with self.assertRaises(ValueError):
            remodel.validate(plan,self.cats)
        remodel.validate(plan,self.cats,image=True)
        groups=plan["candidates"][0]["groups"]
        groups[0]["add"][0][-3]=.3
        groups[0]["add"].append(["post","box","#ffeeaa",.7,0,0,1,1,1])
        with self.assertRaisesRegex(ValueError,"float"):
            remodel.assemble(self.parts,groups,"Voxel")
