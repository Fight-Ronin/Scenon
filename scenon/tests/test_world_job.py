"""Contract tests. No network, provider credentials or GPU required."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from scenon.world import author, job
from scenon.world.validation import validate

def design():
    return dict(room=dict(assets={
        "Cube":dict(pitch=.08,parts=[dict(op="box",at=[0,.5,0],size=[1,1,1],color='#fee113')])},
        instances=[dict(id="One",asset="Cube")]), rig=dict(lights=[]),
        items=["One"],guide=[[0,0,1,2,0,.5,0,60],[20,0,1,2,0,.5,0,60]])


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)
        self.source=self.p/"p.png"
        Image.new("RGB",(400,200),"#00ceff").save(self.source)

    def test_visual_and_rebuild(self):
        def infer(prompt,images,model,usage):
            self.assertEqual(len(images),2)
            with Image.open(images[0]) as img:self.assertEqual(img.size,(1700,1440))
            usage.append(dict(input_tokens=120,output_tokens=40))
            return json.dumps(design())
        with patch.object(author,"request",side_effect=infer) as calls, patch.object(job,"build_engine",return_value={}):
            out=self.p/"out"
            first=job.generate(self.source,out,Path("godot"),panorama=True,reference=self.source)
            self.assertEqual(first["total_tokens"],160)
            self.assertEqual(job.read(out/"design.json"),design())
            self.assertNotEqual(job.read(out/"effective/room.json"),design()["room"])
            for src in [out/"effective",out/"design.json"]:
                result=job.generate(src,self.p/src.name,Path("godot"))
                self.assertEqual(result["total_tokens"],0)
                self.assertEqual(result["geometry"],first["geometry"])
            self.assertEqual(calls.call_count,1)
            with self.assertRaises(FileExistsError):job.generate(self.source,out,Path("godot"))

    def test_correction(self):
        d=design()
        d["room"]["assets"]["Cube"]["pitch"]=0
        answers=[json.dumps(d),'[[["room","assets","Cube","pitch"],0.08]]']
        with patch.object(author,"request",side_effect=answers), patch.object(job,"build_engine",return_value={}):
            out=self.p/"out"
            result=job.generate(self.source,out,Path("godot"))
            self.assertEqual(job.read(out/"design.json"),design())
            self.assertEqual(len(result["repairs"]),1)

    def test_invalid_design_not_published(self):
        d=design()
        d["room"]["assets"]["Cube"]["surface"]={"transform":[]}
        with self.assertRaises(ValueError):validate(d)
        with patch.object(author,"request",return_value=json.dumps(d)):
            with self.assertRaises(ValueError):
                job.generate(self.source,self.p/"out",Path("godot"),repairs=0)
        self.assertFalse((self.p/"out").exists())
        self.assertEqual(len(list(self.p.glob(".world-*/failed.json"))),1)

    def test_contact(self):
        d=design()
        d['room']['instances'].append(dict(id='Two',asset='Cube',at=[.6,.1,.2]))
        d['items'].append('Two')
        job.write(self.p/'design.json',d)
        with self.assertRaisesRegex(ValueError,'intersect'):
            job.generate(self.p/'design.json',self.p/'out',Path('godot'))

    def test_bad_evidence(self):
        with self.assertRaises(ValueError):job.parse('{"x":1,"x":2}')
        Image.new("RGB",(500,400)).save(self.source)
        with self.assertRaisesRegex(ValueError,"2:1"):
            author.evidence(self.source,self.p/"test.jpg",True)

    def test_hidden_solid_and_clear_void(self):
        import trimesh as tm
        from scenon.world.validation import intersects
        outside = tm.creation.box([3, 3, 3])
        cavity = tm.creation.box([2, 2, 2])
        small = tm.creation.box([.2, .2, .2])
        self.assertTrue(intersects(outside, small))
        self.assertTrue(intersects(small, outside))
        cavity.invert()
        hollow = tm.util.concatenate([outside, cavity])
        self.assertFalse(intersects(hollow, small))
        remote = small.copy().apply_translation([5, 0, 0])
        self.assertTrue(intersects(tm.util.concatenate([remote, small]), outside))

    def test_correction_cannot_hide_a_problem(self):
        bad = design()
        bad["room"]["instances"].append(dict(id="Two",asset="Cube",at=[.6,.1,.2]))
        bad["items"].append("Two")
        with patch.object(author,"request",side_effect=[json.dumps(bad),'[[["items"],["One"]]]']):
            with self.assertRaisesRegex(ValueError,"movable transforms"):
                job.generate(self.source,self.p/"bad",Path("godot"))
        with patch.object(author,"request",return_value='[[["room","assets","Cube","surface"],{"collision":false}]]'):
            with self.assertRaisesRegex(ValueError, "camera route"):
                job.repair(bad,ValueError("Camera route violations"),None,[])
        with patch.object(author,"request",return_value='[[["room","instances",1,"at"],[2,0,0]]]'):
            job.repair(bad,job.Intersection('Voxel',[('One','Two')]),None,[])
        self.assertEqual(bad['room']['instances'][1]['at'],[2,0,0])

    def test_invalid_reference_rejected_before_inference(self):
        path=self.p/'blank.png'
        Image.new("RGBA",(20,20),(0,0,0,0)).save(path)
        with patch.object(author,"request") as mock, self.assertRaisesRegex(ValueError,"visible"):
            job.generate(self.source,self.p/"bad",Path("godot"),reference=path)
        mock.assert_not_called()

    def test_bad_node_name_and_vertical_guide(self):
        from scenon.world.engine import _cameras
        spec=design()
        spec["room"]["instances"][0]["id"]="world"
        with self.assertRaisesRegex(ValueError,"reserved"):
            validate(spec)
        p=self.p/"guide.json"
        job.write(p,[[t,0,1,0,0,0,0,60] for t in (0,20)])
        with self.assertRaisesRegex(ValueError,"camera target"):
            _cameras(p)
