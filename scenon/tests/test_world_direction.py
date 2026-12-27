"""Art direction must preserve placement and support deterministic offline builds."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from scenon.world import author, direction, job
from scenon.tests.test_world_job import design


def profile():
    return dict(form="square", roughness=.72, detail=.68, energy=.9, contrast=1.1,
                palette=["#123456","#456789","#162030","#993322","#fed713","#fafaff"],
                key="#ffeedd", fill="#bacefa", glow="#abcdee", rationale="Reference.",
                tile=[[0,25,100,75,8,0],[25,75,75,25,3,1]])


class DirectionTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/"design.json"
        self.art=self.root/"art.jpg"
        Image.new('RGB',(60,80),'orange').save(self.art)
        job.write(self.source,design())

    def test_one_image_and_two_offline_paths(self):
        def call(prompt,images,model,usage):
            self.assertEqual(len(images),1)
            self.assertNotIn("Cube",prompt)
            self.assertTrue(images[0].exists())
            usage.append(dict(input_tokens=100,output_tokens=30))
            return json.dumps(profile())
        first=self.root/"first"
        with patch.object(author,"request",side_effect=call) as provider, patch.object(job,"build_engine",return_value={}):
            result=job.generate(self.source,first,Path("godot"),art_direction=self.art)
            self.assertEqual(result["total_tokens"],130)
            self.assertEqual(job.read(first/"design.json"),design())
            self.assertEqual(job.read(first/"direction.json"),profile())
            for name,src,art in (("reapply",self.source,first/"direction.json"),
                                 ("rebuild",first/"effective",None)):
                out=self.root/name
                replay=job.generate(src,out,Path("godot"),art_direction=art)
                self.assertEqual(replay["total_tokens"],0)
                for field in ("room", "rig", "guide", "items"):
                    file=f'effective/{field}.json'
                    self.assertEqual(job.read(out/file),job.read(first/file))
            job.generate(self.source,self.root/"off",Path("godot"),art_direction=self.art,strength=0)
            self.assertEqual(job.read(self.root/"off/effective/room.json"),design()["room"])
            self.assertEqual(provider.call_count,1)

    def test_validate_before_sending(self):
        with patch.object(author,"request") as provider:
            for src,kw in ((self.art,{}),(self.source,dict(reference=self.art))):
                with self.assertRaises(ValueError):
                    job.generate(src,self.root/"bad",Path("godot"),art_direction=self.art,**kw)
            provider.assert_not_called()

    def test_no_untrusted_paths_or_invalid_tile(self):
        for change in [dict(path="x"),dict(tile=[[0,0,1,1,-3,1]]),dict(tile=[[0,0,1,1,2,1]]*25),
                       dict(tile=[[0,10,90,10,11,2]]),dict(energy=float("inf")),dict(form="other")]:
            with self.assertRaises(ValueError):direction.checked(dict(profile(),**change))

    def test_broad_paint_and_seam(self):
        doc=design()
        doc["room"]["assets"]["Wall"]=dict(parts=[dict(op="box",size=[4,3,.2],color="#fee113")])
        doc["room"]["instances"].append(dict(id="Rear",asset="Wall",at=[0,1.5,-2]))
        result,report=direction.direct(doc,profile(),1)
        self.assertIn("Wall",report["appearance"]["broad_surfaces"])
        self.assertEqual(doc["room"]["instances"],result["room"]["instances"])
        settings=dict(result["rig"]["ornament"],tile=[[0,50,0,50,12,1]])
        direction.textures(settings,self.root)
        with Image.open(self.root/'inlay.png') as stamp:
            self.assertGreater(stamp.getpixel((0,128))[0],200)
            self.assertGreater(stamp.getpixel((255,128))[0],200)
