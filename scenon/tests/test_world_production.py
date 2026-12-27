"""Contracts for native photo jobs and safe offline replay."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from scenon.core.json_io import read, write
from scenon.tests.test_world_job import design
from scenon.world import author, job, workspace, world
from scenon.world.blender import addon, roundtrip
from scenon.world.studio import review


class Production(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "photo.png"
        self.source = self.root / "design.json"
        self.output = self.root / "output"
        Image.new("RGB", (320, 160), "#6590ac").save(self.image)
        author.evidence(self.image, self.root / "evidence.jpg", panorama=True)
        write(self.source, design())

    def test_live_room_requires_consent(self):
        with patch.object(author, "request", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Confirm"):
                addon.run(dict(action="generate", source=str(self.image), output=str(self.output),
                               blender=str(self.image)), self.root)
        self.assertFalse(self.output.exists())

    def test_replay_never_calls_provider(self):
        with patch.object(author, "request", side_effect=AssertionError):
            result = job.generate(self.image, self.output, None, replay=self.source, panorama=True)
            self.assertEqual(result["input_kind"], "replay")
            self.assertEqual(result["usage"], [])
            self.assertEqual(read(self.output / "design.json"), design())
            for name in ("wrong_mode", "wrong_photo", "invalid_saved_design"):
                with self.subTest(name=name):
                    if name == "wrong_photo":
                        Image.new("RGB", (320, 160), "yellow").save(self.image)
                    if name == "invalid_saved_design":
                        author.evidence(self.image, self.root / "evidence.jpg", panorama=True)
                        write(self.source, dict(design(), items=[]))
                    with self.assertRaises(ValueError):
                        job.generate(self.image, self.root / name, None, replay=self.source,
                                     panorama=name != "wrong_mode")
                    self.assertFalse((self.root / name).exists())

    def test_review_is_atomic(self):
        def native(folder, blender):
            for style in world.STYLES:
                base = folder / style / "baseline"
                base.mkdir()
                write(base / "scene.json", dict(scene_id="test"))
            return {}

        with patch.object(workspace, "export_rooms", side_effect=native):
            with patch.object(review, "make", side_effect=RuntimeError("no GPU")):
                with self.assertRaisesRegex(RuntimeError, "no GPU"):
                    job.generate(self.source, self.output, None, blender="test", review=True)
                self.assertFalse(self.output.exists())
            with patch.object(review, "make", side_effect=lambda p, _: Image.new("RGB", (4, 4)).save(p/"review.jpg")):
                result = job.generate(self.source, self.output, None, blender="test", review=True)
            report = read(self.output / "review.json")
            self.assertEqual(result["review"], report)
            self.assertEqual(report["items"], 1)
            self.assertEqual(report["samples"], 0)
            self.assertIsNone(report["parent"])

    def test_resume_uses_only_named_affected_transform_and_keeps_usage(self):
        doc = design()
        doc["items"].append("Two")
        doc["room"]["instances"].append(dict(id="Two",asset="Cube",at=[.5,0,0]))
        write(self.root / "reply.txt", doc)
        failure = self.root / "failed.json"
        write(failure, dict(error="bad index", repairs=["overlap"],
                            usage=[dict(input_tokens=8,output_tokens=7)]))
        def correction(prompt, images, model, usage):
            self.assertIn("Allowed IDs",prompt)
            self.assertEqual(images, [])
            usage.append(dict(input_tokens=3, output_tokens=4))
            return json.dumps([[["room","instances","Two","at"], [2,0,0]]])
        with patch.object(author,"request",side_effect=correction) as calls:
            with self.assertRaisesRegex(ValueError,"Confirm"):
                addon.run(dict(action="generate",source=str(self.image),resume=str(failure),
                               blender=str(self.image),output=str(self.output)), self.root)
            result=job.generate(self.image,self.output,None,panorama=True,resume=failure)
            calls.assert_called_once()
            self.assertEqual(result["total_tokens"],22)
            self.assertEqual(result["resumed"]["previous_calls"],1)
            self.assertEqual(read(self.output/"design.json")["room"]["instances"][1]["at"], [2,0,0])

    def test_collision_for_fresh_furniture(self):
        for resized in (False, True):
            doc = design()
            asset = doc["room"]["assets"]["Cube"]
            parts = world.parts(asset, None, False)
            name, mesh, color = parts[0]
            mesh.vertices[:, 0] *= 1.5 if resized else 1
            edit = dict(LowPoly=roundtrip.pack([(name,mesh,"#11af55")]))
            if resized:
                edit["resized"] = True
            workspace._apply(doc, {"One":edit})
            new, = doc["room"]["assets"].values()
            pieces, collision = world._parts_and_collision(new, None, False)
            self.assertEqual(pieces[0][-1], "#11af55")
            self.assertEqual(collision is None, resized)
            self.assertAlmostEqual(pieces[0][1].extents[0], 1.5 if resized else 1)
            if not resized:
                np.testing.assert_array_equal(collision.triangles, world.solid(asset, None, False).triangles)


class OpeningAlignment(TestCase):
    def example(self):
        def profile(r, depth):
            return dict(op="extrude", points=[[-r,-r],[r,-r],[r,r],[-r,r]], depth=depth)
        hole = dict(profile(1, .6), at=[0,0,-.3])
        host = dict(op="box", size=[6,5,.2], at=[.8,0,0], cut=[hole], color="#acbdcd")
        rim = dict(profile(1.04,.4), cut=[dict(profile(.96,.6),at=[0,0,-.1])],
                   at=[0,0,-.2], color="#112255")
        return dict(items=[], room=dict(
            instances=[dict(id="First",asset="A"),dict(id="Second",asset="B")],
            assets=dict(A=dict(parts=[host]),B=dict(parts=[rim]))))

    def test_translated_vertical_panel_with_inset(self):
        from scenon.world.openings import align_inserts
        doc = self.example()
        self.assertEqual(align_inserts(doc), [dict(host="A",insert="B",offset=[-.8,0.,0.])])
        self.assertEqual(align_inserts(doc), [])
        cut = doc["room"]["assets"]["A"]["parts"][0]["cut"][0]
        self.assertEqual(cut["at"],[-.8,0,-.3])

    def test_leave_ambiguous_or_unmatched_cuts_untouched(self):
        from scenon.world.openings import align_inserts
        for case in ("repeated","movable","different_frame","ambiguous","wrong_size","blind","occupied","artist"):
            doc = self.example()
            room = doc["room"]
            insert = room["assets"]["B"]["parts"][0]
            if case=="repeated":
                room["instances"].append(dict(id="Third", asset="A"))
            elif case=="movable":
                doc["items"].append("Second")
            elif case=="different_frame":
                room["instances"][1]["yaw"] = 90
            elif case=="ambiguous":
                room["assets"]["B"]["parts"].append(insert.copy())
            elif case=="wrong_size":
                insert["points"][1][0] = .5
            elif case=="blind":
                room["assets"]["A"]["parts"][0]["cut"][0]["depth"] = .1
            elif case=="artist":
                room["assets"]["A"]["blender"] = {"LowPoly":[]}
            else:
                insert["at"][2] = 1
            original = json.dumps(doc)
            with self.subTest(case=case):
                self.assertEqual(align_inserts(doc), [])
                self.assertEqual(json.dumps(doc),original)
