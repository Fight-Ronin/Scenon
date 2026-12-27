"""Independent designer controls and replay of the effective design."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scenon.tests.test_world_direction import profile
from scenon.tests.test_world_job import design
from scenon.world import direction, engine, job
from scenon.world.mixer import apply_local, mix
from scenon.world.validation import validate


def scene():
    doc = design()
    doc["rig"]["lights"] = [["Key", [0, 3, 1], "#ffffff", 4, 6, True, .2]]
    doc["room"]["assets"]["Cube"]["surface"] = {"emission": "#884422"}
    doc["room"]["assets"]["Wall"] = dict(parts=[dict(op="box", size=[4, 3, .2], color="#eeeeee")])
    doc["room"]["instances"].extend([
        dict(id="Two", asset="Cube", at=[2, 0, 0], yaw=18),
        dict(id="Rear", asset="Wall", at=[0, 1.5, -2]),
        dict(id="Side", asset="Wall", at=[-2, 1.5, 0], yaw=90),
    ])
    doc["items"].append("Two")
    return doc


def asset(doc, uid):
    room = doc["room"]
    key = next(n["asset"] for n in room["instances"] if n["id"] == uid)
    return room["assets"][key]


class MixerTests(unittest.TestCase):
    def test_local_split_from_source_preserves_every_unselected_node(self):
        doc = scene()
        base = mix(doc, profile(), .8, .7, .4, [])
        art = dict(profile(), form="round", tile=[[0, 10, 100, 90, 5, 0]], glow="#beefed")
        layer = dict(ids=["One", "Rear"], profile=art, geometry=1., material=.9)
        expected = mix(doc, art, 1., .9, 0, [])
        result = apply_local(doc, base, [layer])
        for old, new in zip(base["room"]["instances"], result["room"]["instances"], strict=True):
            uid = old["id"]
            if uid in layer["ids"]:
                self.assertEqual(asset(result, uid), asset(expected, uid))
                self.assertEqual(old, dict(new, asset=old["asset"]))
            else:
                self.assertEqual(old, new)
                self.assertEqual(asset(result, uid), asset(base, uid))
        self.assertEqual(result["guide"], base["guide"])
        self.assertEqual(result["items"], base["items"])
        self.assertEqual(result["rig"], dict(base["rig"], local_ornaments={
            "Rear": dict(tile=art["tile"], strength=.9, tint=art["glow"])
        }))
        result["rig"]["local_ornaments"]["Rear"]["tile"].clear()
        asset(result, "Two")["parts"].clear()
        self.assertTrue(art["tile"])
        self.assertEqual(base, mix(scene(), profile(), .8, .7, .4, []))
        self.assertEqual(doc, scene())

    def test_disjoint_layers_shared_prototypes_and_reset(self):
        doc = scene()
        base = mix(doc, profile(), .8, .7, .4, ["Side"])
        reset = dict(ids=["Rear", "One"], profile=profile(), geometry=0, material=0)
        shape = dict(ids=["Two"], profile=profile(), geometry=1, material=0)
        result = apply_local(doc, base, [reset, shape])
        self.assertEqual(result, apply_local(doc, base, [shape, reset]))
        self.assertEqual(result["rig"], dict(base["rig"], local_ornaments={"Rear": None}))
        self.assertEqual(asset(result, "Two"), asset(mix(doc, profile(), 1, 0, 0, []), "Two"))
        for uid in ["One", "Rear", "Side"]:
            self.assertEqual(asset(result, uid), asset(doc, uid))
        self.assertEqual(set(result["room"]["assets"]), {n["asset"] for n in result["room"]["instances"]})
        self.assertEqual(apply_local(doc, base, []), base)
        self.assertEqual(apply_local(doc, doc, [reset]), doc)

    def test_local_patterns_shared_masks_and_dual_style_replay(self):
        doc = scene()
        layer = dict(ids=["Rear", "Side"], profile=profile(), geometry=0, material=.6)
        result = apply_local(doc, doc, [layer])
        self.assertEqual(len(result["room"]["assets"]), 2)
        self.assertNotIn("ornament", result["rig"])
        with TemporaryDirectory() as tmp, patch.object(job, "build_engine", return_value={}):
            root = Path(tmp)
            job.write(root/"design.json", result)
            job.generate(root/"design.json", root/"first", Path("godot"))
            replay = job.generate(root/"first/effective", root/"second", Path("godot"))
            self.assertEqual(replay["total_tokens"], 0)
            self.assertEqual(job.read(root/"second/design.json"), result)
            for style in ("LowPoly", "Voxel"):
                manifest = job.read(root/"second"/style/"manifest.json")
                self.assertEqual(manifest["Rear"]["asset"], manifest["Side"]["asset"])
            engine._patterns(job.read(root/"second/effective/rig.json"), root)
            self.assertEqual(job.read(root/"local_masks.json"), {"Rear": "_0", "Side": "_0"})
            for name in ("paint_0.png", "inlay_0.png"):
                self.assertTrue((root/name).is_file())

    def test_imported_local_pattern_survives_lock_and_material_reset(self):
        doc = scene()
        style = dict(profile(), roughness=0, glow="#123456")
        layer = dict(ids=["Rear", "Side"], profile=style, geometry=0, material=1)
        source = apply_local(doc, doc, [layer])
        base = mix(source, profile(), 0, .7, .6, ["Side"])
        self.assertEqual(base["rig"]["local_ornaments"], {"Side": source["rig"]["local_ornaments"]["Side"]})
        reset = apply_local(source, base, [dict(layer, ids=["Rear"], material=0)])
        self.assertEqual(reset["rig"]["local_ornaments"], source["rig"]["local_ornaments"])
        self.assertEqual(asset(reset, "Rear"), asset(source, "Rear"))

    def test_invalid_local_layers_and_ornaments(self):
        doc = scene()
        layer = dict(ids=["One"], profile=profile(), geometry=.5, material=1)
        for change in (dict(ids=[]), dict(ids=["One", "One"]), dict(ids=["Missing"]),
                       dict(ids=[[]]), dict(ids="One"), dict(lighting=1), dict(profile={}),
                       dict(geometry=False), dict(material=float("nan")), dict(geometry=1.1)):
            with self.assertRaises(ValueError):
                apply_local(doc, doc, [dict(layer, **change)])
        for layers in (None, {}, [None], [layer, layer]):
            with self.assertRaises(ValueError):
                apply_local(doc, doc, layers)
        pattern = dict(tile=profile()["tile"], strength=.6, tint="#abcdef")
        for local in ([], {"Missing": None}, {"One": pattern}, {"Side": {}},
                      {"Rear": dict(pattern, tile=[])}, {"Rear": dict(pattern, strength=True)},
                      {"Rear": dict(pattern, tint="red")}, {"Rear": dict(pattern, path="x")}):
            with self.assertRaises(ValueError):
                validate(dict(doc, rig=dict(doc["rig"], local_ornaments=local)))

    def test_endpoints_and_no_aliasing(self):
        doc, style = scene(), profile()
        self.assertEqual(mix(doc, style, 0, 0, 0, ["One"]), doc)
        for amount in (.35, 1):
            result = mix(doc, style, amount, amount, amount, [])
            self.assertEqual(result, direction.direct(doc, style, amount)[0])
            result["rig"]["ornament"]["tile"].clear()
            result["guide"].clear()
            asset(result, "One")["parts"].clear()
        self.assertEqual(doc, scene())
        self.assertEqual(style, profile())

    def test_channels(self):
        doc, style = scene(), profile()
        geometry = mix(doc, style, .8, 0, 0, [])
        self.assertEqual(geometry["rig"], doc["rig"])
        cube = asset(geometry, "One")
        self.assertEqual(cube["parts"][0]["op"], "loft")
        self.assertEqual(cube["surface"], asset(doc, "One")["surface"])
        self.assertEqual(cube["parts"][0]["color"], asset(doc, "One")["parts"][0]["color"])
        material = mix(doc, style, 0, .6, 0, [])
        self.assertEqual(asset(material, "One")["parts"][0]["op"], "box")
        self.assertNotEqual(asset(material, "One")["surface"]["emission"], "#884422")
        self.assertEqual(material["rig"]["lights"], doc["rig"]["lights"])
        self.assertEqual(material["rig"]["ambient"]["strength"], 0)
        self.assertEqual(material["rig"]["ornament"]["strength"], .6)
        lighting = mix(doc, style, 0, 0, .2, ["One"])
        self.assertEqual(lighting["room"], doc["room"])
        self.assertNotIn("ornament", lighting["rig"])
        self.assertNotEqual(lighting["rig"]["lights"], doc["rig"]["lights"])
        self.assertEqual(lighting["rig"]["ambient"], {"strength": .2, "fill": style["fill"]})
        combined = mix(doc, style, .8, .6, .2, [])
        self.assertEqual(combined["rig"], dict(lighting["rig"], ornament=material["rig"]["ornament"]))
        self.assertEqual(asset(combined, "One")["surface"], asset(material, "One")["surface"])
        self.assertEqual(asset(combined, "One")["parts"][0]["rings"], cube["parts"][0]["rings"])

    def test_shared_prototypes_and_static_locks(self):
        doc, style = scene(), profile()
        both = mix(doc, style, 1, 1, 1, [])
        locked = mix(doc, style, 1, 1, 1, ["Two", "Rear"])
        self.assertEqual(locked["rig"]["ornament"]["exclude"], ["Rear", "Two"])
        self.assertEqual(locked["rig"]["lights"], both["rig"]["lights"])
        for uid in ("Two", "Rear"):
            self.assertEqual(asset(locked, uid), asset(doc, uid))
        for uid in ("One", "Side"):
            self.assertEqual(asset(locked, uid), asset(both, uid))
            self.assertNotEqual(asset(locked, uid), asset(doc, uid))
        for a, b in zip(doc["room"]["instances"], locked["room"]["instances"], strict=True):
            self.assertEqual(a, dict(b, asset=a["asset"]))
        self.assertEqual(locked["items"], doc["items"])
        self.assertEqual(locked["guide"], doc["guide"])
        all_ids = [n["id"] for n in doc["room"]["instances"]]
        self.assertEqual(mix(doc, style, 1, 1, 1, all_ids)["room"], doc["room"])

    def test_split_precedes_form_and_avoids_case_collisions(self):
        doc = scene()
        doc["items"].remove("Two")
        doc["room"]["assets"]["CUBE_LOCKED1"] = doc["room"]["assets"].pop("Wall")
        for n in doc["room"]["instances"]:
            if n["asset"] == "Wall":
                n["asset"] = "CUBE_LOCKED1"
        result = mix(doc, profile(), 1, 0, 0, ["Two"])
        self.assertEqual(asset(result, "One")["parts"][0]["op"], "loft")
        self.assertEqual(asset(result, "Two"), asset(doc, "Two"))
        self.assertEqual(len({k.lower() for k in result["room"]["assets"]}), 3)

    def test_reusing_a_pattern_does_not_leak_into_locks_or_lighting(self):
        doc = direction.direct(scene(), profile(), .7)[0]
        geometry = mix(doc, profile(), 1, 0, 0, ["Side"])
        self.assertEqual(geometry["room"]["instances"], doc["room"]["instances"])
        self.assertEqual(geometry["rig"]["ornament"]["exclude"], ["Side"])
        material = mix(doc, dict(profile(), fill="#101010"), 0, .3, 0, ["Rear"])
        self.assertEqual(material["rig"]["ambient"], dict(fill=profile()["fill"], strength=.7))
        self.assertEqual(material["rig"]["ornament"]["strength"], .3)
        self.assertEqual(mix(material, profile(), 0, 0, 0, ["Side"]), material)

    def test_offline_rebuild(self):
        result = mix(scene(), profile(), .8, .6, .2, ["One", "Rear"])
        with TemporaryDirectory() as tmp, patch.object(job, "build_engine", return_value={}):
            root = Path(tmp)
            job.write(root/"design.json", result)
            job.generate(root/"design.json", root/"first", Path("godot"))
            replay = job.generate(root/"first/effective", root/"second", Path("godot"))
            self.assertEqual(replay["total_tokens"], 0)
            self.assertEqual(job.read(root/"second/design.json"), result)

    def test_validation(self):
        doc, style = scene(), profile()
        for i in range(3):
            for value in (False, -1, 1.1, float("nan"), float("inf"), "1"):
                args = [1, 1, 1]
                args[i] = value
                with self.assertRaises(ValueError):
                    mix(doc, style, *args, [])
        for locks in ("One", [None], ["Unknown"], ["One", "One"], [[]]):
            with self.assertRaises(ValueError):
                mix(doc, style, 0, 0, 0, locks)
        result = mix(doc, style, 0, 1, .4, ["One"])
        for field, key, bad in (("ambient", "fill", "red"), ("ambient", "strength", True),
                                ("ambient", "extra", []), ("ornament", "exclude", ["unknown"]),
                                ("ornament", "exclude", ["Rear", "Rear"]), ("ornament", "exclude", "One")):
            invalid = deepcopy(result)
            invalid["rig"][field][key] = bad
            with self.assertRaises(ValueError):
                validate(invalid)
