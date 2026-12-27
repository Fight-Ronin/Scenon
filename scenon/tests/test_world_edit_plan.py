"""Model-free checks of the Blender edit planner's boundary and retry policy."""
import json
from unittest import TestCase
from unittest.mock import patch

from scenon.world.blender import edit_plan as planner


class EditPlanTests(TestCase):
    def setUp(self):
        self.parts = {style: [dict(id=k, name="Outer", color="#124474", lo=[0, 0, 0], hi=[1, 1, 1])
                              for k in (i, i+1)] for style, i in (("LowPoly", 2), ("Voxel", 5))}
        self.plan = dict(preferred=1, candidates=[
            dict(title="Cool", reason="A small tint", styles={
                "LowPoly": [dict(ids=[2, 3], color="#198756")],
                "Voxel": [dict(ids=[5], color="#198756")]}),
            dict(title="Lifted", reason="Thicken upwards", styles={
                "LowPoly": [dict(ids=[2, 3], scale=[1, 1.2, 1], anchor=[.5, 0, .5])],
                "Voxel": [dict(ids=[5], scale=[1, 1.1, 1], color="#198756")]})])

    @patch.object(planner.author, "request")
    def test_selects_both_styles_in_one_call(self, request):
        usage = []
        request.return_value = json.dumps(self.plan)
        result = planner.plan("青色，略加厚", self.parts, usage, "test-model")
        self.assertEqual(result, self.plan)
        request.assert_called_once_with(planner.prompt("青色，略加厚", self.parts), [], "test-model", usage)
        self.assertIn("青色", request.call_args.args[0])

    @patch.object(planner.author, "request")
    def test_wrong_style_id_gets_one_targeted_retry(self, request):
        valid = json.dumps(self.plan)
        request.side_effect = [valid.replace("[5]", "[2]"), valid]
        self.assertEqual(planner.plan("restyle", self.parts, []), self.plan)
        self.assertIn("Voxel[0]: unknown part ID 2", request.call_args.args[0])
        self.assertEqual(request.call_count, 2)

    @patch.object(planner.author, "request")
    def test_duplicate_json_and_retry_limit(self, request):
        duplicate = '{"preferred": 0,' + json.dumps(self.plan)[1:]
        request.side_effect = [duplicate, "not json"]
        with self.assertRaisesRegex(ValueError, "after correction"):
            planner.plan("restyle", self.parts, [])
        self.assertIn("Duplicate JSON fields", request.call_args.args[0])
        self.assertEqual(request.call_count, 2)

    @patch.object(planner.author, "request")
    def test_abstention_is_terminal(self, request):
        with self.assertRaises(ValueError):
            planner.plan(" ", self.parts, [])
        request.assert_not_called()
        request.return_value = '{"abstain":"No matching part"}'
        with self.assertRaisesRegex(planner.Abstain, "No matching part"):
            planner.plan("edit absent part", self.parts, [])
        request.assert_called_once()

    def test_rejects_unsafe_and_empty_operations(self):
        good = self.plan["candidates"][0]["styles"]["LowPoly"][0]
        for invalid in ({"scale": [1, 1, 2]}, {"scale": [float("nan"), 1, 1]},
                        {"scale": [1, True, 1]}, {"scale": []}, {"ids": []},
                        {"ids": [True]}, {"ids": [2, 2]}, {"ids": [2.0]}, {"ids": [[2]]},
                        {"anchor": [0, 0, 0]}, {"scale": [1, 1, 1], "anchor": [-1, 0, 0]},
                        {"color": "#123"}, {"color": "#124474"}, {"color": 33}, {"script": "pass"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.plan["candidates"][0]["styles"]["LowPoly"] = [dict(good, **invalid)]
                planner.validate(self.plan, self.parts)

    def test_candidates_must_differ_in_both_styles(self):
        self.plan["candidates"][1]["styles"]["LowPoly"] = [
            dict(ids=[3], color="#198756"), dict(ids=[2], color="#198756", scale=[1, 1, 1])]
        with self.assertRaisesRegex(ValueError, "different edits"):
            planner.validate(self.plan, self.parts)
