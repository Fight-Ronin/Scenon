"""Safety contract for paired topology changes, independent of the planner."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import trimesh as tm

from scenon.world import remodel, world
from scenon.world.blender import edit_plan


def block(y, size=1):
    mesh=tm.creation.box(extents=[size,1,size])
    mesh.apply_translation([0,y,0])
    return str(y),mesh,"#334455"


def group(remove, add):
    return dict(remove={s:remove for s in world.STYLES},add=add)


def solid(shape="box", lo=(0,0,0), hi=(1,1,1)):
    return ["new",shape,"#124678",*lo,*hi]


class Remodeling(unittest.TestCase):
    def test_grammar(self):
        catalogs = {s:[{},{}] for s in world.STYLES}
        plan=dict(preferred=0,candidates=[dict(title=s,reason="swap",groups=[group([1],[solid(s)])])
                                          for s in ("arch","rounded")])
        self.assertEqual(remodel.validate(plan,catalogs),plan)
        for bad in (group([0,1],[]),group([1,1],[]),group([True],[]),group([],[]),
                    group([1],[solid("script")]),group([1],[solid(hi=(1,1,1.02))]),
                    group([1],[solid()]*49),dict(group([0],[]),exec="run")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                other=deepcopy(plan)
                other["candidates"][1]["groups"]=[bad]
                remodel.validate(other,catalogs)
        with self.assertRaises(edit_plan.Abstain):
            remodel.validate(dict(abstain="No support"),catalogs)

    def test_repair_or_reject(self):
        original=[block(0),block(1)]
        for style in world.STYLES:
            with self.subTest(style=style):
                spec, result, new=remodel.assemble(original,[group([1],[solid("arch",hi=(1,.99,1))])],style)
                self.assertTrue(spec["repairs"])
                self.assertEqual(new[0][1].bounds[1,1],1.5)
                self.assertIs(original[0],result[0])
                for invalid in ([],[solid(hi=(1,.95,1))],[solid(lo=(0,.1,0))],[solid(),solid()]):
                    with self.assertRaises(ValueError):
                        remodel.assemble(original,[group([1],invalid)],style)

    def test_independent_addition_and_deletion(self):
        original=[block(0,2),block(1)]
        g=group([],[solid(lo=(.82,.5,.32),hi=(.94,.90,.68))])
        spec, result, _=remodel.assemble(original,[g],"LowPoly")
        self.assertEqual(spec["remove"],[])
        self.assertEqual(len(result),3)
        _, reverted, _=remodel.assemble(result,[group([2],[])],"LowPoly")
        self.assertEqual(reverted,original)

    def test_severing_support_and_buried_parts(self):
        with self.assertRaisesRegex(ValueError,"disconnect"):
            remodel.assemble([block(0),block(1),block(2)],[group([1],[])],"LowPoly")
        with self.assertRaisesRegex(ValueError,"buried"):
            remodel.assemble([block(0),block(1)],[group([],[solid(lo=(.1,.1,.1),hi=(.2,.2,.2))])],"LowPoly")

    def test_box_overlap_is_not_contact(self):
        original=[block(0),block(1)]
        g=group([1],[solid("cylinder_y"),solid(lo=(0,.7,0),hi=(.05,.8,.05))])
        with self.assertRaisesRegex(ValueError,"float"):
            remodel.assemble(original,[g],"LowPoly")

    def test_retry_after_invalid_geometry(self):
        def check(response):
            if not response["supported"]:
                raise ValueError("disconnected support")
            return response
        with patch.object(edit_plan.author,"request",side_effect=['{"supported":false}','{"supported":true}']) as send:
            self.assertTrue(edit_plan.request_plan("rebuild",check,[])["supported"])
            self.assertIn("disconnected support",send.call_args.args[0])
            self.assertEqual(send.call_count,2)
