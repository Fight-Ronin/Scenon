"""Offline regression checks for visual review, independent of the remote planner."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh as tm

from scenon.world import world
from scenon.world.studio import feedback as vf


class Feedback(unittest.TestCase):
    def setUp(self):
        source=[("Base",tm.creation.box(),"#224466"),("Pad",tm.creation.box().apply_translation([0,1,0]),"#dd8833")]
        self.parts={style:source for style in world.STYLES}
        self.proposal=dict(diagnosis="Pads look too red",decision="repair",edits=[dict(ids=[2],color="#fedc99")],add=[])
        self.req=dict(uid="C",text="",send_views=True,send_image=True,consent=True,remodel=True)
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dest=Path(t.name)
        self.current=self.dest/"before"
        self.current.mkdir()
        (self.current/"views.jpg").write_bytes(b"control")

    def test_cost_and_consent(self):
        for flag in ("send_image","send_views","consent"):
            with self.subTest(flag=flag),self.assertRaises(ValueError):
                vf.start(dict(self.req,**{flag:False},target_image="photo"), self.dest/"ignore")
        with patch.object(vf,"ask",return_value=dict(diagnosis="Sufficient",decision="stop",edits=[],add=[])) as ask:
            result=vf.iterate(self.req,self.dest,self.current,self.parts)
            self.assertEqual(result["selected"],"before")
            self.assertEqual(ask.call_count,1)

    def test_keep_paired_tie_and_veto(self):
        def accept(a,b):
            return vf.decide(dict(LowPoly=a,Voxel=b,more=False,reason="Gap"),"Y")
        self.assertTrue(accept("Y","tie"))
        self.assertFalse(accept("tie","tie"))
        self.assertFalse(accept("Y","X"))
        with self.assertRaises(ValueError):
            accept("Y","maybe")

    def test_review_can_roll_back(self):
        def trial(req,folder,current,parts,prepared):
            (folder/"A").mkdir()
            (folder/"A/views.jpg").write_bytes(b"trial")
            return {k:row[0] for k,row in prepared.items()}
        reject=dict(LowPoly="X",Voxel="Y",reason="Style regression",more=False)
        with patch.object(vf,"ask",side_effect=[self.proposal,reject]),patch.object(vf,"write_draft",trial),patch.object(vf.secrets,"choice",return_value="Y"):
            result=vf.iterate(self.req,self.dest,self.current,self.parts)
            self.assertEqual(result["selected"],"before")
            self.assertEqual(result["touched"],[])
            self.assertEqual((self.dest/"round1/X.jpg").read_bytes(),b"control")
            self.assertEqual((self.dest/"round1/Y.jpg").read_bytes(),b"trial")

    def test_budget_malformed(self):
        with patch.object(vf,"ask",side_effect=ValueError("bad proposal")) as ask:
            result=vf.iterate(self.req,self.dest,self.current,self.parts)
            self.assertEqual(result["selected"],"before")
            self.assertEqual(ask.call_count,4)

    def test_local_scope(self):
        spec=vf.validate(self.proposal,2)
        p=self.parts["LowPoly"]
        result,added,changed=vf.patch(p,"LowPoly",spec)
        self.assertIs(result[0],p[0])
        self.assertEqual(added[0][2],"#fedc99")
        self.assertEqual(changed,[1])
        np.testing.assert_equal(world._bounds(result),world._bounds(p))
        for edits in ([dict(ids=[0],shape="box")],[dict(ids=[1,1],color="#112233")],
                      [dict(ids=[1],source="script")],[dict(ids=[1],bounds=[0,0,0,1,1,2])]):
            with self.subTest(edits=edits),self.assertRaises(ValueError):
                vf.validate(dict(self.proposal,edits=edits),2)
        with self.assertRaisesRegex(ValueError,"bounds"):
            vf.patch(p,"Voxel",dict(self.proposal,edits=[dict(ids=[2],bounds=[0,.5,0,1,.98,1])]))
        with self.assertRaisesRegex(ValueError,"matching"):
            vf.paired(dict(self.parts,Voxel=p[::-1]))
