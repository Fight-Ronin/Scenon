from copy import deepcopy
import pytest
from scenon.intent.contextual import recommend, revise
from scenon.intent.value_brief import interpret

SCENE = dict(objects={k:dict(label=k,visibility=.12) for k in 'abcd'},
    links=[['a','b','mount'],['c','b','adjacent'],['d','c','support']],
    options=[dict(id='keep',owners=[],wins=[],grants=0,visual=0,fidelity=0),
             dict(id='high',owners=['a'],wins=['0/f', '1/f','0/g'],grants=1,visual=.10,fidelity=.08),
             dict(id='low',owners=['c'],wins=['0/h','1/h'],grants=1,visual=.30,fidelity=.01)])


@pytest.mark.parametrize('intent,want',[
    (dict(priority=['usability']),'high'),(dict(priority=['visual']),'high'),
    (dict(priority=['fidelity']),'low'),(dict(priority=['story'],anchors=['b']),'low'),
    (dict(priority=['story'],anchors=['d']),'high'),
    (dict(gain=0,priority=['visual']),'keep'),(dict(gain=3),'high'),
    (dict(required=['0/h'],priority=['visual']),'low'),(dict(protect=['c']),'high')])
def test_reflections(intent,want):
    original=deepcopy(SCENE)
    for reverse in [True,False]:
        scene=deepcopy(SCENE)
        if reverse:
            scene['links'].reverse()
            scene['options'].reverse()
        assert recommend(scene,intent)['option']==want
    assert original==SCENE


def test_conflict_solicits_a_specific_tradeoff():
    query=dict(gain=2)
    answer=recommend(SCENE,query)
    assert answer['status']=='clarify' and answer['questions'] and len(answer['choices'])>=2
    choices={revise(SCENE,query,c['axis'])['result']['option'] for c in answer['choices']}
    assert choices=={'high','low'}
    assert query==dict(gain=2)
    with pytest.raises(ValueError):
        revise(SCENE,query,'invent')


def test_context_path_is_causal_and_finite():
    scene=deepcopy(SCENE)
    scene['links'] += [['b','d','support'],['a','b','mount']]
    r=recommend(scene,dict(anchors=['b'], priority=['story']))
    assert r['option']=='low'
    assert r['influences']['c']==dict(strength=.75**2,path=['b','d','c'])
    assert recommend(scene,dict(gain=3,protect=['a']))['status']=='unmet'
    assert recommend(scene,dict(gain=3,protect=['unknown']))['status']=='clarify'


def test_evidence_before_language_inference():
    p=dict(intent={'priority':['usability']},quotes={'priority':'功能优先'},questions=[])
    assert interpret(SCENE,'请按功能优先来做',p)['option']=='high'
    assert interpret(SCENE,'尽量不要动',p)['status']=='clarify'
    assert interpret(SCENE,'功能优先',dict(p,questions=['哪一件？']))['status']=='clarify'


@pytest.mark.parametrize('bad',[{'priority':'visual'},{'priority':['story']},{'priority':['unknown']},
                                {'gain':True},{'protect':'a'},{'delete':'c'},{'gain':-1}])
def test_no_invented_defaults(bad):
    assert recommend(SCENE,bad)['status']=='clarify'
