from copy import deepcopy
from itertools import permutations
import pytest

from scenon.intent import compile_brief
from scenon.intent.negotiation import authorize, choose, describe, permit, preview

DOC = {k: dict(label=label) for k,label in [('x','cabinet'),('y','table'),('z','book')]}


def brief(level='B', **limits):
    return compile_brief(dict(rules=[dict(scope='*',set=dict(authority=level,goals=['usability'],**limits))]), DOC)


def travel(distance):
    return dict(kind='access', id='nudge', uids=['y','z'],delta=[distance,0.,0.])


def flip():
    return dict(kind='fabricate',id='reverse',uids=['x'],params=dict(flip=True),delta=[0,0,0])


def test_asks_are_local_and_do_not_release_suppressed_paint():
    src = brief('A',style='warm')
    saved = deepcopy(src)
    sim, asks = preview(src,[flip()])
    assert src == saved and [a['uid'] for a in asks] == ['x']
    assert sim['objects']['x']['style']=='original'
    assert sim['objects']['x']['max_move_m']==0
    assert sim['objects']['y']==src['objects']['y']
    assert permit(src,[travel(.09)])==2
    assert permit(brief(),[travel(.15)])==0
    assert permit(brief(),[travel(.151)])==2
    assert permit(brief(),[travel(.701)]) is None


@pytest.mark.parametrize('edit,kw', [
    (travel(.16),dict(max_move_m=.15)),(travel(.05),dict(lock=['layout'])),
    (flip(),dict(lock=['geometry'])),(flip(),dict(lock=['mechanism'])),
    (flip(),dict(lock=['all'])),(travel(.1),dict(lock=['all'])),
    (dict(flip(),uids=['z']),{}), (dict(travel(.1),moves=[{}]),{}),
    (dict(travel(.1),uids=['unknown']),{}),(travel(float('nan')),{}),
])
def test_limits_remain_hard(edit,kw):
    for level in 'ABC':
        assert permit(brief(level,**kw),[edit]) is None


def option(name,edits,wins):
    before=[[dict(ok=False)]*5]
    after=[[dict(ok=i<wins) for i in range(5)]]
    jobs=[dict(key=str(i),src='x',kind='drawer') for i in range(5)]
    return describe(brief(),jobs,before,dict(rows=after,edits=edits,record={'virtual':{'hits':9}}),name)


def test_curve_is_order_invariant_and_does_not_force_a_grant():
    cases=[option('keep',[],0),option('minor',[travel(.09)],2),
           option('front',[flip()],3),option('both',[flip(),travel(.1)],4)]
    for opts in permutations(cases):
        assert choose(opts,0)['minimum']=='keep'
        assert choose(opts,2)['minimum']=='minor'
        assert choose(opts,3)['minimum']=='front'
        assert choose(opts,4)['minimum']=='both'
        assert choose(opts,5)['minimum'] is None
        assert choose(opts,4,['x'])['maximum']=='minor'
        assert choose(opts,4,['z'])['maximum']=='front'


def test_permission_cannot_be_reused_or_substituted():
    b=brief()
    c=option('x',[flip()],2)
    reply=deepcopy(dict(action='accept',option='x',edits=c['edits'],requests=c['requests']))
    assert authorize(b,c,reply)==[flip()]
    for key,val in [('requests',[]),('edits',[]),('option','y'),('action','deny')]:
        with pytest.raises(ValueError):
            authorize(b,c,dict(reply,**{key:val}))
    with pytest.raises(ValueError):
        authorize(brief(lock=['all']),c,reply)
    assert permit(b,[flip(),flip()]) is None


def test_session_does_not_substitute_tasks_or_reapply_rights():
    from scenon.intent.session import request, reduce_event, options_for
    cases=[option('S00',[],0),option('S01',[travel(.10)],2),
           option('S02',[flip()],2),option('S03',[flip(),travel(.1)],4)]
    cases[2].update(wins=['0/2','0/3'],targeted=['0/2','0/3'])
    report=dict(run='session',options=cases,show=[o['id'] for o in cases],brief=brief())
    plan = options_for(report,2,['z'])
    assert plan['minimum']=='S02'
    assert not options_for(report,2,['z'],['0/1'])['met']
    assert options_for(report,2,[],['0/2'])['minimum']=='S02'
    state=dict(revision=0,active='S00',history=[],refused=[])
    event=request(report,'S02',0)
    new=reduce_event(report,state,event)
    assert state['active']=='S00' and new['active']=='S02'
    for e in (event,dict(event,run='other',revision=1)):
        with pytest.raises(ValueError):
            reduce_event(report,new,e)
    refusal=reduce_event(report,new,dict(run='session',revision=1,action='refuse',uid='x'))
    assert refusal['active']=='S00'
    with pytest.raises(ValueError):
        reduce_event(report,refusal,dict(event,revision=2))
    undo=reduce_event(report,refusal,dict(run='session',revision=2,action='undo'))
    assert undo['active']=='S02' and undo['refused']==[] and undo['revision']==3
