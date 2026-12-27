"""Permission invariants for new IDs, overlapping regions and repeated prototypes."""
from copy import deepcopy
from itertools import permutations
import json

import pytest

from scenon.intent import compile_brief, decide, rank, paint
from scenon.intent.cli import materialize, inventory
from scenon.tests.test_world_mixer import scene, asset

DOC = {'O931': {'label': 'cabinet'}, 'O987': {'label': 'cabinet'}, 'S888': {'label': 'book'}}


def rule(scope, **values):
    return dict(scope=scope, set=values)


def resolve(*rules):
    return compile_brief(dict(rules=list(rules)), DOC, ['O931'], {'zone': ['O931', 'O987']})


def test_specificity_is_per_field_and_independent_of_order():
    rules = [rule('*', authority='A', lock=['layout'], max_move_m=.03),
             rule('class:cabinet', style='cool', authority='B'),
             rule('region:zone', authority='C', style='warm'),
             rule('selection', authority='A', style='original'),
             rule('id:O931', authority='B', max_move_m=.7)]
    for ordered in permutations(rules):
        b = resolve(*ordered)
        assert b['status'] == 'ready'
        x, y, z = b['objects'].values()
        assert (x['authority'], y['authority'], z['authority']) == ('B','C','A')
        assert (x['style'], y['style']) == ('original','warm')
        assert all(not p['max_move_m'] for p in (x,y,z))
        assert all(b['rules'][i]['index'] == i for i in x['rules'])


@pytest.mark.parametrize('bad', [
    rule('region:unknown', authority='C'), rule('class:stool', lock=['all']),
    rule('id:S999', style='warm'), rule('*', max_move_m=True),
    rule('*', max_move_m=float('nan')), rule('*', lock='layout'),
    rule('*', goals=['override']), rule('*', priority='highest'), rule('*', authority='D'),
    rule('global', style='warm'), None,
])
def test_unknown_never_grants_permission(bad):
    b = resolve(rule('*', authority='C', style='warm'), bad)
    assert b['questions'] and b['status'] == 'clarify'
    assert not decide(b, dict(kind='paint', uids=['O931']))['allowed']
    with pytest.raises(ValueError):
        paint(b, DOC)


def test_conflicts_and_unbound_regions():
    b = resolve(rule('selection', authority='C'), rule('selection', authority='A'))
    assert b['questions']
    assert compile_brief('选中区域 C', DOC)['questions']
    assert compile_brief('锁定 O931', DOC)['status'] == 'ready'


def test_limits_and_attachments():
    b = resolve(rule('*', goals=['usability'], max_move_m=.11), rule('selection', authority='C'),
                rule('id:S888', lock=['layout']))
    def ok(ids, v):
        return decide(b, dict(uids=ids, kind='access', delta=v))['allowed']
    assert ok(['O931'], [.11,0,0])
    assert not ok(['O931'], [.09,0,.09])
    assert not ok(['O931', 'S888'], [.02,0,0])
    assert not ok(['O931', 'S777'], [.02,0,0])
    assert not ok(['O931'], [0,.001,0])
    assert not ok(['O931'], [0,0,float('nan')])
    assert not ok([], [0,0,0])


def test_scope_revocation_rebuilds_from_source():
    a = rule('*', goals=['usability'])
    promote = rule('selection', authority='C')
    flip = dict(kind='fabricate', uids=['O931'], params=dict(flip=True))
    assert decide(resolve(a, promote), flip)['allowed']
    assert not decide(resolve(a), flip)['allowed']
    assert not decide(resolve(promote), flip)['allowed']
    for lock in ['all', 'geometry', 'mechanism', 'appearance']:
        assert not decide(resolve(a, promote, rule('*', lock=[lock])), flip)['allowed']
    assert decide(resolve(a), dict(flip, params=dict(flip=False)))['allowed']
    assert not decide(resolve(a), dict(flip, params=dict(flip=False, flush=True)))['allowed']


def test_focus_and_priorities():
    jobs = [dict(src='O931', kind=k) for k in ('drawer','counter','counter')]
    anchor = dict(hits=99)
    edits = [dict(kind='fabricate', uids=['O931'], delta=[0,0,0])]
    def score(brief, ok):
        return rank(brief, jobs, [[dict(ok=False)]*3], [[dict(ok=x) for x in ok]],
                    edits if any(ok) else [], anchor, anchor)
    b = resolve(rule('*', goals=['usability']))
    assert score(b, [0,1,1]) > score(b, [1,0,0]) > score(b, [0,0,0])
    focused = resolve(rule('*', goals=['usability'], focus='drawer'))
    assert score(focused, [1,0,0]) > score(focused, [0,1,1])
    stable = resolve(rule('*', goals=['editable','usability']))
    assert score(stable, [0,0,0]) > score(stable, [1,1,1])


def test_studio_round_trip_and_cli(tmp_path):
    from scenon.cli import main
    doc = scene()
    before = deepcopy(doc)
    b = compile_brief('全局 A，选中区域 B，暖色调', inventory(doc), ['Two'])
    new = materialize(doc, b)
    assert asset(new,'One') == asset(doc,'One')
    assert asset(new,'Two') != asset(doc,'Two')
    assert doc == before and new['rig']['lights'] == doc['rig']['lights']
    src, out, brief = (tmp_path/n for n in ('src.json','out.json','brief.json'))
    src.write_text(json.dumps(doc))
    args = ['intent', str(src), '--text', b['source'], '--paint', str(out)]
    assert main(args) == 2 and not out.exists()
    assert main(args + ['--select','Two','--output',str(brief)]) == 0
    assert json.loads(out.read_text()) == new and json.loads(brief.read_text()) == b
    with pytest.raises(SystemExit):
        main(args + ['--select','Two'])
    assert json.loads(src.read_text()) == before
    with pytest.raises(ValueError):
        materialize(doc, compile_brief('优先可用性', inventory(doc)))


def test_language_agent_needs_evidence_then_explicit_review(monkeypatch, tmp_path):
    from scenon.cli import main
    from scenon.intent import agent
    from scenon.world import author
    doc = scene()
    src, draft, out = [tmp_path/n for n in ['scene.json', 'draft.json', 'new.json']]
    src.write_text(json.dumps(doc))
    text = 'Can we give the selected piece some warmer colours?'
    proposal = dict(rules=[dict(scope='selection', quote='warmer colours', set=dict(style='warm'))],
                    questions=[])
    def request(prompt, images, model, usage):
        assert text in prompt and not images and 'instances' not in prompt
        return json.dumps(proposal)
    monkeypatch.setattr(author, 'request', request)
    cmd = ['intent', str(src), '--select', 'Two']
    assert main(cmd + ['--agent', '--text', text, '--output', str(draft)]) == 0
    review = json.loads(draft.read_text())
    assert review['status'] == 'review'
    assert not decide(review, dict(kind='paint', uids=['Two']))['allowed']
    assert main(cmd + ['--accept', str(draft), '--paint', str(out)]) == 0
    assert asset(json.loads(out.read_text()), 'Two') != asset(doc, 'Two')
    with pytest.raises(ValueError):
        agent.approve(agent.request(text, inventory(doc), ['One']), review)
    review['objects']['One']['authority'] = 'C'
    with pytest.raises(ValueError):
        agent.approve(review['context'], review)
    proposal['rules'][0]['quote'] = 'imaginary'
    assert agent.review(review['context'], proposal)['status'] == 'clarify'
