"""Bilingual intent proposals, independent of any particular inventory."""

import json

import pytest

from scenon.intent.language import parse


def read(brief):
    proposal = parse(brief)
    assert proposal['questions'] == []
    assert all(r['quote'] and r['quote'] in brief for r in proposal['rules'])
    assert json.loads(json.dumps(proposal, allow_nan=False)) == proposal
    return [(r['scope'], r['set']) for r in proposal['rules']]


def test_parallel_briefs():
    zh = '全局采用环境美术师模式，但是橱柜 C。锁定水槽位置，所选区域冷色动画。@窗边 保留原色；O016 不动'
    en = ('Global environment artist mode, but cabinets C. Lock sink positions. '
          'Cool anime style for selection. Preserve original colors in @窗边. Leave O016 untouched')
    assert read(zh) == read(en) == [
        ('*', {'authority': 'B'}),
        ('class:cabinet', {'authority': 'C'}),
        ('class:sink', {'lock': ['layout']}),
        ('selection', {'style': 'cool'}),
        ('region:窗边', {'style': 'original', 'lock': ['appearance']}),
        ('id:O016', {'lock': ['all']}),
    ]


def test_mixed_brief_keeps_evidence_and_order():
    brief = "全局 A，@看台区采用世界设计师模式。O301 and O302 暖色；优先保真和可编辑性；don’t move tables and chairs"
    assert read(brief) == [
        ('*', {'authority': 'A'}),
        ('region:看台区', {'authority': 'C'}),
        ('id:O301', {'style': 'warm'}),
        ('id:O302', {'style': 'warm'}),
        ('*', {'goals': ['fidelity', 'editable']}),
        ('class:table', {'lock': ['layout']}),
        ('class:chair', {'lock': ['layout']}),
    ]


@pytest.mark.parametrize(('text', 'changes'), [
    ('A for cabinets', {'authority': 'A'}),
    ('柜子忠实还原', {'authority': 'A'}),
    ('柜子不允许移动', {'lock': ['layout']}),
    ('Cabinets must not be moved', {'lock': ['layout']}),
    ('Keep cabinet geometry and mechanisms', {'lock': ['geometry', 'mechanism']}),
    ('保护柜子材质和形状', {'lock': ['appearance', 'geometry']}),
    ('Do not repaint cabinets', {'lock': ['appearance']}),
    ('cabinet appearance unchanged', {'lock': ['appearance']}),
    ('柜子可编辑性优先', {'goals': ['editable']}),
    ('Keep cabinets editable', {'goals': ['editable']}),
    ('柜子抽屉取物优先', {'goals': ['usability'], 'focus': 'drawer'}),
    ('Use a warmer palette for cabinets', {'style': 'warm'}),
])
def test_class_rules(text, changes):
    assert read(text) == [('class:cabinet', changes)]


@pytest.mark.parametrize(('text', 'changes'), [
    ('世界设计师模式', {'authority': 'C'}),
    ('Faithful reconstruction', {'authority': 'A'}),
    ('保持可编辑性', {'goals': ['editable']}),
    ('优先保真', {'goals': ['fidelity']}),
    ('Make it a cozy animated scene', {'style': 'warm'}),
    ('Prioritize usability and visuals', {'goals': ['usability', 'visual']}),
    ('让台面取放更方便', {'goals': ['usability'], 'focus': 'counter'}),
    ('Prioritize countertop retrieval', {'goals': ['usability'], 'focus': 'counter'}),
    ('抽屉优先', {'goals': ['usability'], 'focus': 'drawer'}),
    ('All tasks', {'goals': ['usability'], 'focus': 'all'}),
])
def test_goals_do_not_imply_authority(text, changes):
    assert read(text) == [('*', changes)]


@pytest.mark.parametrize('text', [
    '选中区域最多挪动 12 公分', '选区移动限制 120 毫米', '选中物件移动不得超过 0.12 米',
    '所选物件不能移动超过12厘米', 'Selection may move up to .12m.',
    'Selected items can move no more than 12 centimeters',
    'Do not move selected items more than 12cm',
])
def test_normalizes_bounds(text):
    assert read(text) == [('selection', {'max_move_m': pytest.approx(.12)})]


@pytest.mark.parametrize('text', [
    '', '？！', '局部 C', '部分 C', '区域 C', 'C for that one', 'C for balcony', 'locally C',
    'global A and C', '全局 B 和 C', '不是 C', 'No warm colors', 'Not C', '不要不移动桌子',
    'C?', '全局 C？', 'Global A B', 'O001 A O002 C', '不要用原色', "Don't use original colors",
    'do not lock geometry', 'unlock cabinets', 'Cool and warm', '全局 C 除了椅子',
    '靠窗的桌子 C', 'C for cabinets in @room', '选中的柜子 C', '柜子和 O001 C',
    'maybe C', '@ C', '移动不要太多', '挪动 50 厘米', '移动最多 5', '移动最多 -5 cm',
    'move up to 1.2.3m', 'max move ' + '9' * 500 + 'm', 'Move at least 10cm',
    'O001 旋转 30 度', '抽屉冷色', '原样但可以随便拆', 'global B + delete shelves',
])
def test_uncertain_or_unsupported_clauses_block_execution(text):
    assert parse(text)['questions']


def test_unrecognized_restriction_retained_alongside_other_rules():
    result = parse('全局 C；不能碰红色的物件')
    assert result['rules'] == [{'scope': '*', 'quote': '全局 C', 'set': {'authority': 'C'}}]
    assert '不能碰红色的物件' in result['questions'][0]
