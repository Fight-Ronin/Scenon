"""Bind proposed rules to an inventory. Always compile against the unedited source."""
from __future__ import annotations

from copy import deepcopy
from math import isfinite

from .language import parse

CAP = {'A': 0., 'B': .15, 'C': .7}
DOMAINS = ('all', 'layout', 'appearance', 'mechanism', 'geometry')
GOALS = ('visual', 'fidelity', 'editable', 'usability')
LEVEL = {'*': 0, 'class': 1, 'region': 2, 'selection': 3, 'id': 4}
ENUMS = {'authority': tuple(CAP), 'style': ('warm', 'cool', 'original'),
         'focus': ('drawer', 'counter', 'all')}


def _valid(k, value):
    if k in ENUMS:
        return value in ENUMS[k]
    if k in ('lock', 'goals'):
        options = DOMAINS if k == 'lock' else GOALS
        return isinstance(value, list) and bool(value) and all(x in options for x in value)
    return (k == 'max_move_m' and type(value) in (float, int)
            and 0 <= value <= 1e6 and isfinite(value))


def _bind(scope, objects, selection, regions):
    kind, sep, value = scope.partition(':')
    if kind not in LEVEL or bool(sep) != (kind in ('id', 'region', 'class')):
        raise ValueError(scope)
    if kind == '*':
        return list(objects)
    if kind == 'class':
        return [uid for uid, obj in objects.items()
                if value and obj.get('label', '').casefold() == value.casefold()]
    if kind == 'id':
        return [value]
    return selection if kind == 'selection' else regions.get(value)


def compile_brief(text, objects, selection=None, regions=None):
    """Compile either bilingual prose or a structured rule proposal. Questions block all edits."""
    proposal = parse(text) if isinstance(text, str) else deepcopy(text)
    if not isinstance(proposal, dict) or not isinstance(proposal.get('rules'), list):
        raise ValueError('Expected a rule proposal')
    questions = proposal.get('questions', [])
    if not isinstance(questions, list) or not all(isinstance(q, str) for q in questions):
        raise ValueError('Expected questions as strings')
    if set(proposal) - {'rules', 'questions'}:
        questions.append('发现未知的设计指令字段，请确认。')
    if not proposal['rules'] and not questions:
        questions.append('缺少可执行的设计指令。')
    if not objects:
        questions.append('请提供待设计的场景。')
    bound, matches = [], {uid: [] for uid in objects}
    for i, rule in enumerate(proposal['rules']):
        try:
            if not isinstance(rule, dict) or set(rule) - {'scope', 'set', 'quote'}:
                raise ValueError
            scope, changes = rule['scope'], rule['set']
            if (not isinstance(scope, str) or not isinstance(changes, dict) or not changes
                    or not all(_valid(k, v) for k, v in changes.items())):
                raise ValueError
            ids = _bind(scope, objects, selection, regions or {})
            if not isinstance(ids, (tuple, list)) or not ids or not all(u in objects for u in ids):
                questions.append(f'请确认 {scope} 对应的场景对象。')
                continue
        except (ValueError, TypeError, KeyError):
            questions.append(f'第 {i+1} 条指令的字段或取值无效，请确认。')
            continue
        bound.append(dict(rule, index=i, targets=sorted(set(ids))))
        for uid in set(ids):
            matches[uid].append((LEVEL[scope.split(':')[0]], i, changes))
    policy, suppressed = {}, []
    for uid, entries in matches.items():
        result = dict(authority='B', style='original', goals=[], focus='all', lock=[])
        limits, levels = [], {}
        for level, idx, changes in sorted(entries):
            for k, v in changes.items():
                if k == 'max_move_m':
                    limits.append(v)
                elif k == 'lock':
                    result[k] = sorted(set(result[k] + v))
                elif k == 'goals':
                    result[k] = list(dict.fromkeys((result[k] + v) if levels.get(k) == level
                                                  else (v + result[k])))
                elif levels.get(k) == level and result[k] != v:
                    questions.append(f'{uid} 的 {k} 存在同级冲突，请指定唯一值。')
                else:
                    result[k] = v
                levels[k] = level
        locks = set(result['lock'])
        cap = CAP[result['authority']]
        result['max_move_m'] = 0. if locks & {'layout', 'all'} else min([cap] + limits)
        if result['style'] != 'original' and (cap == 0 or locks & {'appearance', 'all'}):
            suppressed.append(dict(uid=uid, request=result['style'], reason='protected appearance'))
            result['style'] = 'original'
        result['rules'] = [idx for _, idx, _ in entries]
        result['label'] = objects[uid].get('label', '')
        policy[uid] = result
    return dict(version=1, status='clarify' if questions else 'ready',
                questions=list(dict.fromkeys(questions)), source=deepcopy(text),
                rules=bound, objects=policy, suppressed=suppressed)


from .policy import decide, rank, paint  # noqa: E402

__all__ = ['compile_brief', 'decide', 'rank', 'paint', 'parse']
