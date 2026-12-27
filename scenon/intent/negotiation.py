"""Bounded, operation-specific design proposals. This module never writes to a scene."""
from __future__ import annotations

from copy import deepcopy
import math

from . import CAP, decide


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _cost(edit):
    if edit['kind'] == 'fabricate':
        return 'C' if edit['params']['flip'] else 'B'
    return 'C' if math.hypot(*edit['delta']) > CAP['B'] + 1e-9 else 'B'


def preview(brief, edits):
    """Return a temporary simulation policy and exact exceptions. Keep explicit limits."""
    _require(brief.get('status') == 'ready' and not brief.get('questions'), 'unresolved')
    sim = deepcopy(brief)
    asks, seen = [], set()
    for e in edits:
        _require(e.get('kind') in ('access', 'fabricate') and not e.get('moves'), 'unbound_operation')
        first = decide(brief, e)
        _require(not set(first['reasons']).intersection(
            ('missing_targets', 'unsupported_fabrication', 'invalid_delta')), 'invalid_operation')
        amount = math.hypot(*e.get('delta', [0,0,0]))
        if e['kind'] == 'access':
            _require(amount > 0, 'zero_move')
        need = _cost(e)
        for uid in e['uids']:
            _require(uid in sim['objects'] and uid not in seen, 'unknown_or_repeated_owner')
            seen.add(uid)
            p = sim['objects'][uid]
            old = p['authority']
            if need <= old:
                continue
            caps = [r['set']['max_move_m'] for r in brief['rules']
                    if uid in r['targets'] and 'max_move_m' in r['set']]
            _require(amount <= min([CAP[need]]+caps) + 1e-9, 'explicit_or_physical_limit')
            # Do not release suppressed paint, layout or any unrelated right.
            p['authority'] = need
            p['max_move_m'] = amount
            asks.append(dict(uid=uid, previous=old, requested=need, operation=e['kind'],
                             move_m=amount, edit=e['id']))
        verdict = decide(sim, e)
        _require(verdict['allowed'], ','.join(verdict['reasons']))
    return sim, sorted(asks, key=lambda a:a['uid'])


def permit(brief, edits):
    try:
        return len(preview(brief, edits)[1])
    except ValueError:
        return None


def successes(jobs, rows):
    return {f"{actor}/{job['key']}" for actor, row in enumerate(rows)
            for job, state in zip(jobs, row, strict=True) if state['ok']}


def describe(brief, jobs, fixed, candidate, name):
    """Compare the same jobs and actors. Pose recovery earns no design credit."""
    edits = candidate['edits']
    _, asks = preview(brief, edits)
    rows = candidate['rows']
    _require(len(fixed) == len(rows) and rows, 'actor_change')
    old, new = successes(jobs, fixed), successes(jobs, rows)
    _require(old <= new, 'activity_regression')
    changed = sorted(uid for e in edits for uid in e['uids'])
    gains = sorted(new-old)
    focus = {j['key'] for j in jobs
             if brief['objects'][j['src']]['focus'] in ('all', j['kind'])}
    targeted = [g for g in gains if g.split('/',1)[1] in focus]
    shift = sum(len(e['uids'])*math.hypot(*e['delta']) for e in edits)
    levels = sum(ord(r['requested']) - ord(r['previous']) for r in asks)
    return dict(id=name, edits=deepcopy(edits), requests=asks, owners=changed,
                cost=[len(asks), levels, len(changed), round(shift, 8)],
                wins=gains, targeted=targeted, completed=len(new),
                counts=[sum(int(v['ok']) for v in row) for row in rows],
                support=candidate['record']['virtual']['hits'])


def _benefit(c):
    return (len(c['targeted']), c['completed'], min(c['counts']))


def _order(c):
    return (*c['cost'], *(-v for v in _benefit(c)), -c['support'], c['id'])


def choose(options, gain, refused=()):
    """Least additional authority meeting gain over pose control in a finite pool.

    Refusal excludes every edit touching the vetoed object. A fallback below the
    goal is explicitly distinguished from a recommendation.
    """
    _require(type(gain) is int and gain >= 0, 'invalid_target')
    pool = [c for c in options if not set(refused).intersection(c['owners'])]
    _require(len({c['id'] for c in pool}) == len(pool), 'duplicate_option')
    _require(any(not c['edits'] for c in pool), 'missing_keep')
    best_key = lambda c: (*(-v for v in _benefit(c)), *_order(c))
    current = min((c for c in pool if not c['requests']), key=best_key)
    best = min(pool, key=best_key)
    eligible = [c for c in pool if len(c['targeted']) >= gain]
    selected = min(eligible, key=_order) if eligible else None
    # One point for each strictly increasing recovery on the cost curve.
    curve, high = [], -1
    for item in sorted(pool, key=_order):
        if len(item['targeted']) > high:
            curve.append(item['id'])
            high = len(item['targeted'])
    return dict(goal=gain, met=selected is not None, minimum=selected['id'] if selected else None,
                current=current['id'], maximum=best['id'], curve=curve, considered=len(pool))


def authorize(brief, option, response):
    """Recompute permissions. Accept exactly one concrete bundle once, never an object tier."""
    _, asks = preview(brief, option['edits'])
    _require(asks == option['requests'], 'request_mismatch')
    _require(response == dict(action='accept', option=option['id'], edits=option['edits'],
                              requests=asks), 'confirmation_mismatch')
    return deepcopy(option['edits'])
