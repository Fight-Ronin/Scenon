"""Policy on concrete operations, separate from geometric feasibility checks."""
from copy import deepcopy
from math import dist, isfinite


def _vector(v):
    return (isinstance(v, (list, tuple)) and len(v) == 3 and
            all(type(x) in (int, float) and isfinite(x) for x in v))


def decide(brief, edit):
    """Authorize one flat operation, including every dependent object."""
    reasons = []
    kind, ids = edit.get('kind'), edit.get('uids')
    if brief.get('status') != 'ready' or brief.get('questions'):
        reasons.append('unresolved')
    if kind not in ('paint', 'access', 'fabricate'):
        reasons.append('unknown_operation')
    if not isinstance(ids, list) or not ids or not all(isinstance(k, str) for k in ids):
        return dict(allowed=False, reasons=['missing_targets'])
    delta = edit.get('delta', None if kind == 'access' else [0, 0, 0])
    if not _vector(delta) or delta[1] or (kind != 'access' and any(delta)):
        reasons.append('invalid_delta')
    if kind == 'fabricate':
        params = edit.get('params')
        if not isinstance(params, dict) or type(params.get('flip')) is not bool or len(ids) != 1 or (
                set(params) - {'flip', 'flush', 'bays', 'offset'}
                or params.get('flush') and not params['flip']
                or params.get('offset', 0) not in (-1, 0, 1)):
            reasons.append('unsupported_fabrication')
    for uid in ids:
        p = brief['objects'].get(uid)
        if not p:
            reasons.append(uid + '/unknown')
            continue
        lock = set(p['lock'])
        if p['authority'] not in ('B', 'C') or 'all' in lock:
            reasons.append(uid + '/protected')
        if kind == 'paint':
            if 'appearance' in lock or p['style'] == 'original':
                reasons.append(uid + '/appearance')
            continue
        if 'usability' not in p['goals'] and p['focus'] == 'all':
            reasons.append(uid + '/no_activity_request')
        if p['label'] in ('wall', 'floor', 'architecture', 'ceiling'):
            reasons.append(uid + '/architecture')
        if kind == 'access':
            if 'layout' in lock or (_vector(delta) and dist(delta, [0, 0, 0]) > p['max_move_m'] + 1e-9):
                reasons.append(uid + '/movement')
        if kind == 'fabricate':
            if p['label'] != 'cabinet' or lock & {'geometry', 'mechanism', 'appearance'}:
                reasons.append(uid + '/structure')
            if isinstance(params, dict) and params.get('flip') and p['authority'] != 'C':
                reasons.append(uid + '/requires_C')
    return dict(allowed=not reasons, reasons=reasons)


def rank(brief, jobs, rows_before, rows_after, edits, reference, anchor):
    """Lexicographic ordering after feasibility. Focus wins and user priorities precede ties."""
    changed = {u for e in edits for u in e['uids']}
    shift = sum(len(e['uids']) * dist(e['delta'], [0, 0, 0]) for e in edits)
    wins = focus = losses = 0
    per_actor = []
    votes = [[0, 0, 0, 0] for _ in range(4)]
    for a, b in zip(rows_before, rows_after, strict=True):
        per_actor.append(sum(bool(y['ok']) for y in b))
        for job, x, y in zip(jobs, a, b, strict=True):
            if x['ok'] and not y['ok']:
                losses += 1
            if x['ok'] or not y['ok']:
                continue
            wins += 1
            p = brief['objects'][job['src']]
            focus += int(p['focus'] == job['kind'])
            for i, g in enumerate(p['goals']):
                if g == 'usability':
                    votes[i][0] += 1
    # Within a priority tier count recoveries, then minimize lost scan
    # support, changed silhouettes and coupled owners. Never add metres to pixels.
    remade = {u for e in edits if e['kind'] == 'fabricate' for u in e['uids']}
    for uid in changed:
        for i, g in enumerate(brief['objects'][uid]['goals']):
            if g == 'fidelity':
                votes[i][1] = min(0, reference['hits'] - anchor['hits'])
            if g == 'visual' and uid in remade:
                votes[i][2] -= 1
            if g == 'editable':
                votes[i][3] -= 1
    return [-losses, focus, *(v for tier in votes for v in tier), wins, min(per_actor, default=0),
            reference['hits'], -len(changed), -round(shift, 6)]


def paint(brief, doc):
    """Recolour only editable swatches. Preserve measured colours and local value contrast."""
    if brief['status'] != 'ready' or set(doc) != set(brief['objects']):
        raise ValueError('Unresolved intent or inventory changed')
    out = deepcopy(doc)
    for uid, obj in out.items():
        if not decide(brief, dict(kind='paint', uids=[uid]))['allowed']:
            continue
        warm = brief['objects'][uid]['style'] == 'warm'
        for part in obj['parts'].values():
            rgb = part['rgb']
            t = sum(x*w for x, w in zip(rgb, (.213, .715, .072), strict=True))
            wood = part['kind'] in ('wood', 'fabric')
            if warm:
                shade, light = ((.32,.105,.12), (1.,.765,.43)) if wood else ((.16,.18,.27), (1.,.925,.76))
            else:
                shade, light = ((.105,.16,.33), (.43,.86,.85)) if wood else ((.19,.13,.32), (.83,.91,1.))
            part['rgb'] = [round(.17*x + .83*(a + (b-a)*t), 6)
                           for x, a, b in zip(rgb, shade, light, strict=True)]
    return out
