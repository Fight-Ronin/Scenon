"""Contracts for coupled interventions and exact removal tests."""
from math import isfinite


def quarter(edit):
    """Signed quarter turn of a cabinet frame. A side opening needs flip authority."""
    p = edit.get('params', {})
    bays = p.get('bays', [])
    turns = [b['quarter'] for b in bays if isinstance(b,dict) and 'quarter' in b]
    if not turns:
        return 0
    if (len(turns)!=1 or type(turns[0]) is not int or turns[0] not in (-1,1)
            or p.get('flip') is not True or p.get('offset')!=0 or p.get('flush')
            or edit.get('kind') not in ('fabricate','reflow') or len(edit.get('uids',[]))!=1
            or any(edit['delta'])):
        raise ValueError('Invalid side opening')
    return turns[0]


def rotation(turn):
    if type(turn) is not int or turn not in (-1,0,1):
        raise ValueError('Invalid mounting angle')
    c = int(turn==0)
    return [[c,0,turn,0],[0,1,0,0],[-turn,0,c,0],[0,0,0,1]]


def contribution(pair, singles):
    """Distinguish joint-only wins, no-regression rescue and additive bundles.

    A single that did not reach the simulator cannot establish failure of a
    particular activity. Keep missing counterfactual evidence explicit.
    """
    if len(singles)!=2 or not pair['valid']:
        raise ValueError('Need a feasible pair and two removal tests')
    gains = set(pair['wins'])
    if not gains or pair.get('losses'):
        raise ValueError('Pair regression or no benefit')
    known = all(s.get('wins') is not None for s in singles)
    explained = set().union(*(set(s.get('wins') or []) for s in singles))
    unique = sorted(gains-explained) if known else []
    redundant = any(s['valid'] and gains<=set(s['wins']) for s in singles)
    if redundant:
        kind = 'redundant'
    elif unique:
        kind = 'joint_only'
    elif not known:
        kind = 'unresolved'
    elif any(s.get('losses') for s in singles):
        kind = 'prevents_regression'
    elif all(s['valid'] for s in singles):
        kind = 'additive'
    else:
        kind = 'constraint_repair'
    return dict(kind=kind, joint_only=unique, simulated_both=known,
                independent_union=sorted(explained),redundant=redundant)


def compatible(bundle):
    """Bundle components are atomic edits on disjoint owner sets."""
    if not 1<=len(bundle)<=2:
        return False
    seen=set()
    for edit in bundle:
        owners=edit['uids']
        if not owners or len(set(owners))!=len(owners) or seen.intersection(owners):
            return False
        seen.update(owners)
        delta=edit['delta']
        if len(delta)!=3 or not all(isfinite(v) for v in delta) or delta[1]!=0:
            return False
        if edit['kind']=='access':
            if not any(delta):
                return False
        elif edit['kind']=='fabricate':
            quarter(edit)
            if any(delta):
                return False
        else:
            return False
    return True
