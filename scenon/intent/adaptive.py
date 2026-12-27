"""Outcome-conditioned finite-budget design search. No scene IDs or simulator imports."""
from math import prod, sqrt


def family(edit):
    if edit['kind']=='access':
        return 'move'
    p=edit['params']
    if p.get('offset'):
        return 'pull'
    if any('quarter' in b for b in p['bays']):
        return 'side'
    if any('span' in b for b in p['bays']):
        return 'trim'
    return ('flush' if p.get('flush') else 'flip') if p['flip'] else 'resize'


def relevance(edit, task, reason):
    """Conditional recovery prior per failed actor/task. Heuristic, not fitted."""
    if task not in edit['targets']:
        return 0.
    op=family(edit)
    physical=reason in ('collision','outside_floor','disconnected','blocked_stance','body_sweep')
    cavity=reason in ('disabled','pickup','extract')
    if op=='resize':
        return .78 if cavity else (.13 if physical else .26)
    if op=='pull':
        return .43 if reason in ('blocked_stance','arm_blocked','out_of_reach') else .055
    if op=='move':
        return .40 if physical else .16
    if op=='trim':
        return .48 if reason=='collision' else .15
    if op=='side':
        e=edit.get('evidence',{})
        if e.get('clear_targets',1)==0:
            return .09
        return .61 if physical else .17
    return .59 if physical else (.43 if cavity and edit['params']['bays'] else .23)


def _estimate(feasible, odds):
    """Model correlation of failures on the same bank with a shared shock."""
    if not odds:
        return dict(p_feasible=feasible,p_win=0.,gain=0.)
    p_any=.65*max(odds.values())+.35*(1.-prod(1.-v for v in odds.values()))
    return dict(p_feasible=feasible,p_win=feasible*p_any,gain=feasible*sum(odds.values()))


def candidate(number, edits, parts, origin, geometry, failures, cost, impact, relation):
    odds={}
    for k,cause in sorted(failures.items()):
        task=k.partition('/')[2]
        v=max(relevance(e,task,cause) for e in edits)
        if v:
            if origin=='react':
                v=max(v,.59)
            odds[k]=v
    if len(edits)>1:
        odds={k:v*.89 for k,v in odds.items()}
    feasible=geometry['p']
    if not 0<=feasible<=1:
        raise ValueError('Invalid feasibility estimate')
    return dict(id=number,edits=list(edits),parts=parts,origin=origin,geometry=geometry,
                odds=odds,cost=cost,impact=impact,relation=relation,
                families=sorted(family(e) for e in edits),
                owners=sorted(u for e in edits for u in e['uids']),
                prior=_estimate(feasible,odds))


def _similarity(a,b):
    if a['families']!=b['families']:
        return 0.
    same=bool(set(a['owners'])&set(b['owners']))
    shared=bool(a['odds'].keys()&b['odds'].keys())
    return .12+.65*same+.8*shared


def forecast(c, bank, observations):
    """Shrink toward locally observed rates. A rejected simulation has no usable wins."""
    prior=c['prior']
    p=prior['p_feasible']
    odds=c['odds'].copy()
    support=0.
    possible=0.
    counts={}
    for i,outcome in observations.items():
        other=bank[i]
        weight=_similarity(c,other)
        if not weight:
            continue
        support+=weight
        possible+=weight*outcome['feasible']
        if not outcome['feasible']:
            continue
        for k in sorted(odds.keys()&other['odds'].keys()):
            n,y=counts.get(k,(0.,0.))
            counts[k]=(n+weight,y+weight*(k in outcome['wins']))
    if support:
        # Bound the shift for candidates with strong geometric veto evidence.
        p=min(1.6*p,(2.*p+possible)/(2.+support))
    for k,(n,y) in counts.items():
        odds[k]=(1.4*odds[k]+y)/(1.4+n)
    known=[observations[i] for i in c['parts'] if i in observations]
    if known:
        dependent=c['relation']!='independent'
        for part in known:
            if not part['feasible']:
                p*=.65 if dependent else .12
        for cid in c['parts']:
            if cid not in observations:
                continue
            item=observations[cid]
            for k in bank[cid]['odds']:
                if k in odds and k not in item['wins'] and item['feasible']:
                    odds[k]*=.80 if dependent else .11
        for item in known:
            for k in item['wins']:
                odds[k]=.94
        if len(known)==2 and all(o['wins'] for o in known):
            p=max(p,.88 if not dependent else .74)
    p=min(p,1.6*prior["p_feasible"])
    return _estimate(p,odds),odds,support


def _score(c,pred,odds,support,intent,history,remaining,budget):
    wins=sorted({k for row in history.values() for k in row['wins']})
    incumbent=max((len(row['wins']) for row in history.values()),default=0)
    novel=sum(v for k,v in odds.items() if k not in wins)*pred['p_feasible']
    expected=pred['gain']
    p=pred['p_win']
    extra=max(0.,expected-incumbent*p)
    required=intent.get('required',[])
    urgency=sum(odds.get(k,0.) for k in required)*pred['p_feasible']
    exploration=.22*sqrt(p*(1-p))*remaining/budget/sqrt(1+support)
    pressure=c['impact']
    burden=sum(pressure.get(axis,0.)/(i+1) for i,axis in enumerate(intent.get('priority',[])))
    value=(.22*expected+.52*extra+.26*novel+.25*p+exploration+2.5*urgency)/(1.+burden)
    # Discount a subset of one already achieved outcome. Two complementary
    # successes retain credit when their union has never been achieved.
    residual=min((sum(v for k,v in odds.items() if k not in row['wins'])
                  for row in history.values()),default=sum(odds.values()))
    discount=.08+.92*min(1.,residual) if incumbent else 1.
    if not set(required).issubset(wins) and urgency:
        discount=1.
    goal=intent.get('gain',1)
    if incumbent<goal and len(odds)>=goal:
        value+=.15*p/(1.+burden)
    return value*discount,dict(novel=novel,extra=extra,explore=exploration,
                               priority_cost=burden,required=urgency,discount=discount)


def choose(bank,history,intent,budget,adaptive=True):
    """Choose one next simulation. A pair always pays for both removals first."""
    left=budget-len(history)
    if left<=0:
        return None
    observed=history if adaptive else {}
    available={}
    promises=[]
    for c in bank:
        cid=c['id']
        if cid in history:
            continue
        missing=[s for s in c['parts'] if s not in history]
        if len(missing)+1>left:
            continue
        pred,odds,n=forecast(c,bank,observed)
        value,reasons=_score(c,pred,odds,n,intent,observed,left,budget)
        if missing:
            promises.append((value/(1+len(missing)),missing,cid))
        else:
            available[cid]=dict(candidate=cid,utility=value,reasons=reasons,**pred)
    if not available:
        return None
    # Credit a new observation for the best joint design it could unlock.
    for credit,missing,cid in promises:
        for s in missing:
            row=available[s]
            if credit>row['utility']:
                row['utility']=credit
                row['unlock']=cid
    ordered=sorted(available.values(),key=lambda x:(-x['utility'],x['candidate']))
    top=ordered[0]
    c=bank[top['candidate']]
    top.update(edits=c['edits'],prior=c['prior'],index=len(history)+1,observed_until=len(observed),
               alternatives=[dict(candidate=r['candidate'],utility=r['utility']) for r in ordered[1:4]])
    return top
