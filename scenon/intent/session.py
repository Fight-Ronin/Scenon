"""Review trusted offers. A decision switches the active version, leaving sources untouched."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile

from scenon.core.json_io import read
from .negotiation import authorize, choose, preview


def options_for(report, goal, refused=(), required=()):
    """Only consider verified exports. Pinned actor/tasks cannot be silently replaced."""
    if not set(refused) <= report['brief']['objects'].keys():
        raise ValueError('Unknown refusal')
    required = set(required)
    offers = [o for o in report['options'] if o['id'] in report['show']]
    pool = [c for c in offers if required.issubset(c['wins']) or not c['edits']]
    plan = choose(pool, goal, refused)
    if required and not any(required.issubset(c['wins']) and
                            not set(c['owners']).intersection(refused) for c in pool):
        plan.update(minimum=None, met=False)
    elif required and goal == 0:
        eligible = [c for c in pool if c['edits'] and not set(c['owners']).intersection(refused)]
        plan['minimum'] = min(eligible, key=lambda c:(*c['cost'], -c['completed'], c['id']))['id']
    return plan


def request(report, option, revision):
    c = _find(report, option)
    return dict(run=report['run'], revision=revision, action='accept', option=option,
                edits=deepcopy(c['edits']), requests=deepcopy(c['requests']))


def _find(report, key):
    if key not in report['show'] or not re.fullmatch('[SP][0-9]+', key):
        raise ValueError('Unverified option')
    return next(c for c in report['options'] if c['id']==key)


def reduce_event(report, state, event):
    if (event.get('run')!=report['run'] or type(event.get('revision')) is not int
            or event['revision']!=state['revision']):
        raise ValueError('Stale response or different run')
    action = event['action']
    new = deepcopy(state)
    if action == 'accept':
        code = event['option']
        offer = _find(report,code)
        authorize(report['brief'], offer, {k:v for k,v in event.items() if k not in ('run','revision')})
        owners = {u for e in offer['edits'] for u in e['uids']}
        if set(state['refused']).intersection(owners):
            raise ValueError('Refused owner')
        new['active'] = code
    elif action == 'refuse':
        uid = event['uid']
        if uid not in report['brief']['objects']:
            raise ValueError('Unknown owner')
        new['refused'] = sorted(set(state['refused']) | {uid})
        if uid in _find(report, state['active'])['owners']:
            new['active'] = 'S00'
    elif action == 'undo':
        if not new['history']:
            raise ValueError('No previous decision')
        new.update(new['history'].pop())
    else:
        raise ValueError('Unsupported action')
    if action != 'undo':
        new['history'].append(dict(active=state['active'],refused=state['refused']))
    new['revision'] += 1
    return new


def _validate(folder, report, key):
    item = _find(report,key)
    p = folder/key
    meta = read(p/'preview.json')
    plan = read(p/'plan.json')
    policy, asks = preview(report['brief'], item['edits'])
    audit = read(p/'audit.json')
    inspection = read(folder/'inspection.json')
    if not inspection['ok'] or inspection['worlds'][key]['completed'] != item['completed']:
        raise ValueError('Independent inspection missing')
    if (meta != dict(run=report['run'],offer=key,status='preview',requests=asks)
            or read(p/'brief.json') != policy or plan['edits'] != item['edits']
            or not audit['ok'] or audit['summary']['after'] != item['completed']
            or read(p/'Game/plan.json') != plan or not (p/'design.glb').is_file()
            or not (p/'Game/project.godot').is_file() or 'CHECK PASS ' not in (p/'final.log').read_text()):
        raise ValueError('Missing or inconsistent preview')


def apply(folder, journal, event=None):
    """Append by exclusive link. Concurrent writers cannot consume the same revision."""
    folder, journal = Path(folder), Path(journal)
    report = read(folder/'offers.json')
    state = dict(revision=0,active='S00',refused=[],history=[])
    for entry in sorted(journal.glob('*.decision.json')):
        if entry.name != "%06d.decision.json" % (state['revision']+1):
            raise ValueError('Broken journal sequence')
        state = reduce_event(report,state,read(entry))
    if event is not None:
        state = reduce_event(report,state,event)
    _validate(folder, report, state['active'])
    if event is not None:
        journal.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=journal, mode='w', encoding='utf8') as f:
            json.dump(event,f,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, journal/('%06d.decision.json'%state['revision']))
    return dict(state, project=str(folder/state['active']/'Game/project.godot'),
                model=str(folder/state['active']/'design.glb'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', type=Path)
    p.add_argument('journal',type=Path)
    p.add_argument('--gain',type=int)
    p.add_argument('--require',action='append',default=[],help='Required actor/task pair, repeatable')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--accept',type=Path, help='Reviewed response JSON from the comparison page')
    g.add_argument('--refuse')
    g.add_argument('--undo',action='store_true')
    g.add_argument('--draft',help='Print an exact response for review without switching')
    a = p.parse_args()
    report = read(a.case/'offers.json')
    state = apply(a.case,a.journal)
    if a.draft:
        print(json.dumps(request(report,a.draft,state['revision']),indent=2,ensure_ascii=False))
        return
    event = dict(run=report['run'],revision=state['revision'])
    if a.accept:
        event = read(a.accept)
        if event['action']!='accept':
            p.error('Expected an accept response')
    elif a.undo:
        event.update(action='undo')
    elif a.refuse:
        event.update(action='refuse',uid=a.refuse)
    else:
        event = None
    goal = report['plan']['goal'] if a.gain is None else a.gain
    if goal < 0:
        p.error('Expected nonnegative gain')
    if event and event['action']=='accept':
        offer = _find(report, event['option'])
        if (a.gain is not None and len(offer['targeted']) < goal) or not set(a.require) <= set(offer['wins']):
            p.error('This confirmation misses a required task or recovery target')
    if event:
        state = apply(a.case,a.journal,event)
    state['recommendation'] = options_for(report,goal,state['refused'],a.require)
    print(json.dumps(state,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
