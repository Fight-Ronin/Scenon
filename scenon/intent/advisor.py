"""Design review against verified GLB previews. Never changes a journal."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from . import session, value_brief
from .contextual import recommend, revise


def review(folder, intent, journal=None, answers=()):
    folder = Path(folder)
    report = session._read(folder/'offers.json')
    scene = session._read(folder/'scene.json')
    inspection = session._read(folder/'inspection.json')
    if not inspection.get('ok') or scene['run']!=report['run']:
        raise ValueError('Mismatched or unverified portfolio')
    verified = {c['id']:c for c in report['options'] if c['id'] in report['show']}
    if verified.keys()!={o['id'] for o in scene['options']}:
        raise ValueError('Different offer set')
    for o in scene['options']:
        item = verified[o['id']]
        if (o['wins']!=item['wins'] or o['owners']!=item['owners']
                or o['grants']!=len(item['requests']) or o['id'] not in inspection['worlds']):
            raise ValueError('Modified preview')
    bound = deepcopy(intent)
    revision = 0
    if journal:
        state = session.apply(folder,journal)
        revision = state['revision']
        if isinstance(bound,dict) and isinstance(bound.get('protect',[]),list):
            bound['protect'] = list(dict.fromkeys(bound.get('protect',[])+state['refused']))
    history = []
    for answer in answers:
        turn = revise(scene,bound,answer)
        history.append(turn)
        bound = turn['intent']
    decision = recommend(scene,bound)
    result = dict(run=report['run'],intent=bound,history=history,decision=decision)
    key = decision['option']
    if key is not None:
        session._validate(folder,report,key)
        result['review_only'] = session.request(report,key,revision)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path)
    p.add_argument('--journal',type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--intent',type=Path,help='Structured preferences JSON')
    source.add_argument('--text',help='Text of the brief. Supply --proposal or opt in with --agent.')
    p.add_argument('--proposal',type=Path,help='Agent interpretation with literal evidence')
    p.add_argument('--agent',action='store_true',help='Send message and scene labels, links and jobs to Codex')
    p.add_argument('--answer',action='append',default=[],help='Choose one offered priority, repeatable')
    p.add_argument('--draft',type=Path,help='New response file for review. Does not approve.')
    args = p.parse_args()
    source_info = None
    if args.intent:
        if args.proposal or args.agent:
            p.error('Use --intent alone')
        intent = session._read(args.intent)
    else:
        if bool(args.proposal)==args.agent:
            p.error('Select either --proposal or --agent')
        scene = session._read(args.case/'scene.json')
        proposal = value_brief.ask(scene,args.text) if args.agent else session._read(args.proposal)
        interpreted = value_brief.interpret(scene,args.text,proposal)
        if interpreted['status']=='clarify' and 'evidence' not in interpreted:
            print(json.dumps(interpreted,ensure_ascii=False,indent=2))
            return 2
        intent = proposal['intent']
        source_info = dict(text=args.text, proposal=proposal)
    result = review(args.case,intent,args.journal,args.answer)
    if source_info:
        result['source'] = source_info
    if args.draft and 'review_only' in result:
        with args.draft.open('x',encoding='utf8') as out:
            json.dump(result['review_only'],out,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['decision']['option'] is not None else 2


if __name__=='__main__':
    raise SystemExit(main())
