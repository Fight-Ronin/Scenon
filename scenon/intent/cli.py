"""Compile a proposal for a reconstruction or project material layers into World Studio."""
import argparse
import json
from pathlib import Path

from scenon.core.json_io import read
from . import compile_brief, decide, paint


def inventory(doc):
    if 'room' in doc and 'rig' in doc:
        from scenon.world.validation import validate
        validate(doc)
        return {n['id']: dict(label=n['asset']) for n in doc['room']['instances']}
    if not isinstance(doc, dict) or not all(isinstance(v, dict) and isinstance(v.get('label'), str)
                                             for v in doc.values()):
        raise ValueError('Expected a World design or a mapping of IDs to labelled objects')
    return doc


def materialize(doc, brief):
    """Material-only preview for two document formats. No structural edits or rig changes."""
    if brief['status'] != 'ready' or set(inventory(doc)) != set(brief['objects']):
        raise ValueError('Unresolved intent or inventory changed')
    if any('usability' in p['goals'] or p['focus'] != 'all' for p in brief['objects'].values()):
        raise ValueError('Activity requests require the simulation adapter. Compile without --paint.')
    if 'room' not in doc or 'rig' not in doc:
        return paint(brief, doc)
    from scenon.world.mixer import apply_local
    layers = []
    palettes = {'warm': ['#e9b474','#754439','#fff1cd','#b45e43','#566477','#df935c'],
                'cool': ['#66a3ac','#354066','#deedf6','#8382b2','#36838f','#dcbb85']}
    for name, colors in palettes.items():
        ids = [uid for uid, p in brief['objects'].items() if p['style'] == name and
               decide(brief, dict(kind='paint', uids=[uid]))['allowed']]
        if not ids:
            continue
        profile = dict(form='square', roughness=.77, detail=.68, energy=.9, contrast=1.08,
                       palette=colors, key=colors[2], fill=colors[1], glow=colors[5],
                       rationale='Designer palette ' + name, tile=[[0,25,100,75,4,0]])
        layers.append(dict(ids=ids, profile=profile, geometry=0, material=.9))
    return apply_local(doc, doc, layers)


def configure(parser):
    parser.add_argument('scene', type=Path, help='Object inventory or World design JSON')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text', help='Design brief in English or Chinese')
    source.add_argument('--rules', type=Path, help='Structured proposal JSON')
    source.add_argument('--accept', type=Path, help='Accept a reviewed agent draft on the same inventory')
    parser.add_argument('--agent', action='store_true', help='Ask Codex for a review draft using text and inventory labels')
    parser.add_argument('--select', action='append', help='Selected object ID, repeatable')
    parser.add_argument('--regions', type=Path, help='JSON mapping of named regions to object IDs')
    parser.add_argument('--output', type=Path, help='New file for the resolved brief, defaults to stdout')
    parser.add_argument('--paint', type=Path, help='New design JSON for a palette-only request')
    parser.set_defaults(run=run)
    return parser


def run(args):
    try:
        doc = read(args.scene)
        from . import agent
        objects = inventory(doc)
        regions = read(args.regions) if args.regions else {}
        if args.agent:
            if not args.text or args.paint:
                raise ValueError('Use --agent with --text and review before painting')
            brief = agent.propose(agent.request(args.text, objects, args.select, regions))
        elif args.accept:
            draft = read(args.accept)
            context = agent.request(draft['context']['text'], objects, args.select, regions)
            brief = agent.approve(context, draft)
        else:
            proposal = read(args.rules) if args.rules else args.text
            brief = compile_brief(proposal, objects, args.select, regions)
        files = {}
        if args.output:
            files[args.output] = brief
        if args.paint and brief['status'] == 'ready':
            if args.output and args.paint.resolve() == args.output.resolve():
                raise ValueError('Use different files for the brief and the design')
            files[args.paint] = materialize(doc, brief)
        for dest in files:
            if dest.exists() or not dest.parent.is_dir():
                raise ValueError(f'Provide a new filename in an existing directory for {dest}')
        for dest, value in files.items():
            data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
            with dest.open('x', encoding='utf8') as f:
                f.write(data + '\n')
        if not args.output:
            print(json.dumps(brief, ensure_ascii=False, indent=2, allow_nan=False))
        elif brief['questions']:
            print(*brief['questions'], sep='\n')
        return 2 if brief['status'] == 'clarify' else 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f'Intent error — {exc}') from exc


def main():
    return run(configure(argparse.ArgumentParser()).parse_args())
