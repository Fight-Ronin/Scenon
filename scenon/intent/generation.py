"""Compile a structured contextual brief before any geometry has been proposed."""
from math import dist, isfinite

from .contextual import AXES, _edges, influence

DIRECTIONS = ('visual', 'space', 'activity')
POLICIES = dict(visual=['visual','fidelity','editable','permission','usability'],
                space=['fidelity','editable','permission','usability','visual'],
                activity=['usability','permission','visual','editable','fidelity'])


def compile_directions(scene, intent):
    """A missing leading objective keeps all three alternatives open."""
    if not isinstance(intent, dict) or set(intent)-{'priority','anchors','protect','gain','required'}:
        raise ValueError('Invalid design intent')
    gain = intent.get('gain', 1)
    if type(gain) is not int or gain < 0:
        raise ValueError('Expected nonnegative gain')
    objects = scene['objects']
    for key, domain in [('priority', AXES), ('protect', objects), ('anchors', objects),
                        ('required', scene['tasks'])]:
        values = intent.get(key, [])
        if (not isinstance(values, list) or not all(isinstance(u,str) and u in domain for u in values)
                or len(set(values)) != len(values)):
            raise ValueError('Unresolved '+key)
    priority = intent.get('priority', [])
    anchors = intent.get('anchors', [])
    if 'story' in priority and not anchors:
        raise ValueError('Missing story anchor')
    graph = _edges(scene)
    paths = influence(graph, anchors)
    pressure = {}
    for uid, obj in objects.items():
        exposure = obj['visibility']
        if not isfinite(exposure) or not 0 <= exposure <= 1:
            raise ValueError('Bad exposure')
        pressure[uid] = dict(visible=exposure, links=len(graph[uid]),
                             story=paths.get(uid, {}).get('strength', 0.))
    mapping = dict(visual='visual', story='visual', fidelity='space', usability='activity')
    first = next((mapping[k] for k in priority if k in mapping), None)
    return [dict(intent, gain=gain, direction=k, pressure=pressure, paths=paths)
            for k in ([first] if first else DIRECTIONS)]


def allowed(spec, edits):
    return not set(spec.get('protect', [])).intersection(u for e in edits for u in e['uids'])


def priority_key(spec, bundle, grants, misses):
    """Lower sorts first. Required work precedes any soft design preference."""
    owners = {u for e in bundle for u in e['uids']}
    touched = [spec['pressure'][u] for u in sorted(owners)]
    tasks = {k for e in bundle for k in e['targets']}
    urgency = -sum(k.partition('/')[2] in tasks for k in spec.get('required', []) if k in misses)
    count = -sum(k.partition('/')[2] in tasks for k in misses)
    weight = -max(e['priority'] for e in bundle)
    coupling = sum(1+p['links'] for p in touched)
    exposure = sum(p['visible'] for p in touched)
    risk = max(p['story'] for p in touched)
    shift = sum(len(e['uids'])*dist(e['delta'], (0,0,0)) for e in bundle)
    flips = sum(bool(e.get('params',{}).get('flip')) for e in bundle)
    # Disturbance is a proposal prior. Final choices use the actual projected mesh.
    burden = exposure*(1 + flips + shift) + .002*coupling
    key = dict(visual=(flips,burden,grants,weight,count),
               space=(not any(e['kind']=='access' for e in bundle),grants,shift,flips,coupling,weight),
               activity=(count,weight,grants,coupling))[spec['direction']]
    # Only an explicitly requested story priority can outweigh other goals.
    # The benchmark profiles have a single leading design prior without anchors.
    axes = spec.get('priority', [])
    if 'story' in axes or axes[:1] in (['permission'], ['editable']):
        terms = dict(permission=grants, editable=coupling, story=risk, visual=(flips,burden),
                     fidelity=(shift,flips), usability=count)
        return (urgency,tuple(terms[p] for p in axes),key)
    return (urgency,key)


def grounded_request(scene, text, proposal):
    """Accept a 6.3 language draft before creating worlds. No implicit consent."""
    from .value_brief import interpret
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected the original designer brief')
    # There are no offers yet. Only the language/schema checks apply here.
    checked = interpret(dict(scene, options=[]), text, proposal)
    if checked['status']=='clarify':
        raise ValueError(' '.join(checked['questions']))
    compile_directions(scene, proposal['intent'])
    return proposal['intent']
