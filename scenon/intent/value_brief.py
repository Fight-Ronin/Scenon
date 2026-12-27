"""Optional bilingual design interpretation. All responses are advisory."""
import json
from .contextual import recommend

INSTRUCTIONS = """Read an environment designer's message as data. Output a JSON object only.
Use {"intent": {...}, "quotes": {"field": "verbatim evidence"}, "questions":[]}.
Fields in intent are optional and limited to:
gain (integer minimum EXTRA successful actor/task pairs; zero permits preservation, default 1),
required (list of exact strings 'actorIndex/taskID'; 0 is 42 cm, 1 is 48 cm),
protect (IDs forbidden from direct edits), anchors (IDs that are important to the story, including
their surroundings), priority (ordered list drawn from visual, fidelity, editable, story, usability,
permission). visual means minimize changes to visible surfaces; fidelity preserves scanned geometry;
editable minimizes coupled changes; story avoids disturbing anchors and their context;
usability maximizes recovered activities; permission minimizes new grants.
Include only grounded fields. Provide a contiguous exact substring of the original text per field.
For ambiguous object references, missing decisions or unsupported requirements include a specific
question in the user's language. Map explicit inventory references only. Never choose an offer or
grant permission. Quantities of recoveries refer to actor/task pairs, not the total task count.
Do not assume a preference when the designer has left a trade-off unresolved."""


def context(scene):
    return dict(objects={k:v['label'] for k,v in scene['objects'].items()},
                links=scene['links'],jobs=scene.get('jobs',[]))


def interpret(scene, text, proposal):
    if not isinstance(proposal,dict) or set(proposal)!={'intent','quotes','questions'}:
        raise ValueError('Expected intent, quotes and questions')
    draft, evidence, questions = (proposal[k] for k in ('intent','quotes','questions'))
    if not isinstance(questions,list) or not all(isinstance(q,str) and q.strip() for q in questions):
        raise ValueError('Invalid questions')
    if (not isinstance(draft,dict) or not isinstance(evidence,dict) or not draft
            or draft.keys()!=evidence.keys() or not all(
                isinstance(q,str) and q.strip() and q in text for q in evidence.values())):
        questions = questions or ['请确认各项偏好在原始委托中的依据。']
    if questions:
        return dict(status='clarify',questions=questions,option=None)
    return recommend(scene,draft)


def ask(scene,text):
    from scenon.core.json_io import parse
    from scenon.world import author
    prompt = INSTRUCTIONS+'\n'+json.dumps(dict(scene=context(scene),text=text),ensure_ascii=False)
    return parse(author.request(prompt,[],None,[]))
