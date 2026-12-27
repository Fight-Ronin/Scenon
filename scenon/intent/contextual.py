"""Choose among previously verified actions. A suggestion grants no rights."""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
from heapq import heappush, heappop
from math import isfinite

AXES = ('permission', 'editable', 'visual', 'fidelity', 'story', 'usability')
NAMES = dict(permission='减少新增授权', editable='减少编辑牵连', visual='保持镜头构图',
             fidelity='保留实扫几何', story='保护叙事重点及其关联物件', usability='恢复更多活动')
STRENGTH = {'support': .75, 'mount': .8, 'adjacent': .18}


def _number(v):
    return type(v) in (float, int) and isfinite(v) and v >= 0


def _strings(v):
    return isinstance(v,list) and all(isinstance(x,str) and x for x in v) and len(set(v))==len(v)


def _edges(scene):
    graph = {k:{} for k in scene['objects']}
    for a,b,kind in scene['links']:
        if a == b or a not in graph or b not in graph or kind not in STRENGTH:
            raise ValueError('Invalid scene relation')
        old = graph[a].get(b)
        if not old or STRENGTH[old] < STRENGTH[kind]:
            graph[a][b] = graph[b][a] = kind
    return graph


def influence(graph, anchors):
    """Strongest path from any anchor. Parallel evidence and cycles do not add votes."""
    queue, paths = [], {}
    for uid in anchors:
        heappush(queue, (-1., uid, (uid,)))
    while queue:
        negative, uid, path = heappop(queue)
        if uid in paths:
            continue
        paths[uid] = dict(strength=-negative, path=list(path))
        for other, kind in graph[uid].items():
            if other not in paths and -negative * STRENGTH[kind] >= .10:
                heappush(queue,(negative*STRENGTH[kind], other, path+(other,)))
    return paths


def _clarify(q, **details):
    return dict(status='clarify',option=None,questions=[q],**details)


def _evidence(graph, objects, influence_map, item):
    owners = set(item['owners'])
    exposed = defaultdict(float)
    for uid in owners:
        for other, kind in graph[uid].items():
            if other not in owners:
                exposed[other] = max(exposed[other],STRENGTH[kind])
    links = [influence_map[u] for u in sorted(owners) if u in influence_map]
    # Compare strongest disturbance first. Count each external neighbour once.
    story = max((p['strength'] for p in links),default=0.)
    scores = dict(visual=item['visual'], fidelity=item['fidelity'], story=round(story,10),
                  editable=round(len(owners)+sum(sorted(exposed.values())),10),
                  permission=item['grants'], usability=-len(item['wins']))
    return dict(id=item['id'], values=scores, owners=sorted(owners), wins=item['wins'],
                paths=links, neighbours=dict(sorted(exposed.items())),
                exposure=sum(objects[u].get('visibility',0.) for u in sorted(owners)))


def _frontier(rows, axes):
    def dominates(a,b):
        diffs = [a['values'][k]-b['values'][k] for k in axes]
        return all(v<=0 for v in diffs) and any(v<0 for v in diffs)
    return [b for b in rows if not any(dominates(a,b) for a in rows)]


def recommend(scene, intent):
    """Apply hard constraints first. Report unresolved value conflicts instead of guessing."""
    if not isinstance(intent,dict) or set(intent)-{'gain','required','protect','anchors','priority'}:
        return _clarify('请明确需要恢复的活动、保留范围和偏好。')
    goal = intent.get('gain',1)
    priority = intent.get('priority',[])
    anchors = intent.get('anchors',[])
    protect = intent.get('protect',[])
    required = intent.get('required',[])
    if (type(goal) is not int or goal<0 or not all(map(_strings,(priority,anchors,protect,required)))
            or not set(priority)<=set(AXES)):
        return _clarify('请确认目标数量、优先顺序和对象列表。')
    objects = scene['objects']
    missing = (set(protect)|set(anchors))-objects.keys()
    if missing:
        return _clarify('以下标识未绑定，请重新选择物件。'+'、'.join(sorted(missing)))
    if 'story' in priority and not anchors:
        return _clarify('哪些物件承载了希望保留的故事或记忆？')
    graph = _edges(scene)
    paths = influence(graph,anchors)
    axes = [k for k in AXES if k!='story' or anchors]
    feasible, rejected, ids = [], {}, set()
    for c in scene['options']:
        key = c['id']
        if (not isinstance(key,str) or not key or key in ids or not _strings(c['wins'])
                or not _strings(c['owners']) or not set(c['owners'])<=objects.keys()
                or type(c['grants']) is not int or c['grants']<0):
            raise ValueError('Unbound candidate or duplicate identity')
        ids.add(key)
        reasons = []
        if len(c['wins'])<goal:
            reasons.append('gain')
        if not set(required)<=set(c['wins']):
            reasons.append('required')
        if set(protect).intersection(c['owners']):
            reasons.append('protected')
        if reasons:
            rejected[key] = reasons
            continue
        if not all(_number(c.get(k)) for k in ('visual','fidelity')):
            return _clarify('方案缺少视觉或空间证据，请补充观测。')
        feasible.append(_evidence(graph,objects,paths,c))
    details = dict(rejected=rejected, evidence=feasible, influences=paths, priority=priority)
    if not feasible:
        return dict(status='unmet',option=None,questions=[],**details)
    # Only explicit preferences may break a real trade-off.
    tied = feasible
    for axis in priority:
        best = min(r['values'][axis] for r in tied)
        tied = [r for r in tied if r['values'][axis]==best]
    frontier = _frontier(tied,axes)
    details['frontier'] = [r['id'] for r in frontier]
    if len(frontier)>1:
        varying = [k for k in axes if len({r['values'][k] for r in frontier})>1]
        if varying:
            choices = []
            for k in varying:
                best = min(frontier,key=lambda r:r['values'][k])
                if best['id'] not in [x['option'] for x in choices]:
                    choices.append(dict(axis=k,option=best['id'],owners=best['owners'],
                                        wins=len(best['wins']),label=NAMES[k]))
            prompt = '，还是'.join(f"{c['label']}（{c['option']}，新增 {c['wins']} 项）" for c in choices[:2])
            return _clarify('您更希望'+prompt+'？',choices=choices,**details)
        if len({(tuple(r['owners']),tuple(sorted(r['wins']))) for r in frontier})>1:
            return _clarify('这些方案的指标相同，但对象或活动不同。需要保留哪件物品或恢复哪项任务？',**details)
    winner = min(frontier,key=lambda r:r['id'])
    details['comparisons'] = {}
    for other in feasible:
        if other is winner:
            continue
        diffs = {k:winner['values'][k]-other['values'][k] for k in axes}
        details['comparisons'][other['id']] = dict(
            better=[k for k,v in diffs.items() if v<0], worse=[k for k,v in diffs.items() if v>0],
            forsaken=sorted(set(other['wins'])-set(winner['wins'])))
    return dict(status='recommend',option=winner['id'],questions=[],**details)


def revise(scene, intent, answer):
    """Respond to a clarification without widening any lock or granting an edit."""
    current = recommend(scene,intent)
    if current['status']!='clarify' or answer not in {c['axis'] for c in current.get('choices',[])}:
        raise ValueError('Answer does not resolve an open comparison')
    amended = deepcopy(intent)
    amended.setdefault('priority',[]).append(answer)
    return dict(previous=intent,question=current['questions'][0],answer=answer,
                intent=amended,result=recommend(scene,amended))
