"""Offline reader for bilingual, clause-based design briefs.

Interpretation emits proposals with verbatim evidence. The caller must resolve
all questions and validate scopes and permissions before executing anything.
No object IDs, region names or permissions are inferred from a design goal.
"""
from __future__ import annotations

import math
import re

_FLAGS = re.IGNORECASE | re.ASCII


class _Unclear(ValueError):
    pass


def _has(pattern, text):
    return re.search(pattern, text, _FLAGS) is not None


def _clauses(text):
    # Keep decimal points in distances. Quotes are slices of the original.
    split = r"[,，。；;!！\n]+|\.(?!\d)|但是|但|不过|然而|\b(?:but|however)\b"
    for part in re.split(split, text, flags=_FLAGS):
        if part.strip():
            yield part.strip()


# Recognition does not imply that a category exists in a particular scene.
_CATEGORY = {
    "cabinet": r"(?:橱|櫥|储物|收纳|衣|书|餐边)?[柜櫃][子体]?|\b(?:cabinet|cupboard)s?\b",
    "stool": r"凳子?|\bstools?\b",
    "chair": r"(?:座|餐)?椅子?|\bchairs?\b",
    "table": r"(?:餐|书)?桌子?|\btables?\b",
    "sofa": r"沙发|沙發|\b(?:sofas?|couch(?:es)?)\b",
    "wall": r"[墙牆](?:面|体|壁)?|\bwalls?\b",
    "door": r"门|\bdoors?\b",
    "window": r"窗户|\bwindows?\b",
    "architecture": r"建筑|\barchitecture\b",
    "ceiling": r"天花板|\bceiling\b",
    "floor": r"地板|地面|\bfloors?\b",
    "bed": r"床|\bbeds?\b",
    "sink": r"水槽|水池|洗手池|\bsinks?\b",
    "stove": r"灶台?|\bstoves?\b",
    "refrigerator": r"冰箱|\b(?:fridge|refrigerator)s?\b",
    "oven": r"烤箱|\bovens?\b",
    "dishwasher": r"洗碗机|\bdishwashers?\b",
    "shelf": r"架子|置物架|书架|\b(?:shelf|shelves)\b",
}
_ALL = r"全局|全场景|整间|整屋|全屋|整个(?:房间|场景|空间)|默认|\b(?:global(?:ly)?|everywhere|whole (?:room|scene)|default)\b"
_SELECTED = r"选中|选区|所选|圈选|选择区(?:域)?|\b(?:selected|selection|highlighted)\b"
_REGION = r"@([A-Za-z0-9_\u3400-\u9fff][A-Za-z0-9_\u3400-\u9fff-]*?)(?=采用|使用|设为|保持|保留|锁定|不变|不动|最多|优先|$|[^A-Za-z0-9_\u3400-\u9fff-])"
_IDENTIFIER = r"(?<![A-Za-z0-9_])([A-Za-z]\d{2,}(?:P\d+)?)(?![A-Za-z0-9_])"


def _scope(text):
    regions = re.findall(_REGION, text)
    ids = re.findall(_IDENTIFIER, text, _FLAGS)
    body = re.sub(_REGION + '|' + _IDENTIFIER, ' ', text, flags=_FLAGS)
    selected = _has(_SELECTED, body)
    local = (['region:' + r for r in regions] + ['id:' + i.upper() for i in ids]
             + (['selection'] if selected else []))
    categories = ['class:' + k for k in _keys(_CATEGORY, body)]
    if ('@' in body or _has(r"除|其余|另外的|\b(?:except|excluding|unless|other|rest of)\b", body)
            or (len(local) + len(categories) > 0 and _has(_ALL, body))
            or (bool(ids) + selected + bool(regions) > 1)
            or (categories and local)
            or (not local and _has(r"范围|区域|分区|当前|\b(?:area|region|zone|current)\b", body))):
        raise _Unclear('请将全局规则和每个局部例外分开指定')
    if _has(r"窗边|靠窗|旁边|角落|左边|右边|后厨|这[个张把些]|那[个张把些]|标志性|"
            r"\b(?:near|next to|beside|by the|leftmost|rightmost|that|this|those|these|them)\b", body) and not local:
        raise _Unclear('请用物件 ID、选区或 @分区名 指明位置')
    return list(dict.fromkeys(local or categories or ['*'])), body


_ROLES = {
    'A': r"忠实(?:还原|重建)|还原助手|重建助手|\breconstruction assistant\b|\bfaithful reconstruction\b",
    'B': r"环境美术(?:师)?|\benvironment(?:al)? art(?:ist)?\b",
    'C': r"世界设计(?:师)?|\bworld design(?:er)?\b",
}
_STYLE = {
    'warm': r"暖色(?:调|系)?|暖调|暖光|温暖|温馨|暖一点|\b(?:warm(?:er)?|co[sz]y)\b",
    'cool': r"冷色(?:调|系)?|冷调|冷光|清冷|冷一点|\bcool(?:er)?\b",
    'original': r"原色|原(?:来|始)?的?色(?:彩|调)|\boriginal (?:colou?rs?|palette)\b",
}
_FOCUS = {
    'drawer': r"抽屉|抽屜|\bdrawers?\b",
    'counter': r"台面|檯面|操作台|工作台|吧台|\b(?:counters?|countertops?|worktops?)\b",
    'all': r"全部任务|所有活动|\ball (?:tasks|activities)\b",
}
_GOALS = {
    'visual': r"视觉|颜值|画面|美观|好看|美术质量|\b(?:visuals?|aesthetics?|appearance|looks)\b",
    'fidelity': r"保真度?|还原度|空间真实|贴近实扫|尊重原貌|\b(?:fidelity|authenticity|faithfulness)\b",
    'editable': r"可编辑|易于编辑|方便修改|独立编辑|可拆分|自由(?:摆放|布置)|\b(?:editability|editable|easy to edit|modular)\b",
    'usability': r"可用|易用|好用|能用|操作性|实用|好拿|取放|取物|可玩|玩法|使用效率|通行|拿取|能打开|打开|"
                 r"\b(?:usability|usable|functional(?:ity)?|gameplay|accessibility|accessible|retriev(?:e|al)|reach(?:ability)?|pickup|pick up|operate|open)\b",
}
_LOCK = {
    'layout': r"布局|位置|摆位|摆放|挪动?|平移|移动|位移|搬动|\b(?:moves?|moving|moved|movement|displacement|relocate|layout|placement|positions?|locations?|rearrange(?:ment)?)\b",
    'geometry': r"几何|形体|造型|形状|尺寸|结构|模型|\b(?:geometry|shape|structure|size|dimensions|model)\b",
    'appearance': r"外观|材质|配色|颜色|色彩|贴图|\b(?:appearance|materials?|palette|colou?rs?|textures?|(?:re)?paint)\b",
    'mechanism': r"机构|机关|开合|开启方向|开口方向|铰链|机械|\b(?:mechanisms?|hinges?|motion|opening direction)\b",
}
_PROTECT = (r"锁定?|固定|保留|保持|保护|冻结|不变|不动|原样|原封|禁止|不得|不能|不许|不要|不允许|别|不改|不挪|不移动|"
            r"不可|\b(?:lock(?:ed)?|freeze|preserve|protect|keep|unchanged|untouched|fixed|no|not|never|cannot|don't|can't|mustn't|leave|as is|stay)\b")
_LIMIT = (r"最多|不(?:得|能|要)?超过|限制|上限|以内|至多|不大于|≤|<=|"
          r"\b(?:max(?:imum)?|at most|up to|no more than|within|limit(?:ed)?|under|no further than)\b")
_DIST = r"(?<![\w.+-])(\d+(?:\.\d+)?|\.\d+)\s*(毫米|厘米|公分|米|mm|cm|m|millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?)(?![a-z])"

# Consume known vocabulary and grammar words only. In particular an unknown
# object name next to a valid tier must never become a whole-scene permission.
_WORDS = (
    r"场景|房间|整体|整个|所有|全部|全体|物件|物体|对象|资产|区域|范围|分区|当前|"
    r"设计|创作|权限|层级|级别|等级|级|模式|方案|采用|使用|切换|指定|给予|设定|设置|设为|开启|允许|可以|按|用|"
    r"优先级?|首先|其次|第一|第二|第三|第四|重点|首要|目标|保证|确保|强调|改善|优化|提升|提高|考虑|关注|希望|尽量|尽可能|更|游戏|性|质量|"
    r"任务|活动|操作|东西|物品|方便|容易|顺畅|能|顺利|从|上|里|中|"
    r"动画|卡通|动漫|二次元|风格|风|渲染|色调|调色|色系|氛围|感觉|改成|调成|做成|变成|"
    r"原来|原始|现有|原地|任何|改动|改变|修改|调整|改|动|碰|保留|距离|幅度|最大|"
    r"以及|并且|然后|再|并|且|和|与|及|都|要|以|为|对|是|给|的|请|把|将|让|到|在|我|"
    r"\b(?:[abc]|the|an|all|every|entire|scene|room|zone|region|area|objects?|items?|assets?|current|"
    r"mode|authority|tier|level|use|set|grant|allow|as|by|for|to|on|of|in|from|is|be|with|and|then|also|ahead|"
    r"prioriti[sz]e|focus|priority|first|second|third|last|prefer|ensure|improve|optimi[sz]e|better|more|quality|"
    r"easy|easier|access|task|activity|taking|things|make|let|it|look|feel|anime|cartoon|animated|tone|tones|style|"
    r"please|any|anything|everything|do|must|can|may|should|change|alter|modify|touch|original|place|distance)\b"
)
_VOCAB = re.compile("|".join([
    _ALL, _SELECTED, *_CATEGORY.values(), *_ROLES.values(), *_STYLE.values(),
    *_FOCUS.values(), *_GOALS.values(), *_LOCK.values(), _PROTECT, _WORDS,
    r"[\s:：=、&+/()（）‘’“”\-]+",
]), _FLAGS)


def _keys(patterns, body):
    marks = []
    for k, pattern in patterns.items():
        m = re.search(pattern, body, _FLAGS)
        if m:
            marks.append((m.start(), k))
    return [k for _, k in sorted(marks)]


def _unique(values, question):
    if len(set(values)) > 1:
        raise _Unclear(question)
    return next(iter(values), None)


def _role(text):
    roles = _keys(_ROLES, text)
    # 'a' is usually an English article. Only treat it as a tier in
    # unambiguous positions. B/C may precede an English noun.
    for m in re.finditer(r"\b([ABC])\b", text, _FLAGS):
        key = m[1].upper()
        if key == 'A' and _has(r"^\s+[a-z]", text[m.end():]) and not _has(
                r"^\s+(?:[abc]|mode|tier|level|authority|global(?:ly)?|for|and|on)\b", text[m.end():]):
            continue
        roles.append(key)
    return _unique(roles, '请为同一范围指定一种权限等级')


def _limit(body, result):
    hits = re.findall(_DIST, body, _FLAGS)
    if not hits:
        if _has(_LIMIT, body) or _has(r"\d", body):
            raise _Unclear('请用米、厘米或毫米明确最大移动距离')
        return body
    if len(hits) != 1 or not _has(_LOCK['layout'], body) or not _has(_LIMIT, body):
        raise _Unclear('请明确这是移动上限还是要求执行的位移')
    n, unit = hits[0]
    scale = .001 if _has('mm|毫米|milli', unit) else .01 if _has('cm|厘米|公分|centi', unit) else 1.
    distance = float(n) * scale
    if not math.isfinite(distance):
        raise _Unclear('请给出有限的最大移动距离')
    result['max_move_m'] = distance
    return re.sub(_LIMIT + '|' + _DIST, ' ', body, flags=_FLAGS)


def _interpret(fragment):
    text = fragment.replace('’', "'")
    scopes, body = _scope(text)
    if _has(r"解锁|取消|撤销|移除|摧毁|删除|拆掉|新建|加一|不要不|并非|不能不|"
            r"\b(?:unlock|remove|delete|destroy|undo|ignore|instead|maybe|perhaps|possibly)\b", body):
        raise _Unclear('请明确要保留或授权的内容')
    result = {}
    # Negation belongs to the upper bound in these two constructions.
    body = re.sub(r"(?:不得|不能|不要)(移动|挪动?|平移)超过", r"\1最多", body)
    body = re.sub(r"\b(?:do not|don't|cannot|never) move\b(.*?)\bmore than\b",
                  r"move\1at most", body, flags=_FLAGS)
    body = _limit(body, result)
    if _VOCAB.sub('', body):
        raise _Unclear('部分描述未识别，请将对象、等级或限制单独说明')
    authority = _role(body)
    if authority and _has(r"\bit\b", body):
        raise _Unclear('请明确权限范围')
    style = _unique(_keys(_STYLE, body), '请指定一种色调')
    lock = _has(_PROTECT, body)
    domains = _keys(_LOCK, body)
    goals = _keys(_GOALS, body)
    focus = _keys(_FOCUS, body)
    if lock and _has(r"^(?:保持|\bkeep\b)", body.strip()) and (goals or style in ('warm', 'cool')) and not domains:
        lock = _has(_PROTECT, re.sub(r"^(?:保持|\bkeep\b)", "", body.strip(), flags=_FLAGS))
    if focus and 'usability' not in goals and not _has(r"优先|重点|任务|活动|\b(?:priority|prioriti[sz]e|focus|first|tasks?|activities|access)\b", body):
        raise _Unclear('抽屉或台面指取放任务吗？如指物件，请提供其 ID')
    if domains and not (lock or style and domains == ['appearance'] or 'max_move_m' in result):
        raise _Unclear('请明确要保护的属性或移动上限')
    if lock and 'max_move_m' in result:
        raise _Unclear('请明确是锁定位置还是允许有限移动')
    if lock and (authority or style and style != 'original'
                 or style and _has(r"不要用|别用|禁止使用|\b(?:not|don't|never) use\b", body)):
        raise _Unclear('请将禁止项与授权或配色请求分开指定')
    if authority:
        result['authority'] = authority
    if style:
        result['style'] = style
    if len(focus) > 1:
        raise _Unclear('请指定一项优先活动或全部任务')
    if focus and not lock:
        result['focus'] = focus[0]
        if 'usability' not in goals:
            goals.append('usability')
    if lock:
        if 'appearance' in domains:
            goals = [g for g in goals if g != 'visual']
        if goals or _has(r"不(?:要|许|可)?(?:锁|保留|保持)|\b(?:not|never|don't|no) (?:lock|keep|preserve)\b", body):
            raise _Unclear('请明确需要保留的物件属性和目标')
        result['lock'] = domains or (['appearance'] if style == 'original' else ['all'])
    if goals:
        result['goals'] = goals
    if not result:
        raise _Unclear('未识别可执行意图，请说明权限、保留项、活动优先级或色调')
    return scopes, result


def parse(text: str) -> dict:
    """Compile explicit clauses, retaining unknown input as blocking questions."""
    if not isinstance(text, str):
        raise TypeError('Expected a text brief')
    rules, questions = [], []
    for quote in _clauses(text):
        try:
            scopes, values = _interpret(quote)
        except _Unclear as issue:
            questions.append(f'「{quote}」{issue}。')
        else:
            rules.extend(dict(scope=k, quote=quote, set=values.copy()) for k in scopes)
    if not rules and not questions:
        questions.append('请提供设计目标或明确的创作权限。')
    return dict(rules=rules, questions=questions)
