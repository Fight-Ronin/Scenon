"""HTML fragments and split controls for the offline review page."""
from collections import Counter
from html import escape

from ..core.telemetry import HERO_ROUTES, atmosphere_summary, hero_routes


def _tags(items, kind, empty_text):
    if not items:
        return f'<span class="tag muted">{escape(empty_text)}</span>'
    shown = items[:18]
    html = "".join(f'<span class="tag {kind}">{escape(str(uid))}</span>' for uid in shown)
    if len(items) > len(shown):
        html += f'<span class="tag muted">+{len(items) - len(shown)} more</span>'
    return html


def _alive(config):
    atmosphere = atmosphere_summary(config.get("atmosphere") or {})
    rows = config.get("interactions") or []
    if not (atmosphere or rows):
        return ""
    details = ""
    if atmosphere:
        location = "Outdoor" if atmosphere.get("outdoor") else "Indoor"
        colors = "".join(f'<span class="swatch" style="background:{atmosphere[key]}" title="{atmosphere[key]}"></span>'
                         for key in ("color", "secondary_color") if key in atmosphere)
        parameters = "".join(f'<span>{key.title()} <strong>{escape(str(atmosphere.get(key, "—")))}</strong></span>'
                             for key in ("density", "wind", "flicker"))
        details = f"""<div class="meta-line">
          <strong>{escape(str(atmosphere.get("preset", "—")))} {colors}</strong>
          <span class="status-tag">{location}</span>
        </div><div class="meta-line">{parameters}</div>"""
    counts = Counter(row["kind"] for row in rows)
    breakdown = "".join(f'<span>{kind.title()} <strong>{counts[kind]}</strong></span>'
                        for kind in ("lamp", "door", "seat", "inspect"))
    chips = []
    for row in rows[:18]:
        uid, caption = row.get("uid", ""), row.get("caption", "")
        tip = " · ".join(filter(None, (uid, caption)))
        label = row.get("label") or uid
        chips.append(f'<span class="tag edit" title="{escape(tip)}">{escape(row["kind"])} · {escape(label)}</span>')
    if len(rows) > 18:
        chips.append(f'<span class="tag muted">+{len(rows) - 18} more</span>')
    return f"""<section class="plate">
      <h2>Alive World &amp; Interactions <span class="eyebrow">{len(rows)} PROPS</span></h2>
      {details}
      <div class="meta-line">{breakdown}</div><div class="tag-row">{''.join(chips)}</div>
    </section>"""


def _provenance(plan, report):
    if plan is None:
        plan = report.get("hero_routes")
    if plan is None:
        return ""
    routes = hero_routes(plan) if "assets" in plan else plan
    theme = plan.get("theme_id") or report.get("theme_id") or report.get("style_spec_id")
    digest = plan.get("style_spec_sha256") or report.get("style_spec_sha256")
    identity = " · ".join(filter(None, (theme, digest and digest[:12])))
    counts = "".join(f'<div class="meta-line"><code>{key}</code><strong>{int(routes.get(key, 0))}</strong></div>'
                     for key in HERO_ROUTES)
    return f"""<section class="plate">
      <h2>Hero Asset Provenance <span class="eyebrow">{escape(identity)}</span></h2>
      <div class="group-block">{counts}</div>
      <div class="group-block"><span class="eyebrow">Replaced UIDs</span>
        <div class="tag-row">{_tags(routes.get("replaced_uids"), "edit", "None")}</div>
      </div>
    </section>"""


def _edit_plate(edit):
    if not isinstance(edit, dict):
        return ""
    symbols = {"upsert": "+", "move": "→", "rotate": "↻", "remove": "×"}

    def badge(row, refused):
        if not isinstance(row, dict):
            return f"⊘ {row}" if refused else str(row)
        op = str(row.get("op", ""))
        symbol = "⊘" if refused else symbols.get(op, op)
        text = f'{symbol} {row.get("uid", "")}'.strip()
        return f'{text} · {row["reason"]}' if row.get("reason") else text

    details = "".join(f'<span>{label} <strong>{escape(str(edit[key]))}{unit}</strong></span>'
                      for key, label, unit in (("style", "Style", ""), ("theme", "Theme", ""),
                                               ("mood", "Mood", ""), ("elapsed_s", "Elapsed", " s"))
                      if edit.get(key) is not None)
    groups = ""
    for key, kind in (("applied", "edit"), ("rejected", "lock"), ("refused", "refused")):
        if rows := edit.get(key):
            tags = _tags([badge(row, key == "refused") for row in rows], kind, "")
            groups += f"""<div class="group-block"><span class="eyebrow">{key.title()} ({len(rows)})</span>
        <div class="tag-row">{tags}</div></div>"""
    summary = escape(str(edit.get("summary") or ""))
    return f"""<section class="plate" id="edit-summary">
      <h2>Edit Turn Summary</h2>
      <div class="group-block"><span class="eyebrow">Prompt</span>
        <strong>{escape(str(edit.get("prompt") or ""))}</strong>
        <span>{summary}</span></div>
      <div class="meta-line">{details}</div>{groups}
    </section>"""


def thumbnails(frames, disabled):
    return "".join(
        f'<button type="button" class="thumb" data-idx="{i}" onclick="show({i})" '
        f'aria-label="Camera view {i + 1}">'
        f'<img src="{escape(path)}" alt="View {i + 1}" loading="lazy">'
        f'<span>{i + 1:02d}</span></button>' if i not in disabled else
        '<button class="thumb" disabled>Unavailable</button>'
        for i, path in enumerate(frames)
    )


_SPLIT_TOOLS = """<div class="hud-tag split-tools" role="group" aria-label="Comparison mode">
        <button type="button" data-split="50" aria-pressed="true">Compare</button>
        <button type="button" data-split="0" aria-pressed="false">After</button>
        <button type="button" data-split="100" aria-pressed="false">Before</button>
        <input type="range" id="split-range" min="0" max="100" value="50" aria-label="Before and after comparison">
      </div>"""

_SPLIT_JS = """
const stage=document.querySelector('.stage-frame'),range=document.getElementById('split-range'),modes=stage.querySelectorAll('[data-split]');
let mode=50;
function fullImage(){const src=mode===100?BEFORE_FRAMES[current]:FRAMES[current];document.getElementById('full').href=src;document.getElementById('open-full').href=src;}
function setSplit(value){
  const split=Math.max(0,Math.min(100,value));range.value=split;stage.style.setProperty('--split',split+'%');
  const next=split===0||split===100?split:50;if(next===mode)return;mode=next;
  document.getElementById('split-handle').hidden=mode!==50;
  modes.forEach(btn=>btn.setAttribute('aria-pressed',Number(btn.dataset.split)===mode));fullImage();
}
modes.forEach(btn=>btn.addEventListener('click',()=>setSplit(Number(btn.dataset.split))));
range.addEventListener('input',()=>setSplit(range.valueAsNumber));range.addEventListener('keydown',e=>e.stopPropagation());
function drag(e){const r=stage.getBoundingClientRect();setSplit(100*(e.clientX-r.left)/r.width);}
stage.addEventListener('pointerdown',e=>{if(!e.isPrimary||e.button!==0||e.target.closest('button,a,.stage-hud'))return;stage.setPointerCapture(e.pointerId);drag(e);});
stage.addEventListener('pointermove',e=>{if(stage.hasPointerCapture(e.pointerId))drag(e);});
"""
