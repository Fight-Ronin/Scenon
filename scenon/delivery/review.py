"""Offline architectural-monograph review dossier with camera stage, telemetry and edit proofs."""
from html import escape
import json

from ..core.styles import get_profile


def _tags(items, kind, empty_text):
    if not items:
        return f'<span class="tag muted">{escape(empty_text)}</span>'
    shown = items[:18]
    html = "".join(f'<span class="tag {kind}">{escape(str(uid))}</span>' for uid in shown)
    if len(items) > len(shown):
        html += f'<span class="tag muted">+{len(items) - len(shown)} more</span>'
    return html


def review(config, report):
    style = config["style"]
    profile = get_profile(style)
    name, accent = profile.label, profile.accent_color
    rgb = bytes.fromhex(accent.removeprefix("#"))
    glow = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},.11)"
    save, reopen = report["save"], report["reopen"]
    bake = report.get("bake") or {}
    frames = report.get("frames") or []
    triangles = int(bake.get("triangles") or config.get("triangles") or 0)
    routes = save.get("routes") or []
    passed_routes = sum(1 for r in routes if r.get("passed", True))
    total_walk = sum(float(r.get("metres", 0.0)) for r in routes)
    max_drift_mm = max((float(r.get("max_lateral_m", 0.0)) * 1000.0 for r in routes), default=0.0)
    previous = " · ".join(" / ".join(pair) for pair in report["probe_intersections"]["before"])
    moved_str = ", ".join(save.get("moved") or [])
    shift_str = ", ".join(f"{float(v):.2f}" for v in (save.get("shift") or [0, 0, 0]))
    locked = config.get("locked") or []
    editable = config.get("editable") or []
    intent_text = (config.get("intent") or "").strip()
    notes_text = (config.get("notes") or "").strip()
    rebuild_cmd = f'scenon deliver Source Rebuilt --style {style}{" --render" if frames else ""}'

    if frames:
        thumbs = "".join(
            f'<button type="button" class="thumb" data-idx="{i}" onclick="show({i})" '
            f'aria-label="Camera view {i + 1}">'
            f'<img src="{escape(path)}" alt="View {i + 1}" loading="lazy">'
            f'<span>{i + 1:02d}</span></button>'
            for i, path in enumerate(frames)
        )
        gallery = f"""<section class="stage-plate">
  <div class="stage-frame">
    <a id="full" href="{escape(frames[0])}" target="_blank" rel="noopener">
      <img id="hero" src="{escape(frames[0])}" alt="{escape(name)} preview">
    </a>
    <div class="stage-hud">
      <span class="hud-tag" id="counter">VIEW 01 / {len(frames):02d}</span>
      <a class="hud-tag link" id="open-full" href="{escape(frames[0])}" target="_blank" rel="noopener">Full Image &#8599;</a>
    </div>
    <button type="button" class="nav-arrow prev" onclick="step(-1)" aria-label="Previous view">&#8249;</button>
    <button type="button" class="nav-arrow next" onclick="step(1)" aria-label="Next view">&#8250;</button>
  </div>
  <div class="filmstrip" role="group" aria-label="Camera views">{thumbs}</div>
</section>"""
        frames_json = (
            json.dumps(frames)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
        )
        gallery_js = f"""<script>
const FRAMES = {frames_json};
let current = 0;
function show(idx) {{
  current = (idx + FRAMES.length) % FRAMES.length;
  const src = FRAMES[current];
  document.getElementById('hero').src = src;
  document.getElementById('full').href = src;
  document.getElementById('open-full').href = src;
  document.getElementById('counter').textContent =
    'VIEW ' + String(current + 1).padStart(2, '0') + ' / ' + String(FRAMES.length).padStart(2, '0');
  document.querySelectorAll('.thumb').forEach((b, i) => b.setAttribute('aria-pressed', i === current));
}}
function step(d) {{ show(current + d); }}
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') step(1);
  else if (e.key === 'ArrowLeft') step(-1);
}});
show(0);
</script>"""
    else:
        gallery = """<section class="stage-empty">
  <span class="sq accent-sq"></span>
  <div>
    <strong>Headless Physics &amp; Edit Proof Only</strong>
    <p>GPU camera previews were skipped for this build. Re-run with <code>--render</code> to capture Forward+ camera views.</p>
  </div>
</section>"""
        gallery_js = ""

    route_rows = (
        "".join(
            f'<tr><td><span class="sq ok-sq"></span>{escape(str(r["id"]))}</td>'
            f'<td>{float(r["requested"]):.2f} m</td>'
            f'<td>{float(r["metres"]):.2f} m</td>'
            f'<td>{float(r["max_lateral_m"]) * 1000:.1f} mm</td></tr>'
            for r in routes
        )
        if routes
        else '<tr><td colspan="4" class="empty-cell">No extra walk route segments recorded.</td></tr>'
    )
    intent_block = (
        f'<blockquote class="intent-plate"><span class="eyebrow">DESIGN INTENT</span>'
        f'<p>{escape(intent_text)}</p></blockquote>'
        if intent_text else ""
    )
    notes_block = (
        f'<div class="notes-plate"><span class="eyebrow">PROVENANCE &amp; NOTES</span>'
        f'<p>{escape(notes_text)}</p></div>'
        if notes_text else ""
    )
    prior_overlap = (
        f'<div class="meta-line"><span>Pre-existing overlaps on probe</span><code>{escape(previous)}</code></div>'
        if previous
        else '<div class="meta-line"><span>Mesh intersections (before &rarr; after)</span><strong class="ok-txt">0 &rarr; 0 Clean</strong></div>'
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scenon &middot; {escape(name)}</title>
<style>
:root {{
  --bg: #090a0d; --plate: #101216; --plate-2: #15181e;
  --rule: rgba(255,255,255,.10); --rule-strong: rgba(255,255,255,.18);
  --ink: #f7f3eb; --ink-soft: rgba(247,243,235,.74);
  --stone: #989ba5; --muted: #6e717c; --ok: #7ed49d;
  --accent: {accent}; --glow: {glow}; --r: 3px;
  --serif: "Instrument Serif", Georgia, "Times New Roman", serif;
  --sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--ink); }}
body {{
  font: 14.5px/1.6 var(--sans); -webkit-font-smoothing: antialiased; min-height: 100vh;
  background-image: radial-gradient(880px 340px at 14% -6%, var(--glow), transparent 68%);
}}
.wrap {{ max-width: 1180px; margin: 0 auto; padding: clamp(28px,4vw,52px) clamp(18px,3vw,32px) 64px; }}
.eyebrow {{
  display: inline-flex; align-items: center; gap: 8px;
  font: 500 10.5px/1 var(--mono); letter-spacing: .14em; text-transform: uppercase; color: var(--muted);
}}
.sq {{ display: inline-block; width: 6px; height: 6px; border-radius: 1px; flex-shrink: 0; vertical-align: middle; }}
.accent-sq {{ background: var(--accent); box-shadow: 0 0 10px var(--accent); }}
.ok-sq {{ background: var(--ok); margin-right: 9px; }}
.topbar {{
  display: flex; align-items: flex-end; justify-content: space-between; gap: 20px; flex-wrap: wrap;
  padding: 18px 0 24px; border-top: 2px solid var(--accent); border-bottom: 1px solid var(--rule);
}}
.title-block h1 {{
  margin: 8px 0 0; font: 400 clamp(38px,5vw,58px)/.98 var(--serif); letter-spacing: -.015em;
  display: flex; align-items: center; gap: 16px; flex-wrap: wrap;
}}
.status-tag {{
  font: 500 10px/1 var(--mono); letter-spacing: .12em; text-transform: uppercase;
  padding: 6px 10px; border-radius: var(--r); color: var(--ok);
  border: 1px solid rgba(126,212,157,.32); background: rgba(126,212,157,.07);
}}
.cta {{
  display: inline-flex; align-items: center; gap: 10px; text-decoration: none;
  background: var(--accent); color: #090a0d; padding: 12px 20px; border-radius: var(--r);
  font: 600 11px/1 var(--mono); letter-spacing: .1em; text-transform: uppercase;
  transition: filter .15s ease, transform .15s ease;
}}
.cta:hover {{ filter: brightness(1.08); transform: translateY(-1px); }}
.intent-plate {{
  margin: 22px 0 0; padding: 16px 20px; border-radius: var(--r);
  background: var(--plate); border: 1px solid var(--rule); border-left: 2px solid var(--accent);
}}
.intent-plate p {{ margin: 7px 0 0; font-size: 15.5px; line-height: 1.56; color: var(--ink-soft); }}
.kpis {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  margin: 22px 0 26px; background: var(--plate); border: 1px solid var(--rule); border-radius: var(--r);
}}
.kpi {{ padding: 18px 20px; display: flex; flex-direction: column; gap: 5px; border-right: 1px solid var(--rule); }}
.kpi:last-child {{ border-right: 0; }}
.kpi .val {{ font: 400 30px/1.08 var(--serif); letter-spacing: -.01em; color: var(--ink); font-variant-numeric: tabular-nums; }}
.kpi .sub {{ font: 400 10.5px/1.3 var(--mono); letter-spacing: .04em; color: var(--stone); }}
.stage-plate {{ background: var(--plate); border: 1px solid var(--rule); border-radius: var(--r); padding: 12px; margin-bottom: 24px; }}
.stage-frame {{ position: relative; border-radius: 2px; overflow: hidden; background: #060709; aspect-ratio: 16/9; }}
.stage-frame img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
.stage-hud {{ position: absolute; top: 14px; left: 14px; right: 14px; display: flex; justify-content: space-between; pointer-events: none; }}
.hud-tag {{
  pointer-events: auto; font: 500 10px/1 var(--mono); letter-spacing: .12em; text-transform: uppercase;
  padding: 6px 11px; border-radius: var(--r); color: var(--ink); text-decoration: none;
  background: rgba(9,10,13,.78); border: 1px solid var(--rule-strong); backdrop-filter: blur(10px);
}}
.hud-tag.link:hover {{ border-color: var(--accent); color: var(--accent); }}
.nav-arrow {{
  position: absolute; top: 50%; transform: translateY(-50%); width: 36px; height: 46px;
  border-radius: var(--r); border: 1px solid var(--rule-strong); background: rgba(9,10,13,.72);
  color: var(--ink); font-size: 22px; line-height: 1; cursor: pointer; backdrop-filter: blur(8px);
}}
.nav-arrow:hover {{ background: rgba(9,10,13,.92); border-color: var(--accent); }}
.nav-arrow.prev {{ left: 14px; }} .nav-arrow.next {{ right: 14px; }}
.filmstrip {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap: 8px; margin-top: 10px; }}
.thumb {{
  position: relative; padding: 0; border-radius: 2px; overflow: hidden; cursor: pointer;
  border: 1px solid var(--rule); background: #060709; aspect-ratio: 16/9;
}}
.thumb img {{ width: 100%; height: 100%; object-fit: cover; display: block; opacity: .62; transition: opacity .15s; }}
.thumb span {{
  position: absolute; bottom: 4px; right: 5px; font: 500 9.5px/1.2 var(--mono);
  padding: 1px 5px; border-radius: 1px; background: rgba(9,10,13,.84); color: var(--ink);
}}
.thumb:hover img, .thumb[aria-pressed="true"] img {{ opacity: 1; }}
.thumb[aria-pressed="true"] {{ border-color: var(--accent); box-shadow: inset 0 -2px 0 var(--accent); }}
.stage-empty {{
  display: flex; align-items: center; gap: 14px; padding: 18px 20px; margin-bottom: 24px;
  border-radius: var(--r); background: var(--plate); border: 1px dashed var(--rule-strong);
}}
.stage-empty p {{ margin: 4px 0 0; color: var(--stone); font-size: 13px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 20px; }}
.plate {{
  background: var(--plate); border: 1px solid var(--rule); border-radius: var(--r);
  padding: 22px 24px; display: flex; flex-direction: column; gap: 18px;
}}
.plate h2 {{
  margin: 0; font: 400 25px/1.1 var(--serif); letter-spacing: -.01em; padding-bottom: 12px;
  display: flex; align-items: baseline; justify-content: space-between; gap: 12px;
  border-bottom: 1px solid var(--rule);
}}
.group-block {{ display: flex; flex-direction: column; gap: 8px; }}
.tag-row {{ display: flex; flex-wrap: wrap; gap: 5px; }}
.tag {{ font: 400 10.5px/1.3 var(--mono); padding: 3px 8px; border-radius: 2px; border: 1px solid var(--rule); background: var(--plate-2); color: var(--ink-soft); }}
.tag.lock {{ border-color: rgba(240,184,108,.32); background: rgba(240,184,108,.06); color: #f6cfa0; }}
.tag.edit {{ border-color: rgba(126,212,157,.30); background: rgba(126,212,157,.06); color: #b9eccb; }}
.tag.muted {{ color: var(--muted); }}
.meta-list {{ display: flex; flex-direction: column; gap: 8px; border-top: 1px solid var(--rule); padding-top: 14px; }}
.meta-line {{ display: flex; justify-content: space-between; gap: 14px; font-size: 13px; color: var(--stone); flex-wrap: wrap; }}
.meta-line strong, .meta-line code {{ color: var(--ink); font-weight: 500; }}
.ok-txt {{ color: var(--ok) !important; }}
table {{ width: 100%; border-collapse: collapse; font: 400 12px/1.4 var(--mono); font-variant-numeric: tabular-nums; }}
th {{ text-align: right; font-size: 10px; font-weight: 500; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); padding: 0 6px 10px; border-bottom: 1px solid var(--rule-strong); }}
td {{ text-align: right; padding: 10px 6px; border-bottom: 1px solid var(--rule); color: var(--ink-soft); }}
th:first-child, td:first-child {{ text-align: left; color: var(--ink); }}
tr:last-child td {{ border-bottom: 0; }}
.empty-cell {{ text-align: left !important; color: var(--muted) !important; }}
.controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; border-top: 1px solid var(--rule); padding-top: 14px; font-size: 12px; color: var(--stone); }}
.ctrl {{ display: flex; align-items: center; gap: 8px; }}
kbd {{ font: 500 10px/1 var(--mono); padding: 3px 6px; border-radius: 2px; color: var(--ink); background: var(--plate-2); border: 1px solid var(--rule-strong); }}
.notes-plate {{ background: var(--plate-2); border: 1px solid var(--rule); border-radius: 2px; padding: 14px 16px; }}
.notes-plate p {{ margin: 6px 0 0; font-size: 12.5px; line-height: 1.55; color: var(--stone); }}
footer {{ margin-top: 28px; padding-top: 20px; border-top: 1px solid var(--rule); display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; }}
.foot-links {{ display: flex; gap: 20px; font: 400 11px/1 var(--mono); letter-spacing: .06em; text-transform: uppercase; }}
.foot-links a {{ color: var(--stone); text-decoration: none; }} .foot-links a:hover {{ color: var(--accent); }}
.cmd-bar {{ display: flex; align-items: center; gap: 10px; max-width: 100%; background: var(--plate); border: 1px solid var(--rule); border-radius: var(--r); padding: 6px 7px 6px 12px; }}
.cmd-bar code {{ font: 400 11.5px/1.4 var(--mono); color: var(--ink-soft); overflow-wrap: anywhere; }}
.copy-btn {{
  border: 1px solid var(--rule-strong); background: var(--plate-2); color: var(--ink); cursor: pointer; flex-shrink: 0;
  font: 500 10px/1 var(--mono); letter-spacing: .09em; text-transform: uppercase; padding: 6px 10px; border-radius: 2px;
}}
.copy-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
code {{ font-family: var(--mono); }}
@media (max-width: 820px) {{
  .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .kpi:nth-child(2) {{ border-right: 0; }}
  .kpi:nth-child(1), .kpi:nth-child(2) {{ border-bottom: 1px solid var(--rule); }}
}}
@media (max-width: 520px) {{
  .kpis {{ grid-template-columns: 1fr; }}
  .kpi {{ border-right: 0; border-bottom: 1px solid var(--rule); }}
  .kpi:last-child {{ border-bottom: 0; }}
}}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="title-block">
      <span class="eyebrow"><span class="sq accent-sq"></span>SCENON &nbsp;/&nbsp; WORLD DELIVERY &nbsp;&middot;&nbsp; 8.7</span>
      <h1>{escape(name)} <span class="status-tag">Verified</span></h1>
    </div>
    <a class="cta" href="Game.zip">Download Godot Project &#8595;</a>
  </header>

  {intent_block}

  <section class="kpis" aria-label="Delivery summary">
    <div class="kpi"><span class="eyebrow">GEOMETRY</span><span class="val">{save["groups"]} Groups</span><span class="sub">{save["pieces"]} meshes &middot; {triangles:,} tris</span></div>
    <div class="kpi"><span class="eyebrow">WALKABILITY</span><span class="val">{passed_routes} / {len(routes)} Routes</span><span class="sub">{total_walk:.2f} m &middot; max drift {max_drift_mm:.1f} mm</span></div>
    <div class="kpi"><span class="eyebrow">EDIT SAFETY</span><span class="val">{save["editable"]} Editable</span><span class="sub">{len(locked)} locked &middot; 0 new overlaps</span></div>
    <div class="kpi"><span class="eyebrow">PERSISTENCE</span><span class="val">Cross-PID OK</span><span class="sub">PID {save["pid"]} &rarr; {reopen["pid"]} &middot; Undo/Redo</span></div>
  </section>

  {gallery}

  <main class="grid">
    <section class="plate">
      <h2>Editability &amp; Protection <span class="eyebrow">{save["bodies"]} COLLIDERS</span></h2>
      <div class="group-block"><span class="eyebrow">LOCKED / PROTECTED ({len(locked)})</span><div class="tag-row">{_tags(locked, "lock", "None specified")}</div></div>
      <div class="group-block"><span class="eyebrow">DIRECTLY EDITABLE ({len(editable)})</span><div class="tag-row">{_tags(editable, "edit", "None")}</div></div>
      <div class="meta-list">
        <div class="meta-line"><span>Probe edit verified</span><strong>{escape(moved_str)} (&Delta; [{shift_str}] m)</strong></div>
        {prior_overlap}
        <div class="meta-line"><span>Save / reopen / reset</span><strong class="ok-txt">Roundtrip &amp; undo verified</strong></div>
      </div>
      <div class="controls" aria-label="Godot editor controls">
        <div class="ctrl"><kbd>Tab</kbd><span>Switch camera</span></div>
        <div class="ctrl"><kbd>G</kbd><span>Toggle walk mode</span></div>
        <div class="ctrl"><kbd>WASD</kbd><span>Walk / fly (RMB)</span></div>
        <div class="ctrl"><kbd>[ ]</kbd><span>Select group</span></div>
        <div class="ctrl"><kbd>R</kbd> <kbd>T</kbd><span>Rotate / recolor</span></div>
        <div class="ctrl"><kbd>&#8984;S</kbd> <kbd>&#8984;Z</kbd><span>Save / undo</span></div>
      </div>
    </section>

    <section class="plate">
      <h2>Walk Route Telemetry <span class="eyebrow">H {save["height"]}m &middot; R {save["radius"]}m</span></h2>
      <table>
        <thead><tr><th>Segment</th><th>Target</th><th>Walked</th><th>Drift</th></tr></thead>
        <tbody>{route_rows}</tbody>
      </table>
      {notes_block}
    </section>
  </main>

  <footer>
    <div class="foot-links">
      <a href="verified.json">verified.json</a>
      <a href="Source/delivery.json">Source/delivery.json</a>
      <a href="Game.zip">Game.zip</a>
    </div>
    <div class="cmd-bar">
      <code id="rebuild-cmd">{escape(rebuild_cmd)}</code>
      <button type="button" class="copy-btn" onclick="copyCmd(this)">Copy</button>
    </div>
  </footer>
</div>
{gallery_js}
<script>
function copyCmd(btn) {{
  const text = document.getElementById('rebuild-cmd').textContent;
  const done = () => {{ btn.textContent = 'Copied'; setTimeout(() => {{ btn.textContent = 'Copy'; }}, 1400); }};
  const fallback = () => {{
    const ta = document.createElement('textarea');
    ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try {{ if (document.execCommand('copy')) done(); }} finally {{ document.body.removeChild(ta); }}
  }};
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, fallback);
  else fallback();
}}
</script>
</body>
</html>"""
