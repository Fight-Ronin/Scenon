"""Inline styles for offline review and showcase pages."""

_SPLIT_CSS = """
.stage-frame[data-compare]{cursor:ew-resize;touch-action:pan-y;user-select:none}
[data-compare] #full{display:block;height:100%;pointer-events:none}
#before-wrap{position:absolute;inset:0;pointer-events:none;clip-path: inset(0 calc(100% - var(--split, 50%)) 0 0)}
.split-label{position:absolute;bottom:12px;border-radius:20px;pointer-events:none;max-width:45%;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
#before-wrap .split-label{left:12px}.stage-frame>.split-label{right:12px}
#split-handle{position:absolute;inset:0 auto 0 var(--split,50%);width:1px;pointer-events:none;background:white;box-shadow:0 0 4px #0009}
#split-handle::after{content:"‹  ›";position:absolute;top:50%;transform:translate(-50%,-50%);width:36px;border:1px solid #fffc;border-radius:50%;color:white;text-align:center;font:18px/36px var(--sans);background:#090a0dcc;box-shadow:0 2px 10px #0006}
[data-compare] .stage-hud{align-items:center;cursor:default}
.split-tools{display:flex;gap:2px;align-items:center;border-radius:24px;padding:4px}
.split-tools button{border:0;border-radius:18px;padding:7px 11px;cursor:pointer;background:none;color:var(--ink);font:500 12px/1 var(--sans)}
.split-tools button:hover{background:var(--rule)}.split-tools button[aria-pressed=true]{background:var(--accent);color:var(--bg)}
#split-range{width:clamp(70px,12vw,150px);margin:0 8px;cursor:ew-resize;accent-color:var(--accent)}
@media (max-width:700px){[data-compare] .stage-hud{inset:6px 6px auto;flex-wrap:wrap;gap:4px}.split-tools{order:1;margin:auto;width:100%;justify-content:center;padding:2px}.split-tools button{padding:6px;font-size:11px}#split-range{flex:1;min-width:0}[data-compare] .hud-tag:not(.split-tools){font-size:9px;padding:4px 6px}[data-compare] .nav-arrow{height:32px}}
"""


def review_css(accent, compare):
    rgb = bytes.fromhex(accent.removeprefix("#"))
    glow = f"rgba({rgb[0]},{rgb[1]},{rgb[2]},.11)"
    return f"""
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
.tag.refused {{ border-color: #ed829352; background: #ed829310; color: #ffadb9; }}
.tag.muted {{ color: var(--muted); }}
.swatch {{ display: inline-block; width: 11px; height: 11px; margin-left: 4px; border-radius: 50%; }}
.plate, .tag {{ min-width: 0; overflow-wrap: anywhere; }}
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
{_SPLIT_CSS if compare else ''}"""


SHOWCASE_CSS = """
:root{color-scheme:dark;--ground:#090a0d;--plate:#101216;--rule:#292c33;--text:#f7f3eb;
 --dim:#a2a5b0;--accent:#f06a50;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--ground);color:var(--text);font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(94%,1340px);margin:clamp(16px,3vw,46px) auto 72px}
header{border-top:2px solid var(--accent);padding:16px 0 24px;overflow-wrap:anywhere}
.folio,.bar,.hints,.pills,nav{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.folio,.bar{justify-content:space-between}
.folio,.hints,#counter,.pills>b,#stage>span{font:11px/1.4 var(--mono);letter-spacing:.09em;color:var(--dim)}
h1,h2{font:normal clamp(34px,4.4vw,64px)/1.06 Georgia,serif;letter-spacing:-.03em;margin:20px 0 0}
h2{font-size:clamp(26px,3vw,36px);margin:42px 0 16px}
p{color:var(--dim);margin:12px 0 0;max-width:80ch;font-size:16px}
.plate,.scroll{padding:clamp(8px,1.2vw,16px);border:1px solid var(--rule);background:var(--plate);border-radius:4px}
button,a{color:var(--dim);font:inherit;cursor:pointer;transition:color .16s,background .16s,border-color .16s}
button{border:1px solid var(--rule);background:#16191f;padding:8px 15px;border-radius:3px;overflow-wrap:anywhere}
button:hover,a:hover{color:white;border-color:#8c8f98}
button:focus-visible,a:focus-visible,#stage:focus-within{outline:2px solid white;outline-offset:2px}
button[aria-pressed=true]{border-color:var(--accent);color:var(--text);background:#22242b}
nav button[aria-pressed=true]{background:var(--text);color:var(--ground);border-color:var(--text)}
.bar{padding-bottom:12px;margin-bottom:10px;border-bottom:1px solid var(--rule)}
#shared{font:11px/1.5 var(--mono);color:var(--dim);border:1px solid var(--rule);border-radius:16px;padding:3px 10px}
.pills{margin:8px 0;gap:6px}
.pills>b{width:22px;text-align:center}
.pills button{border-radius:24px;font-size:13px;padding:5px 13px}
.pills button:before{content:'';display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:8px;background:var(--accent)}
#stage{--split:50%;position:relative;aspect-ratio:16/9;overflow:hidden;isolation:isolate;background:#050507;margin-top:14px}
img{display:block;width:100%;aspect-ratio:16/9;object-fit:cover}
#stage img,#split{position:absolute;inset:0;width:100%;height:100%;margin:0;pointer-events:none}
#a{clip-path: inset(0 calc(100% - var(--split)) 0 0)}
#stage.drag{cursor:ew-resize;touch-action:none;user-select:none}
#split{opacity:0}
#handle{position:absolute;inset:0 auto 0 var(--split);width:2px;background:white;transform:translateX(-50%);box-shadow:0 0 5px #0008}
#handle span{position:absolute;top:50%;transform:translate(-50%,-50%);width:40px;text-align:center;
 border:1px solid #fffc;border-radius:50%;background:#090a0dcd;font:24px/38px Georgia;white-space:nowrap}
#stage>span,#film span{position:absolute;background:#090a0dd9;color:white;padding:6px 10px;border-radius:2px}
#stage>span{top:3%;max-width:44%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
#badgeA{left:2%}#badgeB{right:2%}
#film{position:relative;display:flex;gap:8px;overflow:auto;padding:12px 0 2px}
#film button,#matrix button,#proofs button{position:relative;padding:0;overflow:hidden}
#film button{flex:0 0 clamp(86px,10vw,144px);opacity:.65}
#film button:hover,#film button[aria-pressed=true]{opacity:1}
#film span{bottom:3px;right:3px;font:10px var(--mono);padding:3px 5px}
.hints{gap:10px 24px;letter-spacing:0;margin-top:12px}
#proofs,#matrix{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:12px}
#matrix button,#proofs button{text-align:left;min-width:0}
#matrix span,#proofs span{display:block;padding:12px;color:var(--text)}
#matrix button:disabled{cursor:default;border:1px dashed var(--rule);background:var(--ground);text-align:center;
 aspect-ratio:16/9;display:grid;place-items:center}
#matrix button:disabled span{color:var(--dim)}
#proofs img{width:50%;display:inline-block;vertical-align:middle}
.scroll{overflow:auto;padding:0}
table{width:100%;border-collapse:collapse;font:12px/1.5 var(--mono)}
th,td{text-align:left;padding:16px 12px;border-bottom:1px solid var(--rule);vertical-align:top;white-space:nowrap}
thead{color:var(--dim);background:#16191f;font-size:11px}
tbody th{white-space:normal;min-width:110px;overflow-wrap:anywhere}
tbody tr:hover{background:#ffffff04}
small,a{display:block;color:var(--dim);font:11px/1.6 var(--mono)}
td small{white-space:normal;min-width:80px}
.walk small{white-space:nowrap}
a{color:var(--text);text-underline-offset:3px}
.pass{color:#7ed49d}.fail{color:#ff9278}
@media(max-width:600px){nav button{padding:7px 12px}.folio,#counter,#stage>span{font-size:10px}.hints{gap:6px 16px}}
"""
