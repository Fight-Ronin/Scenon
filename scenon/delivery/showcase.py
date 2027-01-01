"""Build a portable, offline camera comparison from verified deliveries."""
import base64
from collections import Counter
from html import escape
import json
from math import isfinite
import os
from pathlib import Path
import re
from urllib.parse import quote, urlsplit

from ._page_styles import SHOWCASE_CSS
from ..core.json_io import read
from ..core.paths import atomic_write_text, local_file, local_path
from ..core.styles import PROFILES
from ..core.telemetry import HERO_ROUTES, atmosphere_summary, hero_routes, walk_summary


MAX_IMAGE_BYTES = 16 << 20
MAX_HTML_BYTES = 64 << 20
DEFAULT_TITLE = "Scenon Multi-World Showcase"
PNG = b"\x89PNG\r\n\x1a\n"


def _js_json(obj):
    # ASCII encoding also quotes U+2028 and U+2029.
    return (json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def _file(path):
    path = local_path(path)
    return local_file(path.parent, path.name)


def _relative(path, out_dir):
    return quote(Path(os.path.relpath(path, local_path(out_dir or "."))).as_posix())


def _png(path, out_dir, embed):
    path = _file(path)
    with path.open("rb") as stream:
        if stream.read(len(PNG)) != PNG:
            raise ValueError(f"Invalid PNG header: {path}")
        if not embed:
            return _relative(path, out_dir)
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError(f"PNG exceeds embedded image limit: {path}")
        stream.seek(0)
        data = stream.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"PNG exceeds embedded image limit: {path}")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _temporal(path, root, style):
    report = read(_file(path))
    if "style" in report and report["style"] != style:
        raise ValueError(f"Temporal style does not match {style}")
    if "delivered_dir" in report and (not isinstance(report["delivered_dir"], str)
                                      or Path(report["delivered_dir"]).resolve() != root):
        raise ValueError(f"Temporal delivered_dir does not match {root}")
    tracks = report.get("tracks", report)
    walk, pan = tracks.get("walk_glide", {}), tracks.get("micro_pan", {})
    return dict(passed=report.get("passed") is True,
                walk_glide_2nd=walk.get("second_order_luma_jump"),
                walk_glide_lf=walk.get("lowfreq_second_order_mean"),
                micro_pan_p99=pan.get("second_order_p99"),
                dark_edge_churn_p95=pan.get("dark_edge_churn_p95"),
                highlight_sparkle_ratio=pan.get("highlight_sparkle_ratio"))


def _check_size(size):
    if size > MAX_HTML_BYTES:
        raise ValueError(f"Embedded HTML exceeds {MAX_HTML_BYTES} byte limit")


def _camera(view):
    if view is None or view == {}:
        return {}
    if not isinstance(view, dict):
        raise ValueError("Expected a camera object in delivery views")
    def rounded(value):
        if type(value) not in (int, float) or not isfinite(value) or not isfinite(value * 20):
            raise ValueError("Expected finite camera coordinates and fov")
        return round(value, 6)

    camera, bins = {}, []
    for key in ("eye", "at", "up"):
        xyz = view.get(key, [0, 1, 0] if key == "up" else None)
        if not isinstance(xyz, list) or len(xyz) != 3:
            raise ValueError(f"Invalid camera {key}")
        camera[key] = [rounded(x) for x in xyz]
        bins.extend(round(x * 20) for x in camera[key])
    camera["fov"] = rounded(view.get("fov", 55))
    bins.append(round(camera["fov"]))
    return dict(camera=camera, camera_key=",".join(map(str, bins)))


def load_variant(delivery_dir, *, label=None, temporal_path=None, out_dir=None, embed=False) -> dict:
    root = local_path(delivery_dir)
    report = read(local_file(root, "verified.json"))
    if not isinstance(report, dict) or not all(isinstance(report.get(k), dict) for k in ("save", "reopen")):
        raise ValueError("verified.json must contain save and reopen objects")
    config = read(local_file(root, "Source/delivery.json"))
    style = config.get("style") or report.get("style")
    if style not in PROFILES:
        raise ValueError(f"Unknown delivery style: {style}")
    profile, save = PROFILES[style], report["save"]
    plan_path = local_file(root, "Source/restyle_asset_plan.json", writing=True)
    plan = read(plan_path) if plan_path.exists() else None
    provenance = plan if plan and ("theme_id" in plan or "style_spec_sha256" in plan) else config
    digest = provenance.get("style_spec_sha256")
    if "style_spec_sha256" in provenance:
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError("Invalid style_spec_sha256")
    atmosphere = atmosphere_summary(config.get("atmosphere") or {})
    interactions = config.get("interactions") or []
    paths = sorted(local_path(root / "Views").glob("*.png"))
    frames = report.get("frames", [])
    if (not isinstance(frames, list) or not all(isinstance(f, str) for f in frames)
            or "frames" in report and sorted(f.removeprefix("Views/") for f in frames) != [p.name for p in paths]):
        raise ValueError("verified.json frames do not match Views/*.png")
    cameras = config.get("views") or []
    if not isinstance(cameras, list):
        raise ValueError("Expected a list of delivery views")
    views, size = [], 0
    for i, path in enumerate(paths):
        src = _png(path, out_dir, embed)
        if embed:
            size += len(src)
            _check_size(size)
        # Capture numbers files by camera index. A gap must not shift subsequent cameras.
        index = int(path.stem) if path.stem.isdecimal() else i
        metadata = _camera(cameras[index]) if index < len(cameras) else {}
        views.append(dict(name=path.name, src=src, **metadata))
    if not views:
        raise ValueError(f"Expected at least one PNG in {root / 'Views'}")
    world = dict(id=root.name, label=label or root.name, style=style, style_label=profile.label,
                 accent_color=profile.accent_color, theme_id=provenance.get("theme_id"),
                 mood=config.get("mood"), outdoor=bool(atmosphere.get("outdoor", config.get("outdoor_horizon"))),
                 groups=int(save.get("groups", 0)), pieces=int(save.get("pieces", 0)),
                 triangles=int((report.get("bake") or {}).get("triangles") or config.get("triangles") or 0),
                 **walk_summary(save.get("routes") or []), views=views, atmosphere=atmosphere or None,
                 interaction_counts=dict(Counter(row["kind"] for row in interactions)),
                 interactions_total=len(interactions), hero_routes=hero_routes(plan) if plan is not None else None)
    if digest is not None:
        world["style_spec_sha256"] = digest
    if temporal_path and str(temporal_path).lower() != "none":
        world["temporal"] = _temporal(temporal_path, root, style)
    if out_dir is not None and not embed:
        for key, name in (("review_href", "Review.html"), ("game_zip_href", "Game.zip")):
            path = local_file(root, name, writing=True)
            if path.exists():
                world[key] = _relative(path, out_dir)
    return world


def load_ab_pair(label_a, path_a, label_b, path_b, *, title="", out_dir=None, embed=False) -> dict:
    return dict(title=title, label_a=label_a, src_a=_png(path_a, out_dir, embed),
                label_b=label_b, src_b=_png(path_b, out_dir, embed))


def _ab_fields(spec):
    fields = [field.strip() for field in spec.split("|")]
    if len(fields) != 5 or not all(fields):
        raise ValueError("--ab expects five non-empty fields: Title|LabelA|PathA|LabelB|PathB")
    return fields


def build_showcase(destination, deliveries, *, title=DEFAULT_TITLE, subtitle="", labels=(), temporals=(),
                   ab_pairs=(), embed=False) -> Path:
    """Publish one file. Proof specs are title, label A, PNG A, label B, PNG B or the CLI pipe syntax."""
    deliveries, labels, temporals = list(deliveries), list(labels), list(temporals)
    if not deliveries:
        raise ValueError("At least one delivery is required")
    for flag, values in (("--labels", labels), ("--temporal", temporals)):
        if values and len(values) != len(deliveries):
            raise ValueError(f"{flag} requires one entry per delivery")
    target = local_path(destination)
    target = local_file(target.parent, target.name, writing=True)
    worlds, pairs, size = [], [], 0
    for i, root in enumerate(deliveries):
        world = load_variant(root, label=labels[i] if labels else None, out_dir=target.parent,
                             temporal_path=temporals[i] if temporals else None, embed=embed)
        if embed:
            size += sum(len(v["src"]) for v in world["views"])
            _check_size(size)
        worlds.append(world)
    for spec in ab_pairs:
        name, a, left, b, right = _ab_fields(spec) if isinstance(spec, str) else spec
        pair = load_ab_pair(a, left, b, right, title=name, out_dir=target.parent, embed=embed)
        if embed:
            size += len(pair["src_a"]) + len(pair["src_b"])
            _check_size(size)
        pairs.append(pair)
    page = render_showcase(title, worlds, ab_pairs=pairs, subtitle=subtitle, embed=embed)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, page)
    return target


def configure(parser):
    parser.add_argument("destination", type=Path, metavar="OUT_HTML")
    parser.add_argument("deliveries", type=Path, nargs="+", metavar="DIR")
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--subtitle", default="")
    parser.add_argument("--labels", nargs="+", default=(), metavar="L", help="One name per world")
    parser.add_argument("--temporal", nargs="+", default=(), metavar="T", help="One report per world or none")
    parser.add_argument("--ab", nargs="+", action="extend", default=[], metavar="Title|LabelA|PathA|LabelB|PathB")
    parser.add_argument("--embed", action="store_true", help="Inline PNGs and omit delivery links")
    parser.set_defaults(run=run, parser=parser)


def run(args):
    try:
        pairs = [_ab_fields(spec) for spec in args.ab]
        print(build_showcase(args.destination, args.deliveries, title=args.title, subtitle=args.subtitle,
                             labels=args.labels, temporals=args.temporal, ab_pairs=pairs, embed=args.embed))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        args.parser.error(str(exc))


def _local_url(src, image=False):
    if image and src.startswith("data:image/png;base64,"):
        return src
    if urlsplit(src).scheme or src.lstrip().startswith(("/", "\\")) or any(ord(c) < 32 for c in src):
        raise ValueError("Expected a relative offline URL")
    return src


def _row(world, embed):
    theme = world.get("theme_id")
    if theme and (digest := world.get("style_spec_sha256")):
        theme = f"{theme} · {digest[:12]}"
    routes = world.get("hero_routes")
    heroes = " / ".join(str(int(routes[k])) for k in HERO_ROUTES) if routes else "—"
    uids = ", ".join(routes["replaced_uids"]) if routes else ""
    counts = " · ".join(f"{v} {k}" for k, v in world["interaction_counts"].items())
    preset = (world.get("atmosphere") or {}).get("preset", "—")
    links = [] if embed else [
        f'<a href="{escape(_local_url(world[key]))}">{name} ↗</a>'
        for key, name in (("review_href", "Review.html"), ("game_zip_href", "Game.zip")) if world.get(key)]
    stability = "—"
    if t := world.get("temporal"):
        badge = '<b class="pass">PASS</b>' if t["passed"] else '<b class="fail">FAIL</b>'
        edge, sparkle = t.get("dark_edge_churn_p95"), t.get("highlight_sparkle_ratio")
        stability = (badge + (f"<small>edge_p95 {float(edge):.2%}</small>" if edge is not None else "")
                     + (f"<small>sparkle {float(sparkle):.3%}</small>" if sparkle is not None else ""))
    return f"""<tr><th scope="row">{escape(world['label'])}</th>
    <td>{escape(world['style_label'])}<small>{escape(theme or world.get('mood') or '')}</small></td>
    <td title="{escape(uids)}">{heroes}</td><td>{escape(preset)}<small>{'Outdoor' if world['outdoor'] else 'Indoor'}</small></td>
    <td>{int(world['interactions_total'])}<small>{escape(counts)}</small></td>
    <td>{int(world['groups'])} / {int(world['triangles']):,}<small>{int(world['pieces'])} meshes</small></td>
    <td class="walk">{int(world['passed_routes'])} / {int(world['total_routes'])}<small>{float(world['total_walk_m']):.2f} m · {float(world['max_drift_mm']):.1f} mm</small></td>
    <td>{stability}</td><td>{''.join(links) or '—'}</td></tr>"""


def render_showcase(title, variants, *, ab_pairs=(), subtitle="", embed=False) -> str:
    variants, pairs = list(variants), list(ab_pairs)
    if not variants or any(not w["views"] for w in variants):
        raise ValueError("Every showcase needs worlds with camera views")
    for world in variants:
        for view in world["views"]:
            _local_url(view["src"], image=True)
    for pair in pairs:
        _local_url(pair["src_a"], image=True)
        _local_url(pair["src_b"], image=True)
    rows = "".join(_row(w, embed) for w in variants)
    proofs = """<section><h2>A/B Proof Strip</h2><div id="proofs"></div></section>""" if pairs else ""
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{SHOWCASE_CSS}</style></head>
<body><main>
<header><div class="folio"><span>SCENON &nbsp; / &nbsp; WORLD STUDIES &nbsp; · &nbsp; 9.0</span>
<span>{len(variants):02d} WORLDS &nbsp; / &nbsp; {len(pairs):02d} PROOFS</span></div>
<h1>{escape(title)}</h1>{f'<p>{escape(subtitle)}</p>' if subtitle else ''}</header>
<section class="plate" aria-label="Camera stage">
<div class="bar"><nav id="modes" aria-label="Stage mode">
<button id="compare">Compare</button><button id="single">Single</button><button id="grid">Grid</button></nav>
<button id="back" hidden>← Back to Worlds</button>
<span id="shared" hidden></span><span id="counter" aria-live="polite"></span></div>
<div class="pills" id="left" role="group" aria-label="World A"></div>
<div class="pills" id="right" role="group" aria-label="World B"></div>
<div id="stage"><img id="b" alt=""><img id="a" alt="">
<div id="handle"><span>‹ ›</span></div>
<input id="split" type="range" min="0" max="100" aria-label="Comparison split" value="50">
<span id="badgeA"></span><span id="badgeB"></span></div>
<div id="matrix"></div><div id="film" role="group" aria-label="Camera views"></div>
</section>
<div class="hints"><span>← → &nbsp; Camera</span><span>[ ] &nbsp; Curtain</span>
{f'<span>1–{min(len(variants), 9)} &nbsp; World</span>' if len(variants) > 1 else ''}
<span>C / S / G &nbsp; Compare / Single / Grid</span></div>
{proofs}
<section><h2>Telemetry &amp; Provenance</h2>
<div class="scroll" tabindex="0"><table><thead><tr>
<th>World</th><th>Style / Theme</th><th>Hero routes<small>Cloud / Local / Fallback</small></th>
<th>Atmosphere</th><th>Interactions</th><th>Geometry<small>Groups / Tris</small></th>
<th>Walkability<small>Routes / Drift</small></th><th>Temporal stability</th><th>Delivery</th>
</tr></thead><tbody>{rows}</tbody></table></div></section>
</main><script>
const WORLDS = {_js_json(variants)};
const PROOFS = {_js_json(pairs)};
{_JS}</script></body></html>"""
    if embed:
        _check_size(len(page.encode("utf-8")))
    return page


_JS = """
const $ = id => document.getElementById(id);
const stage = $('stage'), range = $('split'), film = $('film');
const modes = ['compare', 'single', 'grid'];
const pad = n => String(n).padStart(2, '0');
let mode = WORLDS.length > 1 ? 'compare' : 'single';
let a = 0, b = Math.min(1, WORLDS.length - 1), active = 0, view = 0, count = 1, proof = null;
let saved = null, selection = null;

function align(anchor, world) {
  if (anchor === world) return anchor.views;
  // Reserve exact camera matches before falling back to filenames for older deliveries.
  const available = new Set(world.views);
  function take(predicate) {
    for (const v of available) {
      if (predicate(v)) { available.delete(v); return v; }
    }
  }
  const matches = anchor.views.map(v => v.camera_key && take(w => v.camera_key === w.camera_key));
  return anchor.views.map((v,i) => matches[i] ||
    take(w => (!v.camera_key && !w.camera_key) && v.name === w.name));
}

function button(parent, label, click, images = []) {
  const btn = document.createElement('button');
  for (const src of images) {
    const img = document.createElement('img');
    img.alt = '';
    img.src = src;
    img.draggable = false;
    btn.append(img);
  }
  const text = document.createElement('span');
  text.textContent = label;
  btn.append(text);
  btn.onclick = click;
  parent.append(btn);
  return btn;
}
function pressed(btn, state) { btn.setAttribute('aria-pressed', String(state)); }
function restore() {
  if (!saved) return;
  ({mode, a, b, active, view} = saved);
  saved = proof = null;
}
function selectMode(next) {
  if (next === 'compare' && WORLDS.length < 2) return;
  restore();
  mode = next;
  draw(true);
}
function choose(i, side) {
  if (proof) { restore(); draw(); return; }
  if (mode === 'compare' && WORLDS.length > 1) {
    if (side === 'left') a = i;
    else b = i;
  } else {
    mode = 'single';
  }
  active = i;
  draw(true);
}
for (const side of ['left', 'right']) {
  const group = $(side);
  group.append(document.createElement('b'));
  WORLDS.forEach((world, i) => {
    const btn = button(group, world.label, () => choose(i, side));
    if (/^#[a-f0-9]{6}$/i.test(world.accent_color)) btn.style.setProperty('--accent', world.accent_color);
  });
}
const proofs = PROOFS.map(pair => {
  const btn = button($('proofs'), pair.title || pair.label_a + ' ↔ ' + pair.label_b, () => {
    if (!proof) saved = {mode, a, b, active, view};
    proof = pair;
    mode = 'compare';
    draw();
    stage.scrollIntoView({block:'center'});
  }, [pair.src_a, pair.src_b]);
  return btn;
});
modes.forEach(m => $(m).onclick = () => selectMode(m));
$('compare').disabled = WORLDS.length < 2;
$('back').onclick = () => { restore(); draw(); };

function draw(keepCamera = false) {
  const comparing = mode === 'compare', grid = mode === 'grid';
  const left = WORLDS[comparing ? a : active], right = WORLDS[b];
  const other = comparing && !proof ? align(left, right) : [];
  const indices = left.views.map((v,i) => i).filter(i => !comparing || other[i]);
  count = indices.length;
  if (keepCamera && selection) {
    const match = align(selection.world, left)[selection.index];
    const position = indices.indexOf(left.views.indexOf(match));
    if (position >= 0) view = position;
  }
  if (!proof) view = Math.max(0, Math.min(view, count - 1));
  const index = indices[view];
  if (!proof) selection = count ? {world:left, index} : null;
  const na = left.views.length - count, nb = right.views.length - count;
  const hidden = na && nb && na !== nb ? 'A ' + na + ' / B ' + nb : Math.max(na, nb);
  $('shared').hidden = !!proof || !comparing || !hidden;
  $('shared').textContent = count + ' shared · ' + hidden + ' unmatched hidden';
  $('counter').textContent = proof ? proof.title || proof.label_a + ' ↔ ' + proof.label_b :
    count ? 'VIEW ' + pad(view + 1) + ' / ' + pad(count) : 'No matching view';
  modes.forEach(m => pressed($(m), m === mode));
  proofs.forEach((el, i) => pressed(el, proof === PROOFS[i]));
  $('back').hidden = !proof;
  $('modes').hidden = !!proof;
  $('left').hidden = !!proof || grid;
  $('right').hidden = !!proof || !comparing || WORLDS.length < 2;
  $('left').firstChild.textContent = comparing ? 'A' : '•';
  $('left').setAttribute('aria-label', comparing ? 'World A' : 'Active world');
  $('right').firstChild.textContent = 'B';
  for (const side of ['left', 'right']) {
    const selected = side === 'left' ? left : right;
    $(side).querySelectorAll('button').forEach((btn,i) => pressed(btn, !proof && WORLDS[i] === selected));
  }
  stage.hidden = grid || (!proof && !count);
  stage.classList.toggle('drag', comparing);
  range.hidden = $('handle').hidden = $('badgeB').hidden = !comparing;
  stage.style.setProperty('--split', comparing ? range.value + '%' : '100%');
  $('matrix').hidden = !grid;
  $('matrix').replaceChildren();
  film.hidden = !!proof || !count;
  if (!proof && !count) { film.replaceChildren(); return; }
  if (grid) {
    WORLDS.forEach((w,i) => {
      const match = align(left, w)[index];
      if (!match) {
        button($('matrix'), w.label + ' · No matching view', null).disabled = true;
      } else {
        button($('matrix'), w.label, () => choose(i), [match.src]);
      }
    });
  } else {
    $('a').src = proof ? proof.src_a : left.views[index].src;
    $('a').alt = proof ? proof.label_a : left.label;
    $('badgeA').textContent = (comparing ? 'A  /  ' : '') + $('a').alt;
    $('b').hidden = !comparing;
    if (comparing) {
      $('b').src = proof ? proof.src_b : other[index].src;
      $('b').alt = proof ? proof.label_b : right.label;
      $('badgeB').textContent = 'B  /  ' + $('b').alt;
    }
  }
  if (proof) return;
  while (film.children.length > count) film.lastChild.remove();
  for (let i = 0; i < count; i++) {
    const src = left.views[indices[i]].src;
    const btn = film.children[i] || button(film, pad(i + 1), () => { view = i; draw(); }, [src]);
    if (btn.firstChild.getAttribute('src') !== src) btn.firstChild.src = src;
    btn.setAttribute('aria-label', 'Camera view ' + (i + 1));
    pressed(btn, view === i);
  }
  const thumb = film.children[view];
  if (thumb.offsetLeft < film.scrollLeft || thumb.offsetLeft + thumb.offsetWidth > film.scrollLeft + film.clientWidth)
    film.scrollLeft = thumb.offsetLeft - film.clientWidth / 2 + thumb.offsetWidth / 2;
}

function split(value) {
  range.value = value;
  stage.style.setProperty('--split', range.value + '%');
}
range.oninput = () => split(range.value);
function drag(e) {
  const rect = stage.getBoundingClientRect();
  split(100 * (e.clientX - rect.left) / rect.width);
}
stage.onpointerdown = e => {
  if (mode !== 'compare' || !e.isPrimary || e.button !== 0) return;
  stage.setPointerCapture(e.pointerId);
  drag(e);
};
stage.onpointermove = e => { if (stage.hasPointerCapture(e.pointerId)) drag(e); };
document.addEventListener('keydown', e => {
  if (e.altKey || e.metaKey || e.ctrlKey || e.target.matches('input,select,textarea')) return;
  const key = e.key.toLowerCase();
  if (['c','s','g'].includes(key)) selectMode(modes['csg'.indexOf(key)]);
  else if (/^[1-9]$/.test(key) && +key <= WORLDS.length) choose(+key - 1, 'right');
  else if (mode === 'compare' && (key === '[' || key === ']')) split(+range.value + (key === '[' ? -5 : 5));
  else if (!proof && count && (key === 'arrowleft' || key === 'arrowright')) {
    view = (view + count + (key === 'arrowright' ? 1 : -1)) % count;
    draw();
  } else return;
  e.preventDefault();
});
draw();
"""
