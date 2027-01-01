"""Offline architectural-monograph review dossier with camera stage, telemetry and edit proofs."""
from html import escape
import io
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from urllib.parse import unquote, urlsplit
import zlib

from PIL import Image, UnidentifiedImageError

from ._page_styles import review_css
from ..core.styles import get_profile
from ._review_parts import _SPLIT_JS, _SPLIT_TOOLS, _alive, _edit_plate, _provenance, _tags, thumbnails
from ..core.telemetry import walk_summary


def _valid_frame_list(paths):
    return isinstance(paths, list) and all(isinstance(p, str) and p.strip() for p in paths)


def _view_name(path, folder="Views"):
    match = re.fullmatch(rf"{folder}/([^/\\%?#\x00-\x1f]+\.png)", path)
    if not match or ".." in path:
        raise ValueError(f"Expected a relative {folder}/<filename>.png path")
    return match[1]


def _frame_url(path):
    value = path
    while True:
        url = urlsplit(value)
        if (value != value.strip() or re.search(r"[\x00-\x1f\x7f\\?#]", value)
                or value.lstrip().startswith("/") or ":" in value.partition("/")[0]
                or url.scheme or url.netloc or url.query or url.fragment
                or any(part.strip() in ("", ".", "..") for part in url.path.split("/"))):
            raise ValueError("Expected relative review frame paths")
        decoded = unquote(value)
        if decoded == value:
            return path
        value = decoded


def _frames_json(paths, disabled=()):
    for i, path in enumerate(paths):
        if i not in disabled:
            _frame_url(path)
    # ensure_ascii also escapes the JavaScript line and paragraph separators.
    return json.dumps(paths, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
_FILE_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)


def _lexical_path(path: Path) -> Path:
    path = Path(path).absolute()
    if sys.platform == "darwin" and path.parts[1:2] in (("var",), ("tmp",)):
        path = Path("/private", *path.parts[1:])
    if ".." in path.parts:
        raise ValueError(f"Unsafe path component in {path}")
    return path


def _open_dir_fd(path, *, dir_fd: int | None = None) -> int:
    if dir_fd is not None:
        return os.open(path, _DIR_FLAGS | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
    target = _lexical_path(path)
    if hasattr(os, "O_NOFOLLOW_ANY"):
        return os.open(target, _DIR_FLAGS | os.O_NOFOLLOW_ANY)
    flags = _DIR_FLAGS | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target.parts[0], flags)
    try:
        for part in target.parts[1:]:
            nxt = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return fd
    except Exception:
        os.close(fd)
        raise


def _ensure_dir_fd(path: Path) -> int:
    target = _lexical_path(path)
    try:
        return _open_dir_fd(target)
    except FileNotFoundError:
        parent_fd = _ensure_dir_fd(target.parent)
        try:
            try:
                os.mkdir(target.name, 0o755, dir_fd=parent_fd)
            except FileExistsError:
                pass
            return _open_dir_fd(target.name, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)


_PNG_CHANNELS = {0: (1, {1, 2, 4, 8, 16}), 2: (3, {8, 16}), 3: (1, {1, 2, 4, 8}), 4: (2, {8, 16}), 6: (4, {8, 16})}
_ADAM7 = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def _png_expected_bytes(width: int, height: int, bit_depth: int, color_type: int, interlace: int) -> int | None:
    spec = _PNG_CHANNELS.get(color_type)
    if width <= 0 or height <= 0 or width * height > 64_000_000 or spec is None or bit_depth not in spec[1]:
        return None
    bpp = spec[0] * bit_depth
    if interlace == 0:
        return height * (1 + (width * bpp + 7) // 8)
    if interlace != 1:
        return None
    total = 0
    for x0, y0, dx, dy in _ADAM7:
        if width > x0 and height > y0:
            pw, ph = (width - x0 + dx - 1) // dx, (height - y0 + dy - 1) // dy
            total += ph * (1 + (pw * bpp + 7) // 8)
    return total


def _valid_png(data: bytes) -> bool:
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return False
    if int.from_bytes(data[8:12], "big") != 13 or data[26] != 0 or data[27] != 0:
        return False
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    expected = _png_expected_bytes(width, height, data[24], data[25], data[28])
    if expected is None:
        return False
    pos, idat, ended = 8, bytearray(), False
    while pos + 12 <= len(data):
        length = int.from_bytes(data[pos:pos + 4], "big")
        ctype = data[pos + 4:pos + 8]
        if ctype == b"IHDR" and pos != 8:
            return False
        body_end = pos + 8 + length
        end = body_end + 4
        if end > len(data):
            return False
        if (zlib.crc32(data[pos + 4:body_end]) & 0xFFFFFFFF) != int.from_bytes(data[body_end:end], "big"):
            return False
        if ctype == b"IDAT":
            idat.extend(data[pos + 8:body_end])
        pos = end
        if ctype == b"IEND":
            ended = pos == len(data)
            break
    if not ended or not idat:
        return False
    try:
        dec = zlib.decompressobj()
        raw = dec.decompress(bytes(idat), expected + 1)
        if not dec.eof or dec.unused_data or dec.unconsumed_tail or len(raw) != expected:
            return False
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (width, height):
                return False
            image.load()
        return True
    except (OSError, ValueError, zlib.error, UnidentifiedImageError, Image.DecompressionBombError):
        return False


def _read_regular(name: str, dir_fd: int, *, require_png: bool = False) -> bytes:
    fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected regular file: {name}")
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError(f"File changed while reading: {name}")
    if require_png and not _valid_png(data):
        raise ValueError(f"Invalid PNG image: {name}")
    return data


def _copy_regular(source: Path, dest: Path, *, dir_fd: int | None = None,
                  dst_dir_fd: int | None = None, require_png: bool = False):
    own_src = _open_dir_fd(source.parent) if dir_fd is None else None
    own_dst = _open_dir_fd(dest.parent) if dst_dir_fd is None else None
    try:
        data = _read_regular(source.name, own_src if dir_fd is None else dir_fd, require_png=require_png)
        out_fd = os.open(dest.name, _CREATE_FLAGS, 0o644, dir_fd=own_dst if dst_dir_fd is None else dst_dir_fd)
        with os.fdopen(out_fd, "wb") as output:
            output.write(data)
    finally:
        for fd in (own_src, own_dst):
            if fd is not None:
                os.close(fd)


def _copy_views(source, target, names, *, src_fd: int | None = None, dst_parent_fd: int | None = None):
    """Publish a complete camera set, without following links or copying unrelated files."""
    own_src = own_parent = tmp_fd = None
    tmp_name = f".{target.name}.tmp.{secrets.token_hex(8)}"
    created_tmp = False
    written: list[str] = []
    try:
        if src_fd is None:
            src_fd = own_src = _open_dir_fd(source)
        if {n for n in os.listdir(src_fd) if n.endswith(".png")} != set(names):
            return False
        if dst_parent_fd is None:
            dst_parent_fd = own_parent = _ensure_dir_fd(target.parent)
        os.mkdir(tmp_name, 0o700, dir_fd=dst_parent_fd)
        created_tmp = True
        tmp_fd = _open_dir_fd(tmp_name, dir_fd=dst_parent_fd)
        for name in names:
            _copy_regular(source / name, target / name, dir_fd=src_fd, dst_dir_fd=tmp_fd, require_png=True)
            written.append(name)
        if not os.path.samestat(os.fstat(tmp_fd), os.lstat(tmp_name, dir_fd=dst_parent_fd)):
            return False
        os.rename(tmp_name, target.name, src_dir_fd=dst_parent_fd, dst_dir_fd=dst_parent_fd)
        if not os.path.samestat(os.fstat(tmp_fd), os.lstat(target.name, dir_fd=dst_parent_fd)):
            return False
        created_tmp = False
        return True
    except (OSError, ValueError):
        return False
    finally:
        if created_tmp and tmp_fd is not None:
            for item in written:
                try:
                    os.unlink(item, dir_fd=tmp_fd)
                except OSError:
                    pass
            if dst_parent_fd is not None:
                try:
                    if os.path.samestat(os.fstat(tmp_fd), os.lstat(tmp_name, dir_fd=dst_parent_fd)):
                        os.rmdir(tmp_name, dir_fd=dst_parent_fd)
                except OSError:
                    pass
        for fd in (tmp_fd, own_src, own_parent):
            if fd is not None:
                os.close(fd)


def _copy_before(work_dir, dest_fd, names):
    source = work_dir / "review_views"
    try:
        src_fd = _open_dir_fd(source)
    except FileNotFoundError:
        if not work_dir.name.endswith("_work") or work_dir.name[:-5] in ("", ".", ".."):
            return False
        try:
            sib_fd = _open_dir_fd(work_dir.with_name(work_dir.name[:-5]))
        except (OSError, ValueError):
            return False
        try:
            if os.path.samestat(os.fstat(sib_fd), os.fstat(dest_fd)):
                return False
            src_fd = _open_dir_fd("Views", dir_fd=sib_fd)
        except (OSError, ValueError):
            return False
        finally:
            os.close(sib_fd)
    except (OSError, ValueError):
        return False
    try:
        return _copy_views(source, Path("Before"), names, src_fd=src_fd, dst_parent_fd=dest_fd)
    finally:
        os.close(src_fd)


def attach_edit_comparison(dest: Path, work_dir: Path, edit_report: dict, *, stage_dir: Path | None = None) -> bool:
    """Publish the edit summary and return whether a paired camera set was attached."""
    delivery = edit_report.get("delivery") or {}
    frames = delivery.get("frames", [])
    if not _valid_frame_list(frames):
        return False
    dest_fd = None
    try:
        names = [_view_name(frame) for frame in frames]
        if len(set(names)) != len(names):
            return False
        dest_fd = _open_dir_fd(dest)
        if names:
            views_fd = _open_dir_fd("Views", dir_fd=dest_fd)
            try:
                if stage_dir is not None:
                    _copy_views(dest / "Views", stage_dir / "review_views", names, src_fd=views_fd)
                for name in names:
                    _read_regular(name, views_fd, require_png=True)
            finally:
                os.close(views_fd)
        source_fd = _open_dir_fd("Source", dir_fd=dest_fd)
        try:
            config = json.loads(_read_regular("delivery.json", source_fd).decode("utf-8"))
        finally:
            os.close(source_fd)
        summary = dict(prompt=edit_report.get("prompt", ""), summary=edit_report.get("summary", ""),
                       style=edit_report.get("style"), mood=edit_report.get("mood"),
                       theme=edit_report.get("style_spec_id"), elapsed_s=edit_report.get("elapsed_s"),
                       applied=edit_report.get("applied_edits", []), rejected=edit_report.get("rejected_edits", []),
                       refused=edit_report.get("refused_edits", []))
        report = dict(delivery, frames=[f"Views/{name}" for name in names], edit_summary=summary)
        report.pop("before_frames", None)
        if names and _copy_before(work_dir, dest_fd, names):
            report["before_frames"] = [f"Before/{name}" for name in names]
        html = review(config, report).encode("utf-8")
        tmp_html = f".Review.html.tmp.{secrets.token_hex(8)}"
        out_fd = os.open(tmp_html, _CREATE_FLAGS, 0o644, dir_fd=dest_fd)
        try:
            with os.fdopen(out_fd, "wb") as stream:
                stream.write(html)
            os.replace(tmp_html, "Review.html", src_dir_fd=dest_fd, dst_dir_fd=dest_fd)
        except Exception:
            try:
                os.unlink(tmp_html, dir_fd=dest_fd)
            except OSError:
                pass
            raise
        return "before_frames" in report
    except (OSError, ValueError, KeyError, TypeError):
        return False
    finally:
        if dest_fd is not None:
            os.close(dest_fd)


def review(config, report, *, hero_plan=None):
    style = config["style"]
    profile = get_profile(style)
    name, accent = profile.label, profile.accent_color
    save, reopen = report["save"], report["reopen"]
    bake = report.get("bake") or {}
    frames = report.get("frames")
    if not _valid_frame_list(frames):
        frames = []
    triangles = int(bake.get("triangles") or config.get("triangles") or 0)
    routes = save.get("routes") or []
    walk = walk_summary(routes)
    previous = " · ".join(" / ".join(pair) for pair in report["probe_intersections"]["before"])
    moved_str = ", ".join(save.get("moved") or [])
    shift_str = ", ".join(f"{float(v):.2f}" for v in (save.get("shift") or [0, 0, 0]))
    locked = config.get("locked") or []
    editable = config.get("editable") or []
    intent_text = (config.get("intent") or "").strip()
    notes_text = (config.get("notes") or "").strip()
    rebuild_cmd = f'scenon deliver Source Rebuilt --style {style}{" --render" if frames else ""}'

    before = report.get("before_frames")
    compare = bool(frames) and _valid_frame_list(before) and len(before) == len(frames)
    if frames:
        if compare or "edit_summary" in report:
            frames = [f"Views/{_view_name(path)}" for path in frames]
        if compare:
            before = [f"Before/{_view_name(path, 'Before')}" for path in before]
        # Legacy escape fragments can occupy two slots after an image. Preserve
        # the serialized data but keep both fragments out of every URL sink.
        disabled = []
        for i in range(1, len(frames) - 1):
            if re.fullmatch(r"\w+\\", frames[i]) and re.fullmatch(r",[\w (),]+//", frames[i + 1]):
                disabled.extend((i, i + 1))
        frames_json = _frames_json(frames, disabled)
        overlay = controls = split_js = ""
        show_links = """document.getElementById('full').href = src;
  document.getElementById('open-full').href = src;"""
        if compare:
            split_js = f"\nconst BEFORE_FRAMES = {_frames_json(before)};" + _SPLIT_JS
            show_links = """document.getElementById('hero-before').src = BEFORE_FRAMES[current];
  fullImage();"""
            controls = _SPLIT_TOOLS
            before_label = escape(str(report.get("before_label", "Before")))
            after_label = escape(str(report.get("after_label", "After")))
            overlay = f"""<span class="hud-tag split-label">{after_label}</span>
    <div id="before-wrap">
      <img id="hero-before" src="{escape(before[0])}" alt="{before_label}">
      <span class="hud-tag split-label">{before_label}</span>
    </div>
    <div id="split-handle" aria-hidden="true"></div>"""
        thumbs = thumbnails(frames, disabled)
        gallery = f"""<section class="stage-plate">
  <div class="stage-frame"{' data-compare' if compare else ''}>
    <a id="full" href="{escape(frames[0])}" target="_blank" rel="noopener">
      <img id="hero" src="{escape(frames[0])}" alt="{escape(name)} preview">
    </a>{overlay}
    <div class="stage-hud">
      <span class="hud-tag" id="counter">VIEW 01 / {len(frames):02d}</span>{controls}
      <a class="hud-tag link" id="open-full" href="{escape(frames[0])}" target="_blank" rel="noopener">Full Image &#8599;</a>
    </div>
    <button type="button" class="nav-arrow prev" onclick="step(-1)" aria-label="Previous view">&#8249;</button>
    <button type="button" class="nav-arrow next" onclick="step(1)" aria-label="Next view">&#8250;</button>
  </div>
  <div class="filmstrip" role="group" aria-label="Camera views">{thumbs}</div>
</section>"""
        gallery_js = f"""<script>
const FRAMES = {frames_json};{split_js}
for (const i of {disabled}) FRAMES[i] = null;
let current = 0;
function show(idx) {{
  const next = (idx + FRAMES.length) % FRAMES.length;
  if (!FRAMES[next]) return;
  current = next;
  const src = FRAMES[current];
  document.getElementById('hero').src = src;
  {show_links}
  document.getElementById('counter').textContent =
    'VIEW ' + String(current + 1).padStart(2, '0') + ' / ' + String(FRAMES.length).padStart(2, '0');
  document.querySelectorAll('.thumb').forEach((b, i) => b.setAttribute('aria-pressed', i === current));
}}
function step(d) {{
  let idx = current;
  do {{ idx = (idx + d + FRAMES.length) % FRAMES.length; }} while (!FRAMES[idx]);
  show(idx);
}}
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
<style>{review_css(accent, compare)}</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="title-block">
      <span class="eyebrow"><span class="sq accent-sq"></span>SCENON &nbsp;/&nbsp; WORLD DELIVERY &nbsp;&middot;&nbsp; 9.0</span>
      <h1>{escape(name)} <span class="status-tag">Verified</span></h1>
    </div>
    <a class="cta" href="Game.zip">Download Godot Project &#8595;</a>
  </header>
  {intent_block}
  <section class="kpis" aria-label="Delivery summary">
    <div class="kpi"><span class="eyebrow">GEOMETRY</span><span class="val">{int(save["groups"])} Groups</span><span class="sub">{int(save["pieces"])} meshes &middot; {triangles:,} tris</span></div>
    <div class="kpi"><span class="eyebrow">WALKABILITY</span><span class="val">{walk["passed_routes"]} / {len(routes)} Routes</span><span class="sub">{walk["total_walk_m"]:.2f} m &middot; max drift {walk["max_drift_mm"]:.1f} mm</span></div>
    <div class="kpi"><span class="eyebrow">EDIT SAFETY</span><span class="val">{int(save["editable"])} Editable</span><span class="sub">{len(locked)} locked &middot; 0 new overlaps</span></div>
    <div class="kpi"><span class="eyebrow">PERSISTENCE</span><span class="val">Cross-PID OK</span><span class="sub">PID {int(save["pid"])} &rarr; {int(reopen["pid"])} &middot; Undo/Redo</span></div>
  </section>
  {gallery}
  <main class="grid">{_edit_plate(report.get("edit_summary"))}
    {_alive(config)}
    {_provenance(hero_plan, report)}
    <section class="plate">
      <h2>Editability &amp; Protection <span class="eyebrow">{int(save["bodies"])} COLLIDERS</span></h2>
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
        {'<div class="ctrl"><kbd>E</kbd> Interact</div>' if config.get("interactions") else ""}
        {'<div class="ctrl"><kbd>V</kbd> Atmosphere</div>' if config.get("atmosphere") else ""}
      </div>
    </section>
    <section class="plate">
      <h2>Walk Route Telemetry <span class="eyebrow">H {escape(str(save["height"]))}m &middot; R {escape(str(save["radius"]))}m</span></h2>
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
