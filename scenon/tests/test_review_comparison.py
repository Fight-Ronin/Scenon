"""Offline comparison controls, edit plates and successive rendered checkpoints."""
from copy import deepcopy
from html import escape
import json
import os
from pathlib import Path
import sys

from PIL import Image
import pytest

from scenon.core.json_io import write
from scenon.delivery.review import _copy_regular, attach_edit_comparison, review


CONFIG = {"style": "ink", "locked": ["Floor"], "editable": ["EndChair"]}
FRAMES = ["Views/01.png", "Views/00.png"]
BEFORE = ["Before/01.png", "Before/00.png"]
REPORT = dict(frames=FRAMES, save=dict(groups=3, pieces=8, editable=1, bodies=2, pid=10, height=1.7, radius=.2),
              reopen=dict(pid=11), probe_intersections=dict(before=[]))
EDIT = dict(delivery=REPORT, prompt="Refresh the terrace", summary="Added seating", style="ink",
            style_spec_id="copper", mood="golden", elapsed_s=2.75,
            applied_edits=[dict(op="upsert", uid="ParkBench"), dict(op="rotate", uid="EndChair"),
                           dict(op="remove", uid="SewingMachine")],
            rejected_edits=[dict(op="move", uid="Lamp", reason="Blocked path")])


def _payload(page, key):
    raw = page.split(f"const {key} = ", 1)[1].split(";\n", 1)[0]
    assert not any(c in raw for c in "<>&\u2028\u2029")
    return json.loads(raw)


def _no_comparison(page):
    for token in ("before-wrap", "hero-before", "split-handle", "split-range", "BEFORE_FRAMES", "data-split"):
        assert token not in page


def test_plain_review_and_headless_fallback():
    plain = review(CONFIG, REPORT)
    assert _payload(plain, "FRAMES") == FRAMES
    for text in ('id="hero" src="Views/01.png"', "VIEW 01 / 02", 'aria-label="Camera views"',
                 "Download Godot Project", "execCommand('copy')", "EndChair", "Walk Route Telemetry"):
        assert text in plain
    _no_comparison(plain)
    assert "Edit Turn Summary" not in plain
    headless = review(CONFIG, dict(REPORT, frames=[], before_frames=BEFORE))
    assert "Headless Physics" in headless and 'id="hero"' not in headless
    _no_comparison(headless)


@pytest.mark.parametrize("before", [None, [], BEFORE[:1], BEFORE * 2, tuple(BEFORE), "ab"])
def test_invalid_comparisons_do_not_change_gallery(before):
    assert review(CONFIG, dict(REPORT, before_frames=before, edit_summary=[])) == review(CONFIG, REPORT)


@pytest.mark.parametrize("bad", [None, 123, "", " \t"])
@pytest.mark.parametrize("prefix", [0, 1])
def test_invalid_frame_elements_disable_comparison(bad, prefix):
    frames, before = FRAMES[:prefix + 1], BEFORE[:prefix + 1]
    invalid = [*before[:prefix], bad]
    page = review(CONFIG, dict(REPORT, frames=frames, before_frames=invalid))
    _no_comparison(page)
    assert _payload(page, "FRAMES") == frames
    page = review(CONFIG, dict(REPORT, frames=[*frames[:prefix], bad], before_frames=before))
    _no_comparison(page)
    assert "Headless Physics" in page


@pytest.mark.parametrize("key", ["frames", "before_frames"])
@pytest.mark.parametrize("path", ["../other/01.png", r"Views\..\..\other\01.png", "Views/%2e%2e/01.png"])
def test_review_rejects_traversal_in_either_gallery(key, path):
    report = dict(REPORT)
    if key == "before_frames":
        report["before_frames"] = BEFORE
    report[key] = [report[key][0], path]
    with pytest.raises(ValueError, match="relative"):
        review(CONFIG, report)


def test_paired_views_controls_and_navigation():
    page = review(CONFIG, dict(REPORT, before_frames=BEFORE))
    assert _payload(page, "FRAMES") == FRAMES and _payload(page, "BEFORE_FRAMES") == BEFORE
    assert "Edit Turn Summary" not in page
    for text in ('id="hero" src="Views/01.png"', 'id="before-wrap"', 'id="hero-before" src="Before/01.png"',
                 'id="split-handle"', 'clip-path: inset(0 calc(100% - var(--split, 50%)) 0 0)',
                 'type="range" id="split-range" min="0" max="100" value="50" aria-label="Before and after comparison"',
                 'data-split="50" aria-pressed="true">Compare', 'data-split="0" aria-pressed="false">After',
                 'data-split="100" aria-pressed="false">Before', "pointerdown", "pointermove", "setPointerCapture",
                 "range.addEventListener('input'", 'onclick="show(1)"', "ArrowLeft", "ArrowRight"):
        assert text in page
    show = page.split("function show(idx)", 1)[1].split("function step", 1)[0]
    assert "FRAMES[current]" in show and "getElementById('hero').src" in show
    assert "getElementById('hero-before').src = BEFORE_FRAMES[current]" in show


def test_edit_plate_is_independent_and_handles_empty_turns():
    page = review(CONFIG, dict(REPORT, frames=[], edit_summary=dict(prompt="Only lighting", elapsed_s=0)))
    _no_comparison(page)
    assert "Only lighting" in page and "0 s" in page and "Rejected" not in page
    assert "Edit Turn Summary" in review(CONFIG, dict(REPORT, edit_summary={}))


def test_untrusted_labels_paths_and_edit_content():
    attack = """</script><script>alert('x')</script><img onerror="boom">&"""
    safe_attack = """<script>alert('x')<img onerror="boom">&"""
    paths = [f"Before/{safe_attack}.png", "Before/\"\u2028\u2029&.png"]
    summary = {key: key + attack for key in ("prompt", "summary", "theme", "style", "mood", "elapsed_s")}
    summary.update(applied=[dict(op="upsert", uid="applied" + attack)],
                   rejected=[dict(op="rotate", uid="rejected" + attack, reason="reason" + attack)])
    page = review(CONFIG, dict(REPORT, before_frames=paths, before_label="old" + attack,
                               after_label="new" + attack, edit_summary=summary))
    assert _payload(page, "BEFORE_FRAMES") == paths
    assert page.count("<script>") == page.count("</script>") == 2
    assert "<script>alert" not in page and "<img onerror" not in page
    assert f'src="{escape(paths[0])}"' in page
    for key in (*summary, "old", "new", "reason"):
        assert key + escape(attack) in page
    for bad in ("javascript:alert(1)", "Other/01.png", "Before/sub/01.png",
                "Before/./01.png", "Before/01.png?x", "Before/%30%31.png"):
        with pytest.raises(ValueError, match="relative"):
            review(CONFIG, dict(REPORT, before_frames=[bad, BEFORE[1]]))


def _views(folder, color, names=("00.png", "01.png")):
    folder.mkdir(parents=True)
    for i, name in enumerate(names):
        Image.new("RGB", (2, 2), (color, i, 0)).save(folder / name)
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def _render(dest, color=100):
    images = _views(dest / "Views", color)
    (dest / "Source").mkdir()
    write(dest / "Source/delivery.json", CONFIG)
    (dest / "Review.html").write_text(review(CONFIG, REPORT), encoding="utf-8")
    return images


def _images(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_sibling_then_chained_checkpoint_takes_precedence(tmp_path):
    work, dest, stage = tmp_path / "room_work", tmp_path / "turn", tmp_path / "next_work"
    work.mkdir()
    baseline = _views(tmp_path / "room/Views", 20)
    after = _render(dest)
    report = deepcopy(EDIT)
    assert attach_edit_comparison(dest, work, report, stage_dir=stage)
    assert report == EDIT
    assert _images(dest / "Before") == baseline
    assert _images(stage / "review_views") == after
    page = (dest / "Review.html").read_text(encoding="utf-8")
    assert _payload(page, "FRAMES") == FRAMES
    assert _payload(page, "BEFORE_FRAMES") == BEFORE
    for text in ("Edit Turn Summary", "Refresh the terrace", "Added seating", "copper", "ink", "golden",
                 "2.75 s", "+ ParkBench", "↻ EndChair", "× SewingMachine", "Rejected", "Lamp", "Blocked path"):
        assert text in page
    _views(tmp_path / "next/Views", 15)
    following = tmp_path / "following"
    _render(following, 200)
    assert attach_edit_comparison(following, stage, report)
    assert _images(following / "Before") == after


@pytest.mark.parametrize("names", [(), ("00.png",), ("00.png", "02.png"), ("00.png", "01.png", "02.png")])
def test_missing_or_mismatched_baseline_keeps_summary_and_next_render(tmp_path, names):
    dest, work, stage = tmp_path / "out", tmp_path / "a_work", tmp_path / "checkpoint"
    work.mkdir()
    if names:
        _views(work / "review_views", 20, names)
        _views(tmp_path / "a/Views", 30)  # A partial checkpoint must not fall back to an older sibling.
    after = _render(dest)
    assert not attach_edit_comparison(dest, work, EDIT, stage_dir=stage)
    assert _images(stage / "review_views") == after and not (dest / "Before").exists()
    page = (dest / "Review.html").read_text(encoding="utf-8")
    _no_comparison(page)
    assert "Refresh the terrace" in page and "Added seating" in page


@pytest.mark.parametrize("link", ["sibling", "views", "file", "checkpoint", "parent"])
def test_untrusted_baseline_cannot_redirect_copies(tmp_path, link):
    root = tmp_path / "root"
    work = root / (".._work" if link == "parent" else "a_work")
    work.mkdir(parents=True)
    dest = root / "out"
    _render(dest)
    _views(tmp_path / "Views", 1)
    if link == "sibling":
        (root / "a").symlink_to(tmp_path, target_is_directory=True)
    elif link == "views":
        (root / "a").mkdir()
        (root / "a/Views").symlink_to(tmp_path / "Views", target_is_directory=True)
    elif link == "file":
        _views(work / "review_views", 2, ("00.png",))
        (work / "review_views/01.png").symlink_to(tmp_path / "Views/01.png")
    elif link == "checkpoint":
        (work / "review_views").symlink_to(tmp_path / "Views", target_is_directory=True)
    assert not attach_edit_comparison(dest, work, EDIT)
    assert not (dest / "Before").exists()
    assert "Edit Turn Summary" in (dest / "Review.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("folder", ["room_work/review_views", "room/Views", "out/Views"])
def test_symlink_swap_at_open_cannot_copy_outside_file(tmp_path, monkeypatch, folder):
    root = tmp_path / "root"
    dest, work, stage = root / "out", root / "room_work", root / "stage"
    work.mkdir(parents=True)
    _render(dest)
    if folder != "out/Views":
        _views(root / folder, 20)
    source = (root / folder / "00.png").resolve()
    outside = tmp_path / "private.png"
    outside.write_bytes(b"private")
    original_open = os.open
    parent_stat = source.parent.stat()

    def swap_at_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get("dir_fd")
        is_target = path == source or (
            path == source.name and dir_fd is not None
            and os.path.samestat(os.fstat(dir_fd), parent_stat)
        )
        if is_target:
            source.unlink()
            source.symlink_to(outside)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_at_open)
    assert not attach_edit_comparison(dest, work, EDIT, stage_dir=stage)
    assert source.is_symlink()
    assert not (dest / "Before").exists()
    if folder == "out/Views":
        assert not (stage / "review_views").exists()
    _no_comparison((dest / "Review.html").read_text(encoding="utf-8"))


def test_copy_rejects_symlink_destination(tmp_path):
    source, dest, outside = (tmp_path / name for name in ("source", "dest", "outside"))
    source.write_bytes(b"render")
    outside.write_bytes(b"private")
    dest.symlink_to(outside)
    with pytest.raises(FileExistsError):
        _copy_regular(source, dest)
    assert dest.is_symlink() and outside.read_bytes() == b"private"


def test_copy_rejects_size_change_before_writing(tmp_path, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.write_bytes(b"render")
    original_fstat = os.fstat

    def truncate_after_stat(fd):
        info = original_fstat(fd)
        source.write_bytes(b"")
        return info

    monkeypatch.setattr(os, "fstat", truncate_after_stat)
    with pytest.raises(ValueError, match="changed"):
        _copy_regular(source, dest)
    assert not dest.exists()


@pytest.mark.parametrize("path", ["../other/01.png", "/Views/01.png", "other/01.png", "01.png",
                                  "Views/../Views/01.png", "Views/sub/01.png", "Views//01.png",
                                  "Views/./01.png", r"Views/..\01.png", "Views/%2e%2e%2f01.png"])
def test_noncanonical_frame_cannot_be_published(tmp_path, path):
    dest, work, stage = tmp_path / "out", tmp_path / "work", tmp_path / "stage"
    _render(dest)
    _views(work / "review_views", 20)
    page = dest / "Review.html"
    original = page.read_bytes()
    delivery = dict(REPORT, frames=[FRAMES[1], path])
    with pytest.raises(ValueError, match="relative"):
        review(CONFIG, dict(delivery, before_frames=BEFORE))
    assert not attach_edit_comparison(dest, work, dict(EDIT, delivery=delivery), stage_dir=stage)
    assert page.read_bytes() == original
    assert not (dest / "Before").exists() and not (stage / "review_views").exists()


def test_refused_edits_have_distinct_escaped_badges(tmp_path):
    dest = tmp_path / "out"
    _render(dest)
    refused = [dict(op="remove", uid="Floor<img>", reason="Locked & <protected>")]
    assert not attach_edit_comparison(dest, tmp_path, dict(EDIT, refused_edits=refused))
    page = (dest / "Review.html").read_text(encoding="utf-8")
    assert "Applied (3)" in page and "Rejected (1)" in page and "Refused (1)" in page
    assert '<span class="tag refused">⊘ Floor&lt;img&gt; · Locked &amp; &lt;protected&gt;</span>' in page
    assert "Floor<img>" not in page and "<protected>" not in page


def test_headless_edit_publishes_summary_without_comparison(tmp_path):
    dest, stage = tmp_path / "out", tmp_path / "stage"
    (dest / "Source").mkdir(parents=True)
    write(dest / "Source/delivery.json", CONFIG)
    delivery = dict(REPORT, frames=[], before_frames=BEFORE)
    page = dest / "Review.html"
    page.write_text(review(CONFIG, delivery), encoding="utf-8")
    _views(tmp_path / "review_views", 20)
    assert not attach_edit_comparison(dest, tmp_path, dict(EDIT, delivery=delivery), stage_dir=stage)
    html = page.read_text(encoding="utf-8")
    _no_comparison(html)
    assert "Headless Physics" in html and "Edit Turn Summary" in html
    assert "Refresh the terrace" in html and "Added seating" in html and "+ ParkBench" in html
    assert not (dest / "Before").exists() and not stage.exists()


def test_missing_render_leaves_existing_review_intact(tmp_path):
    dest = tmp_path / "out"
    _render(dest)
    previous = (dest / "Review.html").read_bytes()
    (dest / "Views/01.png").unlink()
    assert not attach_edit_comparison(dest, tmp_path, EDIT)
    assert (dest / "Review.html").read_bytes() == previous


def test_edit_world_publishes_comparison_before_checkpoint_rename(tmp_path, monkeypatch):
    from scenon.create.edit import edit_world
    from scenon.tests.test_edit import _work

    work = _work(tmp_path / "input", style="toon")
    baseline = _views(work / "review_views", 12)
    dest, out = tmp_path / "out", tmp_path / "checkpoint"

    def deliver(source, destination, style, engine, *, settings, render):
        assert render
        _render(destination)
        return REPORT

    monkeypatch.setattr("scenon.delivery.build.deliver", deliver)
    result = edit_world(work, dest, "Warm lighting", out_work=out, render=True, godot=sys.executable,
                        runner=lambda *args: json.dumps(dict(summary="Adjusted light", edits=[])))
    page = Path(result["review_html"]).read_text(encoding="utf-8")
    assert "Warm lighting" in page and "Adjusted light" in page and f'{result["elapsed_s"]} s' in page
    assert _images(dest / "Before") == baseline
    assert _images(out / "review_views") == _images(dest / "Views")


def test_copy_regular_blocks_intermediate_directory_symlink(tmp_path):
    from scenon.delivery.review import _copy_regular

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "00.png").write_bytes(b"secret")
    link = tmp_path / "nested"
    link.symlink_to(outside)
    dest = tmp_path / "copied.png"
    with pytest.raises((OSError, ValueError)):
        _copy_regular(link / "00.png", dest)
    assert not dest.exists()


@pytest.mark.parametrize("path", [
    ".. ", "%2e%2e ", "Views/.. /01.png", "Views/01.png?x=1", "Views/01.png#frag",
    "Views/01.png?", "Views/01.png#", "Views/01.png%23", "%20Views/01.png", "Views/01.png%20",
])
def test_plain_gallery_rejects_browser_normalized_traversal(path):
    with pytest.raises(ValueError, match="relative"):
        review(CONFIG, dict(REPORT, frames=[FRAMES[0], path]))


def _png_chunk(ctype: bytes, body: bytes) -> bytes:
    import zlib
    return len(body).to_bytes(4, "big") + ctype + body + (zlib.crc32(ctype + body) & 0xFFFFFFFF).to_bytes(4, "big")


def _raw_png(w: int, h: int, raw: bytes) -> bytes:
    import zlib
    ihdr = w.to_bytes(4, "big") + h.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(raw)) + _png_chunk(b"IEND", b"")


@pytest.mark.parametrize("payload", [
    b"",
    b"not-a-png",
    b"\x89PNG\r\n\x1a\ntruncated",
    b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", (2).to_bytes(4, "big") + (2).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00")
    + _png_chunk(b"IEND", b""),
    b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", (2).to_bytes(4, "big") + (2).to_bytes(4, "big") + b"\x08\x02\x00\x00\x00")
    + _png_chunk(b"IDAT", b"corrupt-zlib-bytes") + _png_chunk(b"IEND", b""),
    _raw_png(2, 2, bytes(7)),
    _raw_png(15000, 15000, bytes(7)),
    _raw_png(2, 1, bytes(7))[:33] + _raw_png(2, 2, bytes(7))[8:],
])
def test_empty_or_corrupt_baseline_png_disables_comparison(tmp_path, payload):
    dest, work = tmp_path / "out", tmp_path / "room_work"
    _render(dest)
    views = work / "review_views"
    views.mkdir(parents=True)
    (views / "00.png").write_bytes(payload)
    (views / "01.png").write_bytes(payload)
    assert not attach_edit_comparison(dest, work, EDIT)
    assert not (dest / "Before").exists()
    html = (dest / "Review.html").read_text(encoding="utf-8")
    _no_comparison(html)
    assert "Edit Turn Summary" in html
