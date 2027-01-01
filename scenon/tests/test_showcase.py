"""Offline dossiers, delivery summaries and the multi-world comparison CLI."""
import base64
from html import escape
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from urllib.parse import unquote

import pytest

from scenon.cli import main
from scenon.core.atmosphere import build_alive_settings
from scenon.core.json_io import read, write
from scenon.delivery import showcase as sc
from scenon.delivery.config import prepare, validate
from scenon.delivery.review import review
from scenon.tests.test_hero_assets import room


ATTACK = """</script><script>alert('x')</script><img onerror="x">&"""
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAE"
                       "hQGAhKmMIQAAAABJRU5ErkJggg==")
PLAN = dict(theme_id="hearth", style_spec_sha256="1234567890abcdef" * 4,
            assets=dict(a={"route": "local_library"}, b={"route": "cloud_concept_3d"},
                        c={"route": "procedural_uv_fallback"}, d={"route": "local_library"}),
            replaced_uids=["chair"])
ROUTES = dict(cloud_concept_3d=1, local_library=2, procedural_uv_fallback=1, replaced_uids=["chair"])
REPORT = dict(save=dict(groups=10, pieces=22, bodies=8, pid=5, height=1.65, radius=.18, editable=3,
                        routes=[dict(id="spawn", passed=True, requested=2, metres=1.9, max_lateral_m=.002),
                                dict(id="return", passed=False, requested=2, metres=1.1, max_lateral_m=.003)]),
              reopen=dict(pid=8), bake=dict(triangles=12000), probe_intersections=dict(before=[]))
ALIVE = build_alive_settings({"Chair": {}, "Lamp": {}, "Door": {}, "Painting": {}}, {}, None, [],
                             style="genshin", outdoor=True)
CONFIG = dict(style="ink", mood="night", **ALIVE)


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "world #1 & 'ink'"
    (root / "Views").mkdir(parents=True)
    (root / "Source").mkdir()
    for name in ("01.png", "00.png"):
        (root / "Views" / name).write_bytes(PNG)
    write(root / "verified.json", REPORT)
    write(root / "Source/delivery.json", CONFIG)
    write(root / "Source/restyle_asset_plan.json", PLAN)
    (root / "Review.html").touch()
    (root / "Game.zip").touch()
    return root


@pytest.fixture
def temporal(tmp_path):
    path = tmp_path / "temporal_report.json"
    write(path, dict(passed=True, tracks={
        "walk_glide": dict(second_order_luma_jump=.4, lowfreq_second_order_mean=1.5),
        "micro_pan": dict(second_order_p99=7, dark_edge_churn_p95=.01, highlight_sparkle_ratio=.0003),
    }))
    return path


def _payload(page, name="WORLDS"):
    line = page.split(f"const {name} = ", 1)[1].split(";\n", 1)[0]
    assert not any(c in line for c in "<>&\u2028\u2029")
    return json.loads(line)


def test_review_v2_plates_and_controls():
    plain = review({"style": "ink"}, REPORT)
    alive, hero = "Alive World &amp; Interactions", "Hero Asset Provenance"
    assert "9.0" in plain and "8.7" not in plain and "#f06a50" in plain
    assert all(x not in plain for x in (alive, hero, "<kbd>E</kbd>", "<kbd>V</kbd>"))
    assert "Headless Physics" in plain and "execCommand('copy')" in plain
    for key, shortcut, other in [("interactions", "E", "V"), ("atmosphere", "V", "E")]:
        page = review({"style": "ink", key: CONFIG[key]}, REPORT)
        assert alive in page and hero not in page and f"<kbd>{shortcut}</kbd>" in page
        assert f"<kbd>{other}</kbd>" not in page
    page = review(CONFIG, REPORT, hero_plan=PLAN)
    for text in (alive, hero, "petals", "Outdoor", "Density", "Wind", "Flicker", "#fff8e8", "#ffd8b0",
                 "<kbd>E</kbd> Interact", "<kbd>V</kbd> Atmosphere", "hearth", "1234567890ab", "chair"):
        assert text in page
    for kind in ("Lamp", "Door", "Seat", "Inspect"):
        assert f"{kind} <strong>1</strong>" in page
    assert "1234567890abcdef" not in page
    fallback = review({"style": "ink"}, dict(REPORT, hero_routes=ROUTES))
    assert hero in fallback and alive not in fallback
    for key, count in list(ROUTES.items())[:3]:
        assert f"{key}</code><strong>{count}" in page and f"{key}</code><strong>{count}" in fallback


def test_review_xss_and_chip_limit():
    bad = "#aabbcc;background:url(evil)"
    rows = [dict(kind="inspect", uid="uid"+ATTACK, caption="caption"+ATTACK, label="label"+ATTACK)] * 20
    config = dict(CONFIG, interactions=rows, atmosphere=dict(ALIVE["atmosphere"], preset="preset"+ATTACK,
                                                            color=bad, secondary_color='" onclick="evil'))
    plan = dict(PLAN, theme_id="theme"+ATTACK, replaced_uids=["hero"+ATTACK])
    page = review(config, REPORT, hero_plan=plan)
    assert ATTACK not in page and bad not in page and 'onclick="evil' not in page
    for field in ("theme", "hero", "preset", "uid", "caption", "label"):
        assert field + escape(ATTACK) in page
    assert page.count("label" + escape(ATTACK)) == 18 and "+2 more" in page
    with pytest.raises(ValueError):
        review(CONFIG, dict(REPORT, frames=["javascript:alert(1)"]))


@pytest.mark.parametrize("path", [
    "/abs.png", " //example.org/x", "file:///tmp/x", "not a scheme:x/y", "javascript%253aalert(1)",
    r"Views\00.png", "Views/%255c00.png", "Views/00.png\\", "a\\", "Views/../x", "Views/%2e%2E/x",
    "Views/%252e%252e%252fx", "%252F%252Fhost/x", "Views/..%3fx", "Views/%2500.png",
    *(f"Views/a{chr(c)}b.png" for c in (*range(32), 127)),
])
def test_review_rejects_unsafe_frame_urls(path):
    with pytest.raises(ValueError, match="relative"):
        review(CONFIG, dict(REPORT, frames=[path]))


def test_review_legacy_escape_token_is_inert():
    page = review(CONFIG, dict(REPORT, frames=["Views/00.png", "a\\", ", alert(1)//"]))
    assert 'src="a\\"' not in page and 'href="a\\"' not in page
    assert page.count('disabled>Unavailable') == 2 and 'for (const i of [1, 2]) FRAMES[i] = null' in page
    with pytest.raises(ValueError, match="relative"):
        review(CONFIG, dict(REPORT, frames=["Views/00.png", "a\\"]))


def test_restyle_regenerates_review_from_published_settings(room, tmp_path, monkeypatch):
    from scenon.create.restyle import restyle_world
    from scenon.tests.test_theme_heroes import BriefProvider, _checkpoint

    def publish(source, dest, style, engine, *, settings, render):
        dest.mkdir(parents=True, exist_ok=True)
        prepare(source, dest / "Source", style, settings)
        (dest / "Review.html").write_text("initial review")
        (dest / "Review.html").chmod(0o640)
        os.link(dest / "Review.html", tmp_path / "old.html")
        return REPORT

    work, dest = tmp_path / "work", tmp_path / "dest"
    _checkpoint(room, work)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    monkeypatch.setattr("scenon.delivery.build.deliver", publish)
    result = restyle_world(work, dest, style_spec="medieval_tavern", alive=True, hero_provider=BriefProvider())
    page = Path(result["review_html"]).read_text()
    assert (tmp_path / "old.html").read_text() == "initial review"
    assert stat.S_IMODE((dest / "Review.html").stat().st_mode) == 0o640
    plan = read(dest / "Source/restyle_asset_plan.json")
    config = read(dest / "Source/delivery.json")
    assert config["theme_id"] == "medieval_tavern"
    assert config["style_spec_sha256"] == plan["style_spec_sha256"] == result["style_spec_sha256"]
    assert result["hero_routes"]["local_library"] == 1
    assert "Hero Asset Provenance" in page and plan["style_spec_sha256"][:12] in page
    assert "Alive World &amp; Interactions" in page and "hearth_embers" in page
    assert "12,000 tris" in page and "medieval_tavern" in page


@pytest.mark.parametrize("field,value", [
    ("theme_id", ""), ("theme_id", "   "), ("theme_id", "a" * 41), ("theme_id", 1),
    ("theme_id", "x"), ("theme_id", "_sky"), ("theme_id", "Sky"), ("theme_id", "sky.blue"),
    ("style_spec_sha256", None), ("style_spec_sha256", "f" * 63), ("style_spec_sha256", "g" * 64),
])
def test_invalid_theme_provenance(field, value):
    with pytest.raises(ValueError, match=field):
        validate({field: value}, set())


def test_showcase_theme_from_delivery_without_plan(world, tmp_path):
    (world / "Source/restyle_asset_plan.json").unlink()
    digest = "1234567890abCDef" * 4
    write(world / "Source/delivery.json", dict(CONFIG, theme_id="astral_art_deco", style_spec_sha256=digest))
    page = sc.build_showcase(tmp_path / "index.html", [world]).read_text()
    variant, = _payload(page)
    assert variant["theme_id"] == "astral_art_deco" and variant["style_spec_sha256"] == digest
    assert variant["hero_routes"] is None
    assert "<td>Anime · Ink<small>astral_art_deco · 1234567890ab</small></td>" in page


@pytest.mark.parametrize("source", ["plan", "config"])
@pytest.mark.parametrize("digest", [None, "", 123, "a" * 16, "g" * 64, "a" * 65])
def test_showcase_rejects_invalid_digest(world, source, digest):
    plan = world / "Source/restyle_asset_plan.json"
    if source == "plan":
        write(plan, dict(PLAN, style_spec_sha256=digest))
        write(world / "Source/delivery.json", dict(CONFIG, style_spec_sha256="a" * 64))
    else:
        plan.unlink()
        write(world / "Source/delivery.json", dict(CONFIG, theme_id="garden", style_spec_sha256=digest))
    with pytest.raises(ValueError, match="style_spec_sha256"):
        sc.load_variant(world)


@pytest.mark.parametrize("provenance,theme_id,digest", [
    ({"theme_id": "hearth"}, "hearth", None),
    ({"style_spec_sha256": "b" * 64}, None, "b" * 64),
    ({}, "garden", "a" * 64),
])
def test_showcase_never_combines_plan_and_config_provenance(world, provenance, theme_id, digest):
    write(world / "Source/restyle_asset_plan.json", dict(provenance, assets=PLAN["assets"]))
    write(world / "Source/delivery.json", dict(CONFIG, theme_id="garden", style_spec_sha256="a" * 64))
    variant = sc.load_variant(world)
    assert variant["theme_id"] == theme_id
    assert variant.get("style_spec_sha256") == digest


def test_variant_and_proof(world, temporal, tmp_path):
    write(world / "Source/delivery.json", dict(CONFIG, theme_id="fallback", style_spec_sha256="a" * 64))
    out = tmp_path / "other"
    data = sc.load_variant(world, label="Ink", temporal_path=temporal, out_dir=out)
    assert (data["id"], data["label"], data["style"], data["style_label"], data["accent_color"]) == (
        world.name, "Ink", "ink", "Anime · Ink", "#f06a50")
    assert data["theme_id"] == "hearth" and data["mood"] == "night" and data["outdoor"]
    assert data["style_spec_sha256"] == PLAN["style_spec_sha256"]
    assert [data[k] for k in ("groups", "pieces", "triangles", "passed_routes", "total_routes",
                              "total_walk_m", "max_drift_mm")] == [10, 22, 12000, 1, 2, 3, 3]
    assert data["hero_routes"] == ROUTES
    assert data["interaction_counts"] == dict(lamp=1, seat=1, door=1, inspect=1)
    assert data["interactions_total"] == 4 and data["atmosphere"]["preset"] == "petals"
    assert "bounds" not in data["atmosphere"]
    assert data["temporal"] == dict(passed=True, walk_glide_2nd=.4, walk_glide_lf=1.5, micro_pan_p99=7,
                                    dark_edge_churn_p95=.01, highlight_sparkle_ratio=.0003)
    assert [v["name"] for v in data["views"]] == ["00.png", "01.png"]
    for key, name in (("review_href", "Review.html"), ("game_zip_href", "Game.zip")):
        assert unquote(data[key]) == f"../{world.name}/{name}"
    a, b = (world / "Views" / name for name in ("00.png", "01.png"))
    assert sc.load_ab_pair("a", a, "b", b, title="proof", out_dir=out) == dict(
        title="proof", label_a="a", label_b="b", src_a=data["views"][0]["src"], src_b=data["views"][1]["src"])
    for path in ("Game.zip", "Review.html", "Source/restyle_asset_plan.json"):
        (world / path).unlink()
    write(world / "Source/delivery.json", {"style": "toon"})
    bare = sc.load_variant(world, out_dir=out)
    assert not bare.get("hero_routes") and not bare["atmosphere"] and not bare["interactions_total"]
    assert "style_spec_sha256" not in bare
    assert not set(bare).intersection(("game_zip_href", "review_href", "temporal"))


def test_temporal_attribution(world, temporal):
    report = dict(read(temporal), style="ink", delivered_dir=str(world / "Source/.."))
    write(temporal, report)
    assert sc.load_variant(world, temporal_path=temporal)["temporal"]["passed"]
    for key, value in (("style", "toon"), ("delivered_dir", str(world.parent)), ("delivered_dir", None)):
        write(temporal, {**report, key: value})
        with pytest.raises(ValueError, match=key):
            sc.load_variant(world, temporal_path=temporal)


def test_verified_frames_and_camera_metadata(world):
    frames = ["Views/00.png", "Views/01.png"]
    for invalid in ([], frames[:1], frames + frames[:1], frames + ["Views/02.png"], ["Views/00.png", None],
                    ["../00.png", "Views/01.png"], frames[0]):
        write(world / "verified.json", dict(REPORT, frames=invalid))
        with pytest.raises(ValueError, match="frames"):
            sc.load_variant(world)
    camera = dict(eye=[1, 2, 3], at=[0, 0, 0])
    cameras = [camera, dict(camera, eye=[1.01, 2, 3], fov=55.1), dict(camera, fov=56)]
    write(world / "Source/delivery.json", dict(CONFIG, views=cameras))
    write(world / "verified.json", dict(REPORT, frames=frames[::-1]))
    a, b = sc.load_variant(world)["views"]
    assert a["camera"] == dict(camera, up=[0, 1, 0], fov=55)
    assert a["camera_key"] == b["camera_key"]
    write(world / "verified.json", REPORT)
    (world / frames[1]).rename(world / "Views/02.png")
    a, c = sc.load_variant(world)["views"]
    assert c["camera"]["fov"] == 56 and a["camera_key"] != c["camera_key"]


@pytest.mark.parametrize("path", ["verified.json", "Source/delivery.json", "Source/restyle_asset_plan.json",
                                  "Views", "Views/00.png", "Review.html", "Game.zip"])
def test_reject_symlink(world, tmp_path, path):
    link = world / path
    saved = link.rename(tmp_path / "saved")
    link.symlink_to(saved)
    with pytest.raises(ValueError, match="Unsafe"):
        sc.load_variant(world, out_dir=tmp_path)


def test_reject_missing_invalid_and_empty(world):
    path = world / "verified.json"
    path.unlink()
    with pytest.raises(ValueError, match="verified.json"):
        sc.load_variant(world)
    for invalid in ([], {}, {"save": [], "reopen": {}}, {"save": {}, "reopen": 0}):
        write(path, invalid)
        with pytest.raises(ValueError, match="save and reopen"):
            sc.load_variant(world)
    write(path, REPORT)
    (world / "Views/01.png").write_bytes(b"not PNG")
    with pytest.raises(ValueError, match="PNG"):
        sc.load_variant(world)
    for png in (world / "Views").iterdir():
        png.unlink()
    with pytest.raises(ValueError, match="Views"):
        sc.load_variant(world)


def test_paths(world, tmp_path, temporal):
    png = world / "Views/00.png"
    link = tmp_path / "link.png"
    link.symlink_to(png)
    for bad in (link, world / "missing.png", world / "Game.zip", world / "Views/../Views/00.png", world):
        for a, b in ((png, bad), (bad, png)):
            with pytest.raises(ValueError):
                sc.load_ab_pair("a", a, "b", b)
    with pytest.raises(ValueError):
        sc.load_variant(world / "Source/..")
    temporal_link = tmp_path / "t"
    temporal_link.symlink_to(temporal)
    with pytest.raises(ValueError):
        sc.load_variant(world, temporal_path=temporal_link)
    with pytest.raises(ValueError):
        sc.build_showcase(link, [world])
    assert png.read_bytes() == PNG


@pytest.mark.parametrize("embed", [True, False])
def test_offline_cli_and_stage(tmp_path, world, temporal, embed):
    out = tmp_path / "nested" / "index.html"
    proof = f"Lamp|On|{world}/Views/00.png|Off|{world}/Views/01.png"
    main(["showcase", str(out), str(world), str(world), "--labels", "One", "Two", "--temporal",
          "none", str(temporal), "--ab", proof, proof, "--ab", proof] + (["--embed"] if embed else []))
    page = out.read_text()
    worlds, proofs = _payload(page), _payload(page, "PROOFS")
    assert len(proofs) == 3 and proofs[0]["title"] == "Lamp"
    assert "temporal" not in worlds[0] and worlds[1]["temporal"]["passed"]
    assert "PASS" in page and "edge_p95 1.00%" in page and "sparkle 0.030%" in page
    assert not re.search("https?://", page) and "innerHTML" not in page
    for token in ("Compare", "Single", "Grid", "Back to Worlds", "A/B Proof Strip", "setPointerCapture",
                  "clip-path: inset(0 calc(100% - var(--split)) 0 0)", 'aria-label="Comparison split"',
                  'type="range" min="0" max="100"', 'role="group"', "aria-pressed", "Telemetry &amp; Provenance"):
        assert token in page
    assert proofs[0]["src_a"] == worlds[0]["views"][0]["src"]
    if embed:
        uri = "data:image/png;base64," + base64.b64encode(PNG).decode()
        assert proofs[0]["src_b"] == uri
        assert "Review.html" not in page and "Game.zip" not in page
    else:
        assert "data:image/png;base64," not in page
        assert "../world%20%231%20%26%20%27ink%27/Views/01.png" in page
        assert "Review.html" in page and "Game.zip" in page


def test_limits_and_atomic_replacement(world, tmp_path, monkeypatch):
    out = tmp_path / "demo.html"
    assert sc.build_showcase(out, [world], temporals=[""]) == out
    original = out.read_bytes()
    assert b"A/B Proof Strip" not in original
    monkeypatch.setattr(sc, "MAX_IMAGE_BYTES", len(PNG) - 1)
    with pytest.raises(ValueError, match="image limit"):
        sc.build_showcase(out, [world], embed=True)
    path = world / "Views/00.png"
    with pytest.raises(ValueError, match="image limit"):
        sc.load_ab_pair("a", path, "b", path, embed=True)
    monkeypatch.setattr(sc, "MAX_IMAGE_BYTES", len(PNG))
    monkeypatch.setattr(sc, "MAX_HTML_BYTES", 15000)
    with pytest.raises(ValueError, match="HTML"):
        sc.build_showcase(out, [world], title="界" * 6000, embed=True)
    assert out.read_bytes() == original
    monkeypatch.setattr(sc, "MAX_HTML_BYTES", 1)
    with pytest.raises(ValueError, match="HTML"):
        sc.build_showcase(out, [world], embed=True)
    assert out.read_bytes() == original


def test_showcase_xss(world, tmp_path):
    value = ATTACK + "\u2028\u2029" + "\\"
    write(world / "Source/restyle_asset_plan.json", dict(PLAN, theme_id=ATTACK, replaced_uids=[ATTACK]))
    config = read(world / "Source/delivery.json")
    config["atmosphere"].update(preset=ATTACK, color="red;position:absolute")
    write(world / "Source/delivery.json", config)
    path = world / "Views/00.png"
    page = sc.build_showcase(tmp_path / "out.html", [world], labels=[value], title=ATTACK,
                             subtitle=ATTACK, ab_pairs=[(value, value, path, value, path)]).read_text()
    assert page.count("<script>") == page.count("</script>") == 1
    assert ATTACK not in page and "<img onerror" not in page and "red;position" not in page
    assert page.count(escape(ATTACK)) >= 6
    w = _payload(page)[0]
    assert w["label"] == value and w["theme_id"] == w["hero_routes"]["replaced_uids"][0] == ATTACK
    assert all(_payload(page, "PROOFS")[0][k] == value for k in ("title", "label_a", "label_b"))
    assert all(code in page for code in (r"\u003c", r"\u003e", r"\u0026", r"\u2028", r"\u2029"))
    with pytest.raises(ValueError):
        sc.render_showcase("bad", [dict(w, review_href="javascript:alert(1)")])


def test_argument_validation(world, tmp_path, capsys):
    out = tmp_path / "index.html"
    with pytest.raises(ValueError, match="delivery"):
        sc.build_showcase(out, [])
    for key in ("labels", "temporals"):
        with pytest.raises(ValueError, match="one entry"):
            sc.build_showcase(out, [world], **{key: ["a", "b"]})
    for spec in ("too|few", "one|two|three| |five", "1|2|3|4|5|6"):
        with pytest.raises(SystemExit) as exc:
            main(["showcase", str(out), str(world), "--ab", spec])
        assert exc.value.code == 2
        assert "error: --ab expects" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("mode", [0o600, 0o640])
def test_atomic_replacement_writes_privately(world, tmp_path, monkeypatch, mode):
    out = tmp_path / "show.html"
    out.write_text("old")
    out.chmod(mode)
    fdopen, replace = os.fdopen, os.replace
    modes = []

    def observe_fdopen(fd, *args, **kwargs):
        modes.append(("open", stat.S_IMODE(os.fstat(fd).st_mode)))
        stream = fdopen(fd, *args, **kwargs)
        write_text = stream.write

        def observe_write(text):
            modes.append(("write", stat.S_IMODE(os.fstat(fd).st_mode)))
            return write_text(text)

        stream.write = observe_write
        return stream

    def observe_replace(tmp, dest):
        modes.append(("replace", stat.S_IMODE(tmp.stat().st_mode)))
        return replace(tmp, dest)

    monkeypatch.setattr(os, "fdopen", observe_fdopen)
    monkeypatch.setattr(os, "replace", observe_replace)
    previous = os.umask(0o022)
    try:
        sc.build_showcase(out, [world])
    finally:
        os.umask(previous)
    assert modes == [("open", 0o600), ("write", 0o600), ("replace", mode)]
    assert stat.S_IMODE(out.stat().st_mode) == mode


@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_atomic_permissions_and_failed_replace(world, tmp_path, monkeypatch, mask):
    out = tmp_path / "show.html"
    previous = os.umask(mask)
    try:
        sc.build_showcase(out, [world])
    finally:
        os.umask(previous)
    assert stat.S_IMODE(out.stat().st_mode) == 0o666 & ~mask
    out.chmod(0o640)
    sc.build_showcase(out, [world], title="Old title")
    assert stat.S_IMODE(out.stat().st_mode) == 0o640
    contents = out.read_bytes()
    files = set(tmp_path.iterdir())

    def fail(tmp, dest):
        assert dest == out and tmp.parent == out.parent and tmp != out
        assert "New title" in tmp.read_text()
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        sc.build_showcase(out, [world], title="New title")
    assert out.read_bytes() == contents and set(tmp_path.iterdir()) == files


def test_no_site_packages(world, tmp_path):
    cmd = [sys.executable, "-E", "-B", "-S", "-m", "scenon", "showcase"]
    for args in (["--help"], [str(tmp_path / "show.html"), str(world), "--embed"]):
        run = subprocess.run(cmd + args, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        assert "--embed" in run.stdout or "show.html" in run.stdout


JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
DOM = """
class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.style = {setProperty() {}};
    this.classList = {toggle() {}};
    this.value = '50';
    this.scrollLeft = this.offsetLeft = this.offsetWidth = this.clientWidth = 0;
  }
  get firstChild() { return this.children[0]; }
  get lastChild() { return this.children[this.children.length-1]; }
  append(el) { this.children.push(el); el.parent = this; }
  remove() { this.parent.children.splice(this.parent.children.indexOf(this), 1); }
  replaceChildren() { this.children = []; }
  setAttribute(k,v) { this[k] = v; }
  getAttribute(k) { return this[k]; }
  querySelectorAll(tag) { return this.children.filter(el => el.tag === tag); }
  scrollIntoView() {}
}
const document = {
  createElement: tag => new Element(tag),
  getElementById: id => elements[id],
  addEventListener(event, callback) { this[event] = callback; }
};
function keypress(key) {
  document.keydown({key, target:{matches:()=>false}, preventDefault(){}});
}
function check(ok, message) { if (!ok) throw Error(message); }
function pill(side, i) { $(side).querySelectorAll('button')[i].onclick(); }
"""


def _run_stage(tmp_path, page, checks):
    if not JSC.is_file():
        pytest.skip("macOS JavaScriptCore shell unavailable")
    ids = re.findall(r'<\w+[^>]* id="([^"]+)"', page)
    setup = f"const elements = Object.fromEntries({json.dumps(ids)}.map(id => [id, new Element(id)]));"
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    path = tmp_path / "stage.js"
    path.write_text("\n".join((DOM, setup, script, checks, 'print("stage passed");')), encoding="utf-8")
    result = subprocess.run([str(JSC), str(path)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0 and "stage passed" in result.stdout, result.stdout + result.stderr


@pytest.fixture
def stage_page(tmp_path):
    roots = []
    for name, eyes in (("A", [0, 1, 2, 3, 4]), ("B", [0, 2, 1, 3, 8, 9]), ("C", [7])):
        root = tmp_path / name
        roots.append(root)
        (root / "Source").mkdir(parents=True)
        (root / "Views").mkdir()
        cameras = [dict(eye=[x, 1, 2], at=[0, 0, 0]) for x in eyes]
        write(root / "Source/delivery.json", dict(CONFIG, views=cameras))
        write(root / "verified.json", REPORT)
        for i in range(len(eyes)):
            (root / "Views" / f"{i:02d}.png").write_bytes(PNG)
    pairs = [(title, "Left", roots[0]/"Views/00.png", "Right", roots[1]/"Views/00.png")
             for title in ("Before", "After")]
    return sc.build_showcase(tmp_path / "stage.html", roots, ab_pairs=pairs).read_text()


def test_js_camera_matching_and_mode_changes(stage_page, tmp_path):
    _run_stage(tmp_path, stage_page, """
check(film.children.length === 4 && !$('shared').hidden, 'shared count');
check($('shared').textContent.includes('4 shared'), 'shared badge');
film.children[1].onclick();
check($('a').src === 'A/Views/01.png' && $('b').src === 'B/Views/02.png', 'match by key');
$('grid').onclick();
const matrix = $('matrix');
check(matrix.children[1].firstChild.src === 'B/Views/02.png', 'grid aligned');
check(matrix.children[2].disabled && !matrix.children[2].querySelectorAll('img').length, 'missing');
film.children[4].onclick();
check(matrix.children[1].firstChild.textContent.includes('No matching view'), 'same name, different camera');
check(matrix.children[1].disabled && !matrix.children[1].querySelectorAll('img').length, 'no wrong camera');
film.children[1].onclick();
matrix.children[1].onclick();
check(mode === 'single' && $('a').src === 'B/Views/02.png', 'open matched grid camera');
check(film.children.length === 6 && $('shared').hidden, 'all single views');
film.children[5].onclick();
check($('a').src === 'B/Views/05.png', 'extra single camera');
keypress('c');
check(view === 3 && film.children.length === 4, 'clamp to shared views');
pill('right', 2);
keypress('ArrowRight');
check(stage.hidden && film.hidden && $('counter').textContent === 'No matching view', 'disjoint cameras');
keypress('s');
check(film.children.length === 1 && $('a').src === 'C/Views/00.png', 'recover from empty compare');
keypress('g');
keypress('c');
pill('right', 1);
check(!stage.hidden && film.children.length === 4, 'compare restored');
""")


def test_js_truncated_camera_metadata(tmp_path):
    anchor, peer = tmp_path / "A", tmp_path / "B"
    for root, count in ((anchor, 6), (peer, 8)):
        (root / "Source").mkdir(parents=True)
        (root / "Views").mkdir()
        cameras = [dict(eye=[i, 1, 2], at=[0, 0, 0]) for i in range(count)]
        write(root / "Source/delivery.json", dict(CONFIG, views=cameras))
        write(root / "verified.json", REPORT)
        for i in range(8):
            (root / "Views" / f"{i:02d}.png").write_bytes(PNG)
    page = sc.build_showcase(tmp_path / "stage.html", [anchor, peer]).read_text()
    _run_stage(tmp_path, page, """
check(mode === 'compare' && film.children.length === 6, 'only shared cameras');
$('single').onclick();
check(film.children.length === 8, 'all anchor views');
film.children[7].onclick();
$('grid').onclick();
const [anchor, peer] = $('matrix').children;
check(anchor.firstChild.src === 'A/Views/07.png', 'keep selected anchor view');
check(peer.disabled && peer.firstChild.textContent.includes('No matching view'), 'unmatched peer');
check(!peer.querySelectorAll('img').length, 'no filename fallback for a peer with camera metadata');
""")


def test_grid_placeholder_aspect_ratio():
    assert re.search(r"#matrix button:disabled\s*\{[^}]*aspect-ratio:16/9", sc.SHOWCASE_CSS)


@pytest.mark.parametrize("start", ["single", "grid", "compare"])
def test_js_proof_restore(stage_page, tmp_path, start):
    _run_stage(tmp_path, stage_page, f"""
pill('left', 1);
pill('right', 0);
$('{start}').onclick();
film.children[3].onclick();
function checkState() {{
  check(mode === '{start}' && a === 1 && b === 0 && active === 0 && view === 3, 'restore all fields');
  check($('back').hidden && !film.hidden && film.children[3]['aria-pressed'] === 'true', 'restore UI');
}}
checkState();
$('proofs').children[0].onclick();
check($('left').hidden && $('right').hidden && !$('back').hidden && !stage.hidden, 'collapse selectors');
$('proofs').children[1].onclick();
check($('counter').textContent === 'After', 'switch proof');
$('back').onclick();
checkState();
$('proofs').children[0].onclick();
pill('right', 2);
checkState();
""")


def test_js_filename_fallback_and_shortcut_hint(world, tmp_path):
    original = sc.load_variant(world, out_dir=tmp_path)
    legacy = dict(original, views=[dict(name="01.png", src="other.png"), dict(name="02.png", src="extra.png")])
    assert " &nbsp; World</span>" not in sc.render_showcase("One", [original])
    assert "1–9 &nbsp; World" in sc.render_showcase("Many", [original] * 10)
    page = sc.render_showcase("Two", [original, legacy])
    assert "1–2 &nbsp; World" in page
    _run_stage(tmp_path, page, """
check(film.children.length === 1 && $('a').src.endsWith('/01.png') && $('b').src === 'other.png', 'filename');
check(film.firstChild.firstChild.src === $('a').src, 'filtered thumbnail');
$('grid').onclick();
check(view === 1 && $('matrix').children[1].firstChild.src === 'other.png', 'preserve camera on mode change');
film.children[0].onclick();
check($('matrix').children[1].disabled, 'missing filename');
""")
