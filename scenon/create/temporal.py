"""Measure moving-camera stability in a temporary copy of a delivered game."""
import argparse
from fractions import Fraction
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..core.executables import godot_executable
from ..core.json_io import read, write
from ..delivery import build

MICRO_PAN_THRESHOLDS = dict(mean_luma_jump=2.5, max_luma_jump=6.0, second_order_mean=3.0,
                            second_order_p99=25.0, dark_edge_churn_p95=0.05, highlight_sparkle_ratio=0.005)
WALK_GLIDE_THRESHOLDS = dict(second_order_luma_jump=2.5, lowfreq_second_order_mean=4.0)

WARMUP_FRAMES = 14
_DRIVER = f"""extends SceneTree

func _initialize():
    capture.call_deferred()

func capture():
    var folder = OS.get_cmdline_user_args()[0]
    var player = load(ProjectSettings.get_setting("application/run/main_scene")).instantiate()
    root.add_child(player)
    if "film" in player: player.film = true
    if "overlay" in player: player.overlay.visible = false
    await process_frame
    var config = player.config
    # Older archives predate style profiles.
    var needs_forward = config.style in ["genshin", "endfield"]
    if "profile" in player: needs_forward = player.profile.requires_forward_plus
    if needs_forward and (RenderingServer.get_current_rendering_method() != "forward_plus"
            or RenderingServer.get_rendering_device() == null):
        push_error("Temporal capture requires Forward+")
        quit(1)
        return
    player.show_view(0)
    for _i in range({WARMUP_FRAMES}):
        RenderingServer.force_draw(false, 1./60.)
        await process_frame
    for i in range(config.views.size()):
        player.show_view(i)
        # Flush camera transform notifications with automatic rendering disabled.
        await process_frame
        RenderingServer.force_draw(false, 1./60.)
        # The post-draw signal can fire inside force_draw. Synchronize before readback.
        RenderingServer.force_sync()
        var image = player.get_viewport().get_texture().get_image()
        if image == null or image.save_png(folder + "/%02d.png" % i) != OK:
            push_error("Temporal frame save failed")
            quit(1)
            return
    print("CAPTURE PASS temporal " + str(config.views.size()))
    quit()
"""


def _camera(eye, direction, yaw, fov, up=(0, 1, 0)):
    angle = np.deg2rad(yaw)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = direction
    at = eye + [c*x + s*z, y, c*z - s*x]
    return dict(eye=eye.tolist(), at=at.tolist(), up=list(up), fov=float(fov))


def build_motion_tracks(config: dict) -> dict[str, list[dict]]:
    """Sweep about world Y while translating along the unswept spawn heading."""
    player = config.get("player")
    if not isinstance(player, dict) or not {"feet", "at", "height"} <= player.keys():
        raise ValueError("Motion tracks require a player with feet, at and height")
    try:
        feet, target = (np.asarray(player[k], dtype=float) for k in ("feet", "at"))
        height = float(player["height"])
        distance = float(player.get("walk_m", 1.8))
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected numeric player coordinates, height and walk distance") from exc
    if (feet.shape != (3,) or target.shape != (3,) or not np.isfinite([feet, target]).all()
            or not np.isfinite([height, distance]).all() or min(height, distance) <= 0):
        raise ValueError("Invalid player position, height or walk distance")
    heading = target - feet
    heading[1] = 0.
    length = np.linalg.norm(heading)
    if length < 1e-10:
        raise ValueError("Player needs a nonzero horizontal heading")
    heading /= length
    spawn = feet + [0., height - .11, 0.]
    glide = [_camera(spawn + d*heading, 2.5*heading, (i-5.5)*.5, 65.)
             for i, d in enumerate(np.linspace(0., min(distance, .72), 12))]
    views = config.get("views") or [dict(eye=spawn, at=target, fov=65.)]
    for view in views:
        eye = np.asarray(view["eye"], dtype=float)
        direction = np.asarray(view["at"], dtype=float) - eye
        length = np.linalg.norm(direction)
        # World-Y yaw cannot move a vertical sightline, even with a horizontal up vector.
        if not np.isfinite(length) or length == 0 or abs(direction[1]) > .98 * length:
            continue
        up, fov = view.get("up", [0, 1, 0]), view.get("fov", 55.)
        pan = [_camera(eye, direction, (i-3.5)*.6, fov, up) for i in range(8)]
        return dict(walk_glide=glide, micro_pan=pan)
    raise ValueError("micro_pan requires a nonvertical camera direction")


def _luma(frames):
    if len(frames) < 3:
        raise ValueError("Temporal metrics require at least three frames")
    if any(not isinstance(f, np.ndarray) or f.dtype != np.uint8 or f.ndim != 3 or f.shape[2] != 3
           or not f.size or f.shape != frames[0].shape for f in frames):
        raise ValueError("Expected equally sized, nonempty RGB uint8 frames")
    # Keep global BT.601 differences exact through the threshold comparisons.
    weights = np.array([299, 587, 114], dtype=np.int64)
    y = np.stack([f @ weights for f in frames])
    sums = y.sum(axis=(1, 2)).tolist()
    denom = 1000 * y[0].size
    jumps = [abs(b-a) for a, b in zip(sums, sums[1:])]
    metrics = dict(frame_count=len(frames), mean_luma_jump=Fraction(sum(jumps), denom * len(jumps)),
                   max_luma_jump=Fraction(max(jumps), denom))
    return y / 1000., sums, metrics


def _gate(metrics, limits):
    failures = [f"{key} measured {float(metrics[key]):.6g}, above limit {limit:g}"
                for key, limit in limits.items() if metrics[key] > limit]
    report = {k: float(v) if isinstance(v, Fraction) else v for k, v in metrics.items()}
    return dict(report, passed=not failures, failures=failures)


def _walk_glide(frames):
    y, sums, metrics = _luma(frames)
    _, h, w = y.shape
    size = min(w, 16), min(h, 9)
    # Average whole pixels in each box in float64. PIL's F mode rounds to float32.
    coarse = y
    for axis, cells in zip((2, 1), size):
        edges = (np.linspace(0, coarse.shape[axis], cells + 1) + .5).astype(int)
        sums_by_cell = np.add.reduceat(coarse, edges[:-1], axis=axis)
        coarse = sums_by_cell / np.diff(edges).reshape((-1, 1) if axis == 1 else (-1,))
    residual = np.abs(coarse[1:-1] - .5*(coarse[:-2] + coarse[2:]))
    worst = int(residual.mean(axis=(1, 2)).argmax())
    jump = max(abs(2*b - a - c) for a, b, c in zip(sums, sums[1:], sums[2:]))
    metrics.update(worst_frame=worst + 2, second_order_luma_jump=Fraction(jump, 2000 * h * w),
                   lowfreq_second_order_mean=round(float(residual.mean()), 10))
    heat = Image.fromarray(residual[worst].astype("f")).resize((w, h), Image.Resampling.NEAREST)
    return _gate(metrics, WALK_GLIDE_THRESHOLDS), np.asarray(heat)


def compute_walk_glide_metrics(frames: list[np.ndarray]) -> dict:
    """Gate global and regional lighting curvature. First differences are diagnostic."""
    return _walk_glide(frames)[0]


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Invalid camera direction or up vector")
    return vector / length


def _rotation(camera):
    """World to camera, with image rows increasing downward."""
    forward = _unit(np.subtract(camera["at"], camera["eye"], dtype=float))
    right = _unit(np.cross(forward, camera["up"]))
    return np.stack([right, -np.cross(right, forward), forward])


def _warp(y, rotation, rays, focal):
    """Project destination rays into a neighbor and bilinearly sample its luma."""
    h, w = y.shape
    x, y_cam, z = rotation @ rays
    front = z > 0
    scale = np.divide(focal, z, out=np.zeros_like(z), where=front)
    u = (x*scale + (w-1)/2).reshape(h, w)
    v = (y_cam*scale + (h-1)/2).reshape(h, w)
    valid = front.reshape(h, w) & (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
    np.clip(u, 0, w-1, out=u)
    np.clip(v, 0, h-1, out=v)
    i, j = np.minimum(u.astype(int), w-2), np.minimum(v.astype(int), h-2)
    du, dv = u-i, v-j
    top, bottom = y[j, i], y[j+1, i]
    top += du*(y[j, i+1] - top)
    bottom += du*(y[j+1, i+1] - bottom)
    return top + dv*(bottom-top), valid


def _contour_masks(y):
    """Only strict contours count. The wider mask confirms edges softened by reprojection."""
    dx, dy = y[:, 2:] - y[:, :-2], y[2:] - y[:-2]
    gx = dx[:-2] + 2*dx[1:-1] + dx[2:]
    gy = dy[:, :-2] + 2*dy[:, 1:-1] + dy[:, 2:]
    sobel = np.pad(np.hypot(gx, gy), 1)
    strict = (y < 50.) & (sobel > 25.)
    confirm = (y < 51.) & (sobel > 20.)
    return strict, confirm


def _max3(y):
    padded = np.pad(y, 1)
    rows = np.maximum(np.maximum(padded[:-2], padded[1:-1]), padded[2:])
    return np.maximum(np.maximum(rows[:, :-2], rows[:, 1:-1]), rows[:, 2:])


def _dilate3(mask):
    return _max3(mask)


def _erode3(mask):
    padded = np.pad(mask, 1, constant_values=False)
    rows = padded[:-2] & padded[1:-1] & padded[2:]
    return rows[:, :-2] & rows[:, 1:-1] & rows[:, 2:]


def _micro_pan(frames, cameras):
    y, _, metrics = _luma(frames)
    n, h, w = y.shape
    if len(cameras) != n:
        raise ValueError("Expected one camera per frame")
    eyes = np.array([c["eye"] for c in cameras], dtype=float)
    if not np.all(np.linalg.norm(eyes[:, None] - eyes, axis=-1) <= 1e-6):
        raise ValueError("micro_pan requires a fixed eye")
    fov = np.array([c["fov"] for c in cameras], dtype=float)
    if not np.all((fov > 0) & (fov < 180)):
        raise ValueError("Expected camera FOV between 0 and 180 degrees")
    rotations = [_rotation(c) for c in cameras]
    focal = h / (2*np.tan(np.deg2rad(fov)/2))
    row, col = np.indices((h, w))
    pixels = np.stack([col - (w-1)/2, row - (h-1)/2]).reshape(2, -1)
    residuals, churn, raw_churn, sparkle = [], [], [], []
    union_min, on_max, off_max = h*w, 0, 0
    peak = -1.
    for t in range(1, n-1):
        rays = np.vstack([pixels / focal[t], np.ones(h*w)])
        raw_valid, neighbors = np.ones((h, w), dtype=bool), []
        for s in (t-1, t+1):
            # Preserve exact pixels and inclusive mask boundaries for identical views.
            same_view = focal[s] == focal[t] and np.array_equal(rotations[s], rotations[t])
            neighbor = y[s]
            if not same_view:
                neighbor, overlap = _warp(y[s], rotations[s] @ rotations[t].T, rays, focal[s])
                raw_valid &= overlap
            neighbors.append(neighbor)
        prev, nxt = neighbors
        # Sobel followed by dilation reads a 5x5 neighborhood in destination space.
        valid = _erode3(_erode3(raw_valid))
        if not valid.any():
            raise ValueError("micro_pan has no valid interior overlap")
        residual = np.abs(y[t] - .5*(prev + nxt))
        residuals.append(residual[valid])
        mean = residuals[-1].mean()
        if mean > peak:
            peak, heat = mean, np.where(valid, residual, 0.)
            metrics["worst_frame"] = t + 1
        cp, cp_confirm = _contour_masks(prev)
        ct, ct_confirm = _contour_masks(y[t])
        cn, cn_confirm = _contour_masks(nxt)
        raw_on = np.count_nonzero(valid & ct & ~_dilate3(cp) & ~_dilate3(cn))
        raw_off = np.count_nonzero(valid & ~_dilate3(ct) & cp & cn)
        pop_on = np.count_nonzero(valid & ct & ~_dilate3(cp_confirm) & ~_dilate3(cn_confirm))
        pop_off = np.count_nonzero(valid & ~_dilate3(ct_confirm) & cp & cn)
        union = np.count_nonzero(valid & (cp | ct | cn))
        union_min = min(union_min, union)
        on_max, off_max = max(on_max, pop_on), max(off_max, pop_off)
        raw_churn.append((raw_on + raw_off) / max(1, union))
        churn.append((pop_on + pop_off) / max(1, union))
        # Suppress only roundoff at the strict 35-level cutoff.
        excess = y[t] - _max3(np.maximum(prev, nxt))
        sparkle.append(np.mean(np.round(excess[valid], 10) > 35.))
    values = np.concatenate(residuals)
    metrics.update(second_order_mean=float(values.mean()), second_order_p99=float(np.percentile(values, 99)),
                   dark_edge_churn_p95=float(np.percentile(churn, 95)),
                   dark_edge_churn_raw_p95=float(np.percentile(raw_churn, 95)),
                   dark_edge_union_min=int(union_min), dark_edge_on_max=int(on_max), dark_edge_off_max=int(off_max),
                   highlight_sparkle_ratio=float(max(sparkle)))
    return _gate(metrics, MICRO_PAN_THRESHOLDS), heat


def compute_micro_pan_metrics(frames: list[np.ndarray], cameras: list[dict]) -> dict:
    """Measure temporal artifacts after reprojecting both neighbors to the center view."""
    return _micro_pan(frames, cameras)[0]


def _heatmap(residual):
    value = np.clip(4*residual, 0, 255)
    colors = [(8, 7, 22), (108, 21, 66), (222, 53, 32), (255, 149, 43), (255, 247, 176)]
    rgb = [np.interp(value, np.linspace(0, 255, len(colors)), channel) for channel in zip(*colors)]
    return Image.fromarray(np.stack(rgb, axis=-1).astype(np.uint8))


def _strip(report, samples):
    """Four samples per track, then the two peak residuals and a verdict."""
    w, h, pad, label = 352, 198, 12, 32
    step, row = w + pad, h + pad + label
    sheet = Image.new("RGB", (4*step + pad, 3*row + pad), "#111722")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    muted, white = "#adc1d8", "#f2f7ff"

    def tile(col, line, image, caption):
        x, y = pad + col*step, pad + line*row
        draw.text((x, y+5), caption, fill=white, font=font)
        thumb = ImageOps.contain(image, (w, h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x + (w-thumb.width)//2, y + label + (h-thumb.height)//2))

    summary = {}
    for line, name in enumerate(("walk_glide", "micro_pan")):
        frames, heat = samples[name]
        m = report["tracks"][name]
        jumps = [f"Mean jump  {m['mean_luma_jump']:.2f}", f"Max jump  {m['max_luma_jump']:.2f}"]
        if name == "walk_glide":
            gates = [f"2nd luma  {m['second_order_luma_jump']:.2f}",
                     f"LowFreq 2nd  {m['lowfreq_second_order_mean']:.2f}"]
            scores = gates + jumps
            kind = "Coarse"
        else:
            scores = jumps + [f"Aligned 2nd  {m['second_order_mean']:.2f}", f"P99  {m['second_order_p99']:.2f}"]
            gates = [f"Dark edge P95  {m['dark_edge_churn_p95']:.2%}",
                     f"Sparkle  {m['highlight_sparkle_ratio']:.2%}"]
            kind = "Aligned"
        summary[name] = "       ".join(gates)
        for col, (index, frame) in enumerate(frames.items()):
            tile(col, line, frame, f"{name}   /   {index:02d}      {scores[col]}")
        tile(line, 2, heat, f"{name}   /   {m['worst_frame']:02d}      {kind} Residual x4")

    x, y = pad + 2*step, pad + 2*row + label
    color = "#62dcac" if report["passed"] else "#ff7979"
    draw.text((x, y), "PASS" if report["passed"] else "FAIL", font=ImageFont.load_default(size=32), fill=color)
    subtitle = f"{report['style']}    /    Moving-camera stability, consecutive frames"
    draw.text((x+110, y+10), subtitle, font=font, fill=white)
    for i, (name, m) in enumerate(report["tracks"].items()):
        status = "PASS" if m["passed"] else "FAIL"
        draw.text((x, y+58+32*i), f"{name}    {status}       {summary[name]}", font=font, fill=white)
    draw.text((x, y+142), "Residuals show the triplet with the largest mean error on each track.",
              font=font, fill=muted)
    draw.text((x, y+168), "Luma range 0-255    /    Walk mean and max jumps are diagnostic only.", font=font, fill=muted)
    return sheet


def _capture(godot, game, config, folder, metadata):
    folder.mkdir()
    count = int(build.launch(godot, game, "_temporal_capture", [folder], "CAPTURE PASS temporal ",
                             render=True, metadata=metadata))
    if count != len(config["views"]) or len(list(folder.glob("*.png"))) != count:
        raise ValueError("Missing review cameras")
    frames = []
    for i in range(count):
        with Image.open(folder / f"{i:02d}.png") as image:
            dark, bright = image.convert("L").getextrema()
            if list(image.size) != config["size"] or dark == bright:
                raise ValueError(f"Blank or wrong-sized frame {i}")
            frames.append(np.asarray(image.convert("RGB")))
    return frames


def evaluate_temporal(delivered_dir: Path, out_dir: Path, godot: Path | str, *,
                      size: tuple[int, int] = (640, 360)) -> dict:
    """Run both tracks with a temporary driver and the archive's camera setter."""
    delivered_dir, out_dir = Path(delivered_dir).resolve(), Path(out_dir).resolve()
    if out_dir.is_relative_to(delivered_dir):
        raise ValueError("Temporal output must be outside the delivered directory")
    if len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("Expected a positive viewport width and height")
    samples, tracks, failures, metadata = {}, {}, [], {}
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp).resolve()
        with ZipFile(delivered_dir / "Game.zip") as archive:
            archive.extractall(scratch)
        game = scratch / "Game"
        world = game / "world.json"
        if not world.is_file():
            raise ValueError("Missing Game/world.json in Game.zip")
        config = read(world)
        cameras = build_motion_tracks(config)
        project = game / "project.godot"
        text = project.read_text(encoding="utf-8")
        for axis, value in zip(("width", "height"), size):
            text, count = re.subn(rf"(?m)^(window/size/viewport_{axis}=)\d+$", rf"\g<1>{value}", text)
            if count != 1:
                raise ValueError(f"Expected one viewport {axis} in Game/project.godot")
        project.write_text(text, encoding="utf-8")
        (game / "_temporal_capture.gd").write_text(_DRIVER, encoding="utf-8")
        for name, views in cameras.items():
            current = dict(config, views=views, size=list(size))
            write(world, current)
            frames = _capture(godot, game, current, scratch / name, metadata)
            metrics, residual = _micro_pan(frames, views) if name == "micro_pan" else _walk_glide(frames)
            tracks[name] = metrics
            failures.extend(f"{name} {reason}" for reason in metrics["failures"])
            indices = np.linspace(0, len(frames)-1, 4).round().astype(int)
            samples[name] = ({i+1: Image.fromarray(frames[i]) for i in indices}, _heatmap(residual))

    report = dict(delivered_dir=str(delivered_dir), style=config["style"], size=list(size),
                  capture_cadence="consecutive_frames", warmup_frames=WARMUP_FRAMES, settle_frames_per_pose=0,
                  thresholds=dict(walk_glide=WALK_GLIDE_THRESHOLDS.copy(), micro_pan=MICRO_PAN_THRESHOLDS.copy()),
                  tracks=tracks, passed=not failures, failures=failures,
                  godot_version=metadata.get("godot_version"), rendering_device=metadata.get("rendering_device"))
    out_dir.mkdir(parents=True, exist_ok=True)
    # Replace output entries instead of following links to an existing delivery.
    with TemporaryDirectory(dir=out_dir) as tmp:
        strip, scores = Path(tmp) / "temporal_strip.png", Path(tmp) / "temporal_report.json"
        _strip(report, samples).save(strip)
        write(scores, report)
        for path in (strip, scores):
            path.replace(out_dir / path.name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivered_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--godot", type=Path)
    parser.add_argument("--size", type=int, nargs=2, default=(640, 360), metavar=("W", "H"))
    args = parser.parse_args()
    report = evaluate_temporal(args.delivered_dir, args.out, godot_executable(args.godot), size=tuple(args.size))
    print("PASS" if report["passed"] else "FAIL", args.out / "temporal_report.json")
    for reason in report["failures"]:
        print(reason)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
