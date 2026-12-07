"""Layer-2 detailization worth-triage planner (deterministic heuristic + OpenAI Vision VLM).

Consumes ``room_audit.json`` + ``audit_overview.png`` from ``audit-room`` and produces a
structured ``detailization_plan.json`` assigning each proposal a clean Godot node name,
worth priority, and execution tier:
  - ``cloud_img23d``: hero organic/complex furniture -> SAM2 multi-view + cloud Image-to-3D
  - ``parametric_rebake``: rigid geometric furniture -> fast local mesh + HD photo rebake
  - ``shell_polish``: background architectural surface -> planar repair / rebake
  - ``skip``: low-worth clutter or distant decor -> leave in RoomShell
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re

from scenon.frontends.candidate_providers import _json_request, _validate_http_url


VALID_TIERS = ("cloud_img23d", "parametric_rebake", "shell_polish", "skip")


def _pascal_name(raw: str, fallback: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", str(raw or ""))
    if not tokens:
        return fallback
    name = "".join(tok[:1].upper() + tok[1:] for tok in tokens)
    if name[0].isdigit():
        name = "Prop" + name
    return name[:40]


def _dedupe_names(items: list[dict]) -> list[dict]:
    used: set[str] = set()
    for item in items:
        base = _pascal_name(item.get("name", ""), f"Prop{item['proposal_id']}")
        cand = base
        k = 2
        while cand in used:
            cand = f"{base}{k}"
            k += 1
        used.add(cand)
        item["name"] = cand
    return items


def _plan_heuristic(audit: dict, *, budget_cloud_calls: int = 3) -> list[dict]:
    """Deterministic zero-cost worth-ranking and tier routing baseline."""
    proposals = list(audit.get("proposals", []))
    items: list[dict] = []
    cloud_used = 0
    for rank, prop in enumerate(proposals, start=1):
        pid = int(prop["id"])
        sx, sy, sz = prop["size_m"]
        max_horiz = max(sx, sy)
        rough = float(prop.get("roughness_score", 0.0))
        one_sided = float(prop.get("one_sided_ratio", 0.0))
        floor = bool(prop.get("floor_contact", False))
        worth = float(prop.get("heuristic_worth_score", 0.0))

        if not floor and prop.get("best_mask_px", 0) < 1200:
            tier = "skip"
            rationale = "Small non-floor clutter; not worth assetization budget."
        elif floor and cloud_used < budget_cloud_calls and 0.45 <= max_horiz <= 2.2 and (sz >= 0.75 or rough >= 0.11):
            tier = "cloud_img23d"
            cloud_used += 1
            rationale = f"Hero floor-standing complex prop ({sx:.2f}x{sy:.2f}x{sz:.2f}m, roughness={rough:.2f}); routed to cloud Image-to-3D."
        elif floor and max_horiz >= 0.45 and sz >= 0.28:
            tier = "parametric_rebake"
            rationale = f"Floor-standing rigid prop ({sx:.2f}x{sy:.2f}x{sz:.2f}m); fast parametric + HD photo rebake."
        elif worth >= 0.45 and one_sided >= 0.50:
            tier = "shell_polish"
            rationale = "Incomplete surface region; polish in shell rather than replacing with a hero prop."
        else:
            tier = "skip"
            rationale = "Low worth-to-cost ratio; leave in RoomShell."

        items.append(dict(
            proposal_id=pid,
            name=f"Prop{pid}",
            tier=tier,
            priority=rank,
            rationale=rationale,
            fit_stamp=float(prop["fit_stamp"]),
            seed_xy=[int(prop["seed_xy"][0]), int(prop["seed_xy"][1])],
            size_m=list(prop["size_m"]),
        ))
    return _dedupe_names(items)


def _plan_openai_vlm(
    audit: dict,
    overview_png: Path | None,
    *,
    budget_cloud_calls: int = 3,
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
    api_base: str | None = None,
    timeout_s: float = 90.0,
) -> list[dict]:
    """Call an OpenAI-compatible Vision endpoint to semantically name, rank, and route proposals."""
    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "plan-room --planner vlm requires OPENAI_API_KEY (set in .env or environment), "
            "or pass --planner heuristic for zero-cost deterministic triage."
        )
    base = (api_base or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    url = _validate_http_url(f"{base}/chat/completions")

    proposals = list(audit.get("proposals", []))
    by_id = {int(p["id"]): p for p in proposals}
    compact = [
        dict(
            id=int(p["id"]),
            size_m=p["size_m"],
            floor_contact=p["floor_contact"],
            roughness_score=p["roughness_score"],
            one_sided_ratio=p["one_sided_ratio"],
            best_mask_px=p["best_mask_px"],
        )
        for p in proposals
    ]
    prompt = (
        "You are a 3D game-level technical director triaging numbered furniture/object proposals (#1..#N) "
        "from a reconstructed indoor room. Inspect the attached numbered overview image and the 3D metric table.\n"
        f"Budget: at most {budget_cloud_calls} items may use tier 'cloud_img23d'.\n"
        "Assign each proposal ID:\n"
        "- name: concise unique PascalCase English name (e.g. WingbackChairRight, CoffeeTable, OttomanLeft, Credenza)\n"
        "- tier: one of 'cloud_img23d' (hero organic/sculpted/upholstered furniture worth 3D generation), "
        "'parametric_rebake' (boxy/cylindrical furniture like tables/credenzas/ottomans), "
        "'shell_polish' (wall/floor defect), or 'skip' (clutter/curtains/blinds/background).\n"
        "- priority: integer 1 (highest worth) .. N\n"
        "- rationale: 1 short sentence.\n"
        "Return strict JSON: {\"items\": [{\"proposal_id\": 1, \"name\": \"...\", \"tier\": \"...\", \"priority\": 1, \"rationale\": \"...\"}]}.\n"
        f"Proposals JSON:\n{json.dumps(compact)}"
    )

    content: list[dict] = [{"type": "text", "text": prompt}]
    if overview_png is not None and Path(overview_png).is_file():
        b64 = base64.b64encode(Path(overview_png).read_bytes()).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
        })

    payload = dict(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}],
    )
    headers = {"Authorization": f"Bearer {key}"}
    resp = _json_request(url, headers=headers, payload=payload, timeout_s=timeout_s)
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenAI VLM response missing choices: {resp}")
    raw_text = choices[0].get("message", {}).get("content", "")
    parsed = json.loads(raw_text)
    raw_items = parsed.get("items") or []

    normalized: list[dict] = []
    seen_ids: set[int] = set()
    cloud_used = 0
    for entry in sorted(raw_items, key=lambda x: int(x.get("priority", 999))):
        pid = int(entry.get("proposal_id", -1))
        if pid not in by_id or pid in seen_ids:
            continue
        seen_ids.add(pid)
        prop = by_id[pid]
        tier = str(entry.get("tier", "skip")).strip().lower()
        if tier not in VALID_TIERS:
            tier = "skip"
        if tier == "cloud_img23d":
            if cloud_used >= budget_cloud_calls:
                tier = "parametric_rebake"
            else:
                cloud_used += 1
        normalized.append(dict(
            proposal_id=pid,
            name=str(entry.get("name") or f"Prop{pid}"),
            tier=tier,
            priority=int(entry.get("priority", len(normalized) + 1)),
            rationale=str(entry.get("rationale") or ""),
            fit_stamp=float(prop["fit_stamp"]),
            seed_xy=[int(prop["seed_xy"][0]), int(prop["seed_xy"][1])],
            size_m=list(prop["size_m"]),
        ))

    # Any proposal omitted by the VLM is appended safely as 'skip'.
    for pid, prop in by_id.items():
        if pid not in seen_ids:
            normalized.append(dict(
                proposal_id=pid,
                name=f"Prop{pid}",
                tier="skip",
                priority=len(normalized) + 1,
                rationale="Omitted by VLM planner; skipped.",
                fit_stamp=float(prop["fit_stamp"]),
                seed_xy=[int(prop["seed_xy"][0]), int(prop["seed_xy"][1])],
                size_m=list(prop["size_m"]),
            ))
    normalized.sort(key=lambda x: x["priority"])
    return _dedupe_names(normalized)


def plan_room(
    audit_input: dict | str | Path,
    *,
    planner: str = "heuristic",
    budget_cloud_calls: int = 3,
    overview_png: str | Path | None = None,
    output_path: str | Path | None = None,
    api_key: str | None = None,
    vlm_model: str = "gpt-4o-mini",
    api_base: str | None = None,
) -> dict:
    """Produce a structured detailization_plan.json from a room_audit.json report."""
    if isinstance(audit_input, (str, Path)):
        audit_path = Path(audit_input)
        audit = json.loads(audit_path.read_text())
        if overview_png is None and audit.get("overview_png"):
            cand = Path(audit["overview_png"])
            overview_png = cand if cand.is_file() else (audit_path.parent / cand.name)
    else:
        audit = dict(audit_input)
        if overview_png is None and audit.get("overview_png"):
            overview_png = Path(audit["overview_png"])

    key = planner.strip().lower()
    if key == "heuristic":
        items = _plan_heuristic(audit, budget_cloud_calls=budget_cloud_calls)
        planner_name = "heuristic"
    elif key == "vlm":
        items = _plan_openai_vlm(
            audit,
            None if overview_png is None else Path(overview_png),
            budget_cloud_calls=budget_cloud_calls,
            api_key=api_key,
            model=vlm_model,
            api_base=api_base,
        )
        planner_name = f"openai_vlm:{vlm_model}"
    else:
        raise ValueError(f"Unknown planner {planner!r}; expected 'heuristic' or 'vlm'")

    plan = dict(
        schema_version=1,
        capture=audit.get("capture"),
        frozen_dir=audit.get("frozen_dir"),
        planner=planner_name,
        budget_cloud_calls=int(budget_cloud_calls),
        counts={t: sum(1 for it in items if it["tier"] == t) for t in VALID_TIERS},
        items=items,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    return plan


def discover_hero_parts_vlm(
    frozen_dir: str | Path,
    source,
    *,
    max_parts: int = 3,
    sample_views: int = 6,
    output_dir: str | Path | None = None,
    api_key: str | None = None,
    model: str = "gpt-4o",
    api_base: str | None = None,
    timeout_s: float = 90.0,
) -> dict:
    """Use OpenAI Vision directly on calibrated room views to locate standalone hero furniture.

    Ideal for watertight Poisson rooms where floor/wall-touching furniture merges into one
    connected surface: returns clean PascalCase names, best unclipped fit_stamp, and pixel
    (box_xyxy, seed_xy) prompts ready for SAM2 multi-view segmentation.
    """
    from io import BytesIO
    import numpy as np
    from PIL import Image, ImageDraw

    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("discover_hero_parts_vlm requires OPENAI_API_KEY in .env or environment")
    base = (api_base or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    url = _validate_http_url(f"{base}/chat/completions")

    frozen = Path(frozen_dir)
    with np.load(frozen / "prediction.npz") as pred_data:
        fit_stamps = np.asarray(pred_data["fit_stamps"], dtype=float)
    # Prefer wide-shot room views (larger median depth) over close-ups of floor/speakers,
    # then select up to sample_views angularly diverse frames.
    cand_idx = np.unique(np.linspace(0, len(fit_stamps) - 1, min(24, len(fit_stamps)), dtype=int))
    scored_views = []
    for ci in cand_idx:
        st = float(fit_stamps[int(ci)])
        obs = source.observation(st)
        d = obs.depth_m
        valid_d = d[d > 0.1]
        med_d = float(np.median(valid_d)) if len(valid_d) else 0.0
        rot = obs.world_to_cam[:3, :3]
        fwd = rot[2]  # camera +Z forward direction in world coords
        scored_views.append((med_d, st, obs, fwd))
    scored_views.sort(key=lambda x: x[0], reverse=True)
    # Keep top half widest views, then greedily pick angularly diverse viewpoints.
    wide_pool = scored_views[: max(int(sample_views) * 2, 10)]
    chosen_v = [wide_pool[0]]
    rest = wide_pool[1:]
    while len(chosen_v) < int(sample_views) and rest:
        best_next = min(rest, key=lambda c: max(float(c[3] @ ch[3]) for ch in chosen_v))
        chosen_v.append(best_next)
        rest.remove(best_next)
    views = [(st, obs) for _, st, obs, _ in sorted(chosen_v, key=lambda x: x[1])]

    prompt = (
        f"You are a 3D game-level technical director selecting the top {max_parts} standalone HERO furniture "
        "pieces from a calibrated indoor room capture for high-detail 3D asset replacement.\n"
        f"You are given {len(views)} numbered camera views (view_index 0..{len(views) - 1}). "
        "Each image has a thin cyan 10x10 normalized coordinate grid labeled 0.1..0.9 along X (left->right) and Y (top->bottom) "
        "so you can read EXACT box_norm and seed_norm coordinates directly from the grid!\n"
        "Selection rules:\n"
        f"- Pick up to {max_parts} DISTINCT major furniture pieces (e.g. Armchair, GrandPiano, Sofa, CoffeeTable, TvCabinet, Credenza).\n"
        "- For each piece, pick the single view_index where that piece is MOST COMPLETELY VISIBLE (least clipped by image borders, least occluded).\n"
        "- Never pick walls, floors, ceilings, curtains, rugs, doors, windows, or tiny clutter (cups, slippers, remote controls).\n"
        "- Read coordinates carefully from the cyan 0.1..0.9 gridlines printed on each image:\n"
        "  * box_norm: [x0, y0, x1, y1] tight bounding box around the entire piece in that view.\n"
        "  * seed_norm: [x, y] an unmistakable interior point on the main body of the piece (strictly inside box_norm).\n"
        "- tier: 'cloud_img23d' for complex sculpted/upholstered furniture (sofa, armchair, piano, fireplace stove, coffee table with legs) "
        "or 'parametric_rebake' for simple boxy cabinets/ottomans.\n"
        "Return strict JSON: {\"items\": [{\"name\": \"...\", \"view_index\": 0, \"tier\": \"cloud_img23d\", "
        "\"priority\": 1, \"box_norm\": [x0, y0, x1, y1], \"seed_norm\": [x, y], \"rationale\": \"...\"}]}."
    )

    content: list[dict] = [{"type": "text", "text": prompt}]
    for v_idx, (st, obs) in enumerate(views):
        w, h = obs.size
        grid_im = Image.fromarray(obs.rgb.copy())
        gdraw = ImageDraw.Draw(grid_im)
        for step in range(1, 10):
            gx = int(round(w * step / 10.0))
            gy = int(round(h * step / 10.0))
            gdraw.line([(gx, 0), (gx, h)], fill=(70, 225, 245), width=1)
            gdraw.line([(0, gy), (w, gy)], fill=(70, 225, 245), width=1)
            gdraw.rectangle([gx - 12, 2, gx + 12, 14], fill=(15, 20, 28))
            gdraw.text((gx - 10, 2), f".{step}", fill=(120, 245, 255))
            gdraw.rectangle([2, gy - 6, 22, gy + 6], fill=(15, 20, 28))
            gdraw.text((3, gy - 6), f".{step}", fill=(120, 245, 255))
        buf = BytesIO()
        grid_im.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        content.append({"type": "text", "text": f"View {v_idx} (t={st:.2f}s, {w}x{h}):"})
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
        })

    payload = dict(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": content}],
    )
    resp = _json_request(url, headers={"Authorization": f"Bearer {key}"}, payload=payload, timeout_s=timeout_s)
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenAI VLM response missing choices: {resp}")
    parsed = json.loads(choices[0].get("message", {}).get("content", ""))

    items: list[dict] = []
    for idx_e, entry in enumerate(sorted(parsed.get("items") or [], key=lambda x: int(x.get("priority", 999))), start=1):
        vi = int(entry.get("view_index", -1))
        if not (0 <= vi < len(views)):
            continue
        st, obs = views[vi]
        w, h = obs.size
        bn = entry.get("box_norm") or [0.2, 0.2, 0.8, 0.8]
        sn = entry.get("seed_norm") or [0.5 * (bn[0] + bn[2]), 0.5 * (bn[1] + bn[3])]
        x0 = int(np.clip(round(float(bn[0]) * w), 0, w - 2))
        y0 = int(np.clip(round(float(bn[1]) * h), 0, h - 2))
        x1 = int(np.clip(round(float(bn[2]) * w), x0 + 2, w - 1))
        y1 = int(np.clip(round(float(bn[3]) * h), y0 + 2, h - 1))
        sx = int(np.clip(round(float(sn[0]) * w), x0 + 1, x1 - 1))
        sy = int(np.clip(round(float(sn[1]) * h), y0 + 1, y1 - 1))
        tier = str(entry.get("tier", "cloud_img23d")).strip().lower()
        if tier not in VALID_TIERS:
            tier = "cloud_img23d"
        items.append(dict(
            proposal_id=idx_e,
            name=str(entry.get("name") or f"Hero{idx_e}"),
            tier=tier,
            priority=int(entry.get("priority", idx_e)),
            rationale=str(entry.get("rationale") or ""),
            view_index=vi,
            fit_stamp=st,
            box_xyxy=[x0, y0, x1, y1],
            seed_xy=[sx, sy],
        ))
        if len(items) >= int(max_parts):
            break

    items = _dedupe_names(items)
    overview_path = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        palette = [(255, 195, 40), (65, 225, 140), (75, 185, 255), (255, 105, 145), (195, 130, 255)]
        tiles = []
        for vi, (st, obs) in enumerate(views):
            im = Image.fromarray(obs.rgb.copy())
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, 175, 20], fill=(18, 22, 30))
            draw.text((5, 3), f"View {vi}  t={st:.2f}s", fill=(235, 240, 250))
            for it in items:
                if it["view_index"] != vi:
                    continue
                col = palette[(it["proposal_id"] - 1) % len(palette)]
                x0, y0, x1, y1 = it["box_xyxy"]
                sx, sy = it["seed_xy"]
                draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
                draw.rectangle([x0, max(0, y0 - 18), min(im.width, x0 + 150), max(18, y0)], fill=col)
                draw.text((x0 + 4, max(1, y0 - 16)), f"#{it['proposal_id']} {it['name']}", fill=(15, 18, 24))
                draw.ellipse([sx - 5, sy - 5, sx + 5, sy + 5], fill=(255, 45, 45), outline=(255, 255, 255))
            tiles.append(im)
        tw, th = tiles[0].size
        cols = 3 if len(tiles) >= 5 else 2
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (tw * cols, th * rows), (24, 28, 36))
        for i, t_im in enumerate(tiles):
            sheet.paste(t_im, ((i % cols) * tw, (i // cols) * th))
        overview_path = out_root / "vlm_discovery_overview.png"
        sheet.save(overview_path)

    plan = dict(
        schema_version=1,
        capture=getattr(source, "capture_id", None) or frozen.parent.name,
        frozen_dir=str(frozen),
        planner=f"openai_vlm_direct:{model}",
        budget_cloud_calls=int(max_parts),
        counts={t: sum(1 for it in items if it["tier"] == t) for t in VALID_TIERS},
        overview_png=str(overview_path) if overview_path else None,
        items=items,
    )
    if output_dir is not None:
        (Path(output_dir) / "vlm_hero_plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    return plan


plan_scene = plan_room
