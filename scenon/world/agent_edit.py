"""Paired design alternatives from a selected furniture hierarchy."""
from pathlib import Path

from scenon.core.json_io import read, write
from . import workspace, world


def _target(req, work):
    """Produce one local, correctly oriented image with no source metadata."""
    if not req.get("target_image"):
        return None, None
    if req.get("remodel") is not True:
        raise ValueError("Choose Remodel parts for a target image")
    if not req.get("replay") and (req.get("consent") is not True or req.get("send_image") is not True):
        raise ValueError("Confirm sending this image, brief and selected parts")
    from hashlib import blake2s
    from PIL import Image, ImageOps
    path = Path(req["target_image"])
    if path.suffix.lower() not in (".jpg",".jpeg",".png",".webp") or not path.is_file():
        raise ValueError("Choose a JPEG, PNG or WebP target")
    with Image.open(path,formats=("JPEG","PNG","WEBP")) as src:
        if src.width*src.height>40_000_000 or getattr(src,"is_animated",False):
            raise ValueError("Choose one static target up to 40 megapixels")
        frame = ImageOps.exif_transpose(src).convert("RGBA")
        if not frame.getbbox():
            raise ValueError("Empty target image")
        frame.thumbnail((1440,1440),Image.Resampling.LANCZOS)
        rgb = Image.new("RGB",frame.size,"white")
        rgb.paste(frame,mask=frame.getchannel("A"))
    dest = work/"target.png"
    rgb.save(dest)
    # Bind a saved proposal to the actual visible input, even when renamed.
    return dest, dict(size=list(rgb.size),id=blake2s(rgb.tobytes(),digest_size=16).hexdigest())


def catalog(parts):
    return [dict(id=i, name=label, color=color, lo=m.bounds[0].round(5).tolist(),
                 hi=m.bounds[1].round(5).tolist()) for i,(label,m,color) in enumerate(parts)]


def _read_sources(req, work):
    inputs, parts = {}, {}
    uid = world.ident(req["uid"])
    for style in world.STYLES:
        file = Path(req["sources"][style]).resolve(strict=True)
        folder = work/style
        workspace._run(req["blender"], "read_world.py", file, folder)
        scene = read(folder/"scene.json")
        rows = [o for o in scene["objects"] if o["id"]==uid]
        if (scene["scene_id"] != req["scene_id"] or scene["style"]!=style or
                len(rows)!=1 or not rows[0]["movable"]):
            raise ValueError("Select unique matching furniture in both styles of the same revision")
        inputs[style] = str(file)
        parts[style] = workspace._parts(folder,rows[0])
    return inputs,parts


def propose(req, work):
    from . import remodel
    from .blender import edit_plan, edit_verify
    import numpy as np
    target, reference = _target(req,work)
    sources, parts = _read_sources(req,work)
    catalogs = {style:catalog(ps) for style,ps in parts.items()}
    uid,text = req["uid"], req["text"].strip()
    usage = []
    rebuild = req.get("remodel") is True
    prepared = {}

    def check(data):
        if not rebuild:
            return edit_plan.validate(data,catalogs)
        remodel.validate(data,catalogs,image=bool(target))
        for index, option in enumerate(data["candidates"]):
            for style in world.STYLES:
                try:
                    result = remodel.assemble(parts[style],option["groups"],style)
                except ValueError as exc:
                    raise ValueError(f"Candidate {index+1} / {style}: {exc}") from exc
                if index and workspace._equivalent(prepared[0,style][1],result[1]):
                    raise ValueError(f"{style}: alternatives must differ")
                prepared[index,style] = result
        return data

    if req.get("replay"):
        saved = read(Path(req["replay"]))
        if saved.get("reference")!=reference:
            raise ValueError("Select the same target image used by this plan")
        if (saved["uid"]!=uid or saved["text"]!=text or saved["catalogs"]!=catalogs
                or saved.get("remodel",False) is not rebuild):
            raise ValueError("Plan does not match the brief and current part catalogs")
        data = check(saved["plan"])
    else:
        if req.get("consent") is not True:
            raise ValueError("Confirm sending the brief and selected part catalogs to Codex")
        data = (edit_plan.request_plan(remodel.prompt(text,catalogs,image=bool(target)),check,usage,
                                       images=[target] if target else [])
                if rebuild else edit_plan.plan(text,catalogs,usage))
    dest = Path(req["output"]).resolve()
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/"plan.json",dict(uid=uid,text=text,catalogs=catalogs,plan=data,usage=usage,remodel=rebuild,
                                    reference=reference))
    candidates = []
    for index, option in enumerate(data["candidates"]):
        if rebuild:
            styles = {}
            for style in world.STYLES:
                spec, _, new = prepared[index,style]
                styles[style] = spec
                arrays = {"colors":np.array([c for _,_,c in new])}
                for k, (_,mesh,_) in enumerate(new):
                    arrays[f"v{k}"],arrays[f"f{k}"] = mesh.vertices, mesh.faces
                np.savez(dest/f"{index}-{style}.npz",**arrays)
        else:
            styles = {s:edit_verify.verify(parts[s],option["styles"][s]) for s in world.STYLES}
        candidates.append(dict(title=option["title"], reason=option["reason"], styles=styles))
    write(dest/"instructions.json",dict(uid=uid,sources=sources,catalogs=catalogs,candidates=candidates))
    workspace._run(req["blender"],"blender/edit_blend.py",dest)
    for i, candidate in enumerate(candidates):
        directory = dest/("A","B")[i]
        for j,style in enumerate(world.STYLES):
            snap = directory/(str(j)+".npz")
            actual = workspace._parts(directory,dict(file=snap.name))
            spec = candidate["styles"][style]
            expected = prepared[i,style][1] if rebuild else edit_verify.apply(parts[style],spec["ops"])
            expected = [(n,m,c.lower()) for n,m,c in expected]
            if not workspace._equivalent(expected,actual):
                raise ValueError(f"Failed Blender readback of candidate {i+1} / {style}")
            snap.unlink()
            if rebuild:
                (dest/f"{i}-{style}.npz").unlink()
    result = dict(folder=str(dest),uid=uid,preferred=data["preferred"],candidates=candidates,
                  replay=bool(req.get("replay")),usage=usage)
    write(dest/"verified.json",result)
    return result
