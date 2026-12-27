"""Local comparison of two editable room files along their shared walkthrough."""
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scenon.core.json_io import read, write
from .. import engine, workspace
from ..world import STYLES


def make(root: Path, blender: Path) -> None:
    """Publish a single comparison sheet only after all native renders succeed."""
    root = root.resolve()
    route = engine._cameras(root / "effective/guide.json")["route"]
    frames = (0, 300)
    width, height, gap = 960, 600, 16
    evidence = root / "evidence.jpg"
    with TemporaryDirectory(dir=root, prefix="review-") as tmp:
        folder = Path(tmp)
        write(folder / "shots.json", dict(size=[width, height], poses=[route[i] for i in frames]))
        workspace._run(blender, "studio/views.py", folder)
        header = 80
        board = Image.new("RGB", (width*2 + 3*gap, header + 2*(height + gap)), "#132128")
        pen = ImageDraw.Draw(board)
        font = ImageFont.load_default(size=30)
        for column, style in enumerate(STYLES):
            x = gap + column*(width+gap)
            label = "Low Poly" if style == "LowPoly" else style
            pen.text((x, header//2), label, font=font, fill="#f5f6ee", anchor="lm")
            for row, frame in enumerate(frames):
                y = header + row*(height+gap)
                with Image.open(folder / f"{style}-{row}.png", formats=["PNG"]) as image:
                    if image.size != (width, height):
                        raise ValueError(f"Unexpected room preview dimensions in {style}")
                    board.paste(image, (x, y))
                pen.rectangle((x, y, x+110, y+39), fill="#132128")
                pen.text((x+12, y+17), f"00:{frame//30:02d}", font=ImageFont.load_default(size=24),
                         fill="#90e6cc", anchor="lm")
        pen.text((board.width-gap, header//2), "BLENDER   /   WORKBENCH", font=ImageFont.load_default(size=22),
                 fill="#90e6cc", anchor="rm")
        if evidence.is_file():
            # Display the actual visual input without cropping or reprojecting it.
            panel = 800
            combined = Image.new("RGB", (board.width+panel+gap, board.height), "#132128")
            combined.paste(board, (panel+gap, 0))
            pen = ImageDraw.Draw(combined)
            pen.text((gap, header//2), "Input", font=font, anchor="lm")
            with Image.open(evidence) as image:
                combined.paste(ImageOps.contain(image, (panel, height)), (gap, header))
            items = read(root / "effective/items.json")
            pen.text((gap, header+height+80), f"Movable objects   /   {len(items)}", font=font,
                     fill="#90e6cc", anchor="lm")
            small = ImageFont.load_default(size=24)
            for index, uid in enumerate(items[:8]):
                label = uid if small.getlength(uid) <= panel else uid[:30]+"..."
                pen.text((gap, header+height+150+index*52), label, font=small, anchor="lm")
            if len(items) > 8:
                pen.text((gap, header+height+566), f"+ {len(items)-8} more", font=small, anchor="lm")
            board = combined
        output = folder / "review.jpg"
        board.save(output, quality=93, subsampling=0)
        output.replace(root / output.name)
