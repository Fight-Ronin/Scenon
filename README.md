# Scenon 9.0

Scenon turns a video or overlapping photos and a written brief into a playable, editable Godot world. Choose one of six styles (`lowpoly`, `voxel`, `ink`, `toon`, `genshin`, `endfield`), apply a Theme Pack or describe a change in plain language. Before publishing, Scenon unpacks the game and checks walking, editing, saving and reopening in Godot.

## Live Interactive Exhibition

[![Scenon 9.0 exhibition with Citrus Attic, Meadow Courtyard, Hearth Lounge and Bistro Edit](docs/demo/assets/og-preview.jpg)](https://fight-ronin.github.io/Scenon/)

[Explore six worlds in WebGL2](https://fight-ronin.github.io/Scenon/). Drag a prop, rotate it 45°, follow a walk route or choose **Compare** and slide the curtain.

| World | What to try |
| --- | --- |
| [01 · Citrus Attic](https://fight-ronin.github.io/Scenon/#citrus/toon) | Switch between Toon and Ink on the same geometry. |
| [02 · Poolside Lounge](https://fight-ronin.github.io/Scenon/#poolside/voxel) | Inspect the pool deck in Voxel and Low Poly. |
| [03 · Hearth Lounge](https://fight-ronin.github.io/Scenon/#hearth/compare) | Compare a capture with Genshin, Night or Endfield. Explore Voxel and Low Poly in Live 3D. |
| [04 · Checkered Kitchen](https://fight-ronin.github.io/Scenon/#kitchen/toon) | Switch between Toon and Ink, then compare Toon with the capture. |
| [05 · Meadow Courtyard](https://fight-ronin.github.io/Scenon/#meadow/ghibli_meadow) | Look past the hedge to the outdoor horizon in Ghibli Meadow, Golden Hour and Endfield. |
| [06 · Bistro Edit](https://fight-ronin.github.io/Scenon/#bistro/cyber_bistro) | [Compare two edits](https://fight-ronin.github.io/Scenon/#bistro/compare) from the same eight viewpoints in Cyberpunk Bistro and Ghibli Morning. |

For a local preview, run `python -B -m http.server 8787 --bind 127.0.0.1 --directory docs/demo` and open [localhost](http://127.0.0.1:8787/). See [asset attribution](docs/demo/ATTRIBUTION.md) for the 12 comparison photos.

## Start with a video

Install Python 3.11+ and Godot 4.7+, then sign in to the Codex CLI. Create sends selected images and your brief to Codex. Choose a new output directory. Rendered previews require a Forward+ display.

```sh
python -B -m pip install -e ".[all]"
scenon doctor
scenon create ./walk.mp4 ./studio --style genshin --render \
  --intent "Keep the desk fixed and leave a path to the door."
```

Open `studio/Review.html` to inspect the checks. Unzip `studio/Game.zip` and import `Game/project.godot` in Godot to play or edit. Keep the private checkpoint in `./.studio.scenon_work` for the next steps.

### Theme Packs and restyling

Use [`scenon theme`](scenon/README.md#scenon-theme) to list, inspect or create packs locally. Pass a built-in name, directory or `style.json` to `--style-spec` on `create`, `restyle` or `edit`. A declarative **StyleSpec** builds on `genshin` or `endfield`. Its `role_materials` can assign finishes by object role, such as `"desk": "oak_planks"` in a Genshin pack.

```sh
scenon theme list
scenon theme inspect ghibli_meadow
scenon theme create ./sunroom --prompt "Honey oak and sage linen in morning light" --base-style genshin --preview
scenon restyle ./.studio.scenon_work ./morning --style-spec ./sunroom --mood day --alive --render
```

Use [`scenon restyle`](scenon/README.md#scenon-restyle) to replay a checkpoint locally. Creation styles support `--mood day|golden|night`. Native World checkpoints switch between Low Poly and Voxel.

### Natural-language edits and offline comparisons

[`scenon edit`](scenon/README.md#scenon-edit) uses Codex to plan changes to a Creation checkpoint. Use `--work-dir` to save a new checkpoint for another turn. [`scenon showcase`](scenon/README.md#scenon-showcase) combines rendered deliveries into an offline HTML review.

```sh
scenon edit ./.studio.scenon_work ./night --prompt "Add a neon sign above the desk. Keep the aisle clear." \
  --style-spec cyberpunk --mood night --work-dir ./night_work --render
scenon showcase ./studio.html ./studio ./morning ./night --embed
```

### Outdoor worlds and 2.5D terrain

Open-air Creation scenes can extend the ground and sky to a distant horizon. Enable **Alive Worlds** with `--alive` on `create` or `restyle` for atmospheric effects and interactive props. The route planner checks local support and clearance across multi-elevation walk surfaces such as ramps, steps and terraces. Godot verifies each segment against its target elevation. See the [delivery guide](docs/scene_understanding/creation80/DELIVERY.md) for settings and checks with Godot 4.7.2.

## Start with a saved design

Install the World dependencies and Godot 4. Use an existing design file and a new output directory. Saved designs run locally. Starting from a photo sends the reference image to Codex.

```sh
python -B -m pip install -e ".[world]"
scenon doctor
scenon world ./design.json ./room
```

Open `room/Godot/project.godot` to play the result. For Blender, see the [editing guide](scenon/README.md#blender-first-rooms) and [add-on](tools/scenon_blender/README.md).

## Workflow reference

- [`scenon ingest`](scenon/README.md#phone-video-or-photo-folder-input-ingest) prepares a reusable capture for [`scenon create`](scenon/README.md#scenon-create) or `python -B -m scenon.creation`.
- [`scenon intent`](scenon/README.md#scenon-intent) resolves design permissions. [`scenon deliver`](scenon/README.md#scenon-deliver) packages a finished scene for Godot.
- [`scenon doctor`](scenon/README.md#installation-and-diagnostics) checks Python dependencies, the depth model, Godot and Blender.
- Use the [shared scene interface](scenon/README.md#shared-scene-interface) and [layout checks](scenon/README.md#static-layout-checks-and-repair) from Python.

## Development

From the repository root, install the optional dependencies and run the default suite. [CI](.github/workflows/ci.yml) also checks the installed wheel and runs headless integration tests with Godot 4.7.2.

```sh
python -B -m pip install -e ".[all,dev]"
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q
```

[Source map](scenon/README.md#source-layout) · [Test guide](scenon/tests/README.md) · [Documentation](docs/README.md) · [Local tools](tools/README.md)

Keep generated projects and local captures in `outputs/`. The default suite collects tests from `scenon/tests/` and `tools/`. Run individual research studies explicitly in fresh output directories.
