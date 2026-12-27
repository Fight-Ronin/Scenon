# Scenon

Scenon 8.7 turns a video or a set of overlapping photos into a playable, editable Godot world. Given a written brief, [`scenon create`](scenon/README.md#scenon-create) autonomously builds indoor and outdoor scenes in six styles (`lowpoly`, `voxel`, `ink`, `toon`, `genshin`, `endfield`). Delivery requires a fresh extraction of the game to pass Godot checks for walking, editing, saving and reopening.

Use [`scenon restyle`](scenon/README.md#scenon-restyle) to replay a checkpoint deterministically. The four Creation styles (`ink`, `toon`, `genshin`, `endfield`) support `day`, `golden` and `night` lighting. The textured styles (`genshin` and `endfield`) also support calibrated source projection and require Godot 4.7+ (headless for baking and verification; Forward+ display for playback and rendered previews).

## Live Interactive Exhibition

[![Scenon Exhibition](docs/demo/assets/og-preview.jpg)](https://fight-ronin.github.io/Scenon/)

Explore four editable worlds live in WebGL2 — **Citrus Attic** (`Toon` / `Ink`), **Poolside Lounge** (`Voxel` / `Low Poly`), **Hearth Lounge** (`Genshin` / `Night` / `Endfield` / `Voxel` / `Low Poly`), and **Checkered Kitchen** (`Toon` / `Ink`). Click any editable prop to drag on the floor or rotate 45° in place, walk verified corridors, and slide the calibrated compare curtain.

- Live demo: https://fight-ronin.github.io/Scenon/ (deep links: `#poolside/voxel`, `#hearth/night`, `#hearth/compare`)
- Local preview: `python3 -m http.server 8787 --bind 127.0.0.1 --directory docs/demo`
- Asset provenance: [docs/demo/ATTRIBUTION.md](docs/demo/ATTRIBUTION.md)

## Start with a video

Install Godot 4.7+ to use all six styles and sign in to the Codex CLI. Create sends selected images and your brief to Codex. Choose a new output directory.

```sh
python -m pip install -e ".[all]"
scenon doctor
scenon create ./walk.mp4 ./studio --intent "Make a low poly studio. Keep the desk fixed and leave a path to the door."
```

Open `studio/Review.html` to inspect the checks. Unzip `studio/Game.zip` and import `Game/project.godot` in Godot to play or edit the world.

## Start with a saved design

Install the World dependencies and Godot 4. Use an existing design file and a new output directory. Saved designs run locally. Starting from a photo sends the reference image to Codex.

```sh
python -m pip install -e ".[world]"
scenon doctor
scenon world ./design.json ./room
```

Open `room/Godot/project.godot` to play the result. For Blender, see the [editing guide](scenon/README.md#blender-first-rooms) and [add-on](tools/scenon_blender/README.md).

## Workflows

| Command | When to use it |
| --- | --- |
| [`scenon create`](scenon/README.md#scenon-create) | Build and verify a world from video, overlapping photos or a calibrated capture plus intent. |
| [`scenon restyle`](scenon/README.md#scenon-restyle) | Change style or lighting from a completed Create checkpoint without calling Codex. |
| [`scenon deliver`](scenon/README.md#scenon-deliver) | Package one existing scene for standalone Godot editing and Studio review. |
| [`scenon world`](scenon/README.md#generate-a-static-world-from-one-photograph) | Generate Low Poly and Voxel worlds from a photo, panorama or saved design. Edit them in [Studio](scenon/README.md#scenon-studio). |
| [`scenon intent`](scenon/README.md#scenon-intent) | Resolve design permissions for a World design or object inventory. |
| [`scenon ingest`](scenon/README.md#phone-video-or-photo-folder-input-ingest) | Register video frames or photos once for reuse across runs. |
| [`python -m scenon.creation`](scenon/README.md#phone-video-or-photo-folder-input-ingest) | Query calibrated views, export observations or evaluate a scene against them. |
| [`scenon doctor`](scenon/README.md#installation-and-diagnostics) | Check Python dependencies, the depth model, Godot and Blender. |

Use the [shared scene interface](scenon/README.md#shared-scene-interface) in `scenon.core.scene` to read either native format and [`scenon.core.layout`](scenon/README.md#static-layout-checks-and-repair) to check placements.

## Development

From the repository root, install the optional dependencies and run the default suite. [CI](.github/workflows/ci.yml) also checks the installed wheel and runs headless integration tests with Godot 4.7.2.

```sh
python -m pip install -e ".[all,dev]"
python -B -m pytest -q
```

[Source map](scenon/README.md#source-layout) · [Test guide](scenon/tests/README.md) · [Documentation](docs/README.md) · [Local tools](tools/README.md)

Keep generated projects and local captures in `outputs/`. The default suite collects tests from `scenon/tests/` and `tools/`. Run individual research studies explicitly in fresh output directories.
