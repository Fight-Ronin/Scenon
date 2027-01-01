# Scenon scene pipeline

Scenon 9.0 builds playable, editable Godot worlds from indoor and outdoor captures. [Create](#scenon-create) from video or photos, [edit](#scenon-edit) or [restyle](#scenon-restyle) a checkpoint, then [compare deliveries](#scenon-showcase). Use [`scenon world`](#generate-a-static-world-from-one-photograph) for a single photo, panorama or saved design.

## Installation and diagnostics

Use Python 3.11 or newer. Install both authoring and video dependencies from the repository root.

```sh
python -m pip install -e ".[all]"
scenon doctor
```

Use `scenon doctor --json` for machine-readable paths, versions and status. By default the exit code reflects the five core Python dependencies. Add `--strict` to require the World and video dependencies, cached depth model, Godot and Blender. For a custom model, set `SCENON_MONO_MODEL` for diagnostics and pass its path to `ingest --mono-model`.

## scenon create

Give Create a video, a folder of overlapping photos or a [calibrated capture](#phone-video-or-photo-folder-input-ingest). Describe what should stay fixed and where the player should walk. Sign in to the Codex CLI first. Visual authoring sends selected images and your brief to Codex. Provide Godot on `PATH`, in `GODOT` or via `--godot PATH`. Use Godot 4.7+ for all six styles.

```sh
scenon create ./walk.mp4 ./studio --intent "Keep the desk fixed and leave a path to the door." --style toon
```

Set `--style` to `lowpoly`, `voxel`, `ink`, `toon`, `genshin` or `endfield`. Omit it to infer a style from the brief. For textured output, specify `--style genshin`, `--style endfield` or a [Theme Pack](#scenon-theme). Create registers the capture, matches the brief to observed objects and uses ceiling detection to distinguish interiors from open-air scenes. For grouped Creation scenes, it can author objects in parallel batches and uses deterministic floor seating to move connected parts together.

Create fits matching assets from each style’s native library. `genshin` harmonizes the colors of its [12 hand-painted GLBs](creation/hero_library/) in OKLab. Legacy `industrial_override` replays also use OKLab harmonization. Native `endfield` uses its [12 industrial PBR GLBs](creation/endfield_hero_library/) directly. Supply a local directory or index with `--hero-library`.

Hero generation is off by default (`--hero-provider none`). To opt in, choose a provider and authorize crops with `--cloud-uids DiningChair FloorLamp` (alias `--hero-cloud-uids`), `--cloud-focal N`, or both. Focal selection picks up to N of the largest visible props with a usable crop and no local fit. Remote providers receive images cropped from your capture, which may include nearby people or objects. Only authorize images you are comfortable sharing.

| Provider | Configuration |
|---|---|
| `tripo` | Set `TRIPO_API_KEY` for the Tripo v3 API. The default model is `v3.5-20261108`. |
| `meshy` | Set `MESHY_API_KEY` for Meshy image-to-3D. The default model is `meshy-7.5`. |
| `http` | Set `--hero-provider-url URL` or `SCENON_HERO_HTTP_URL` |
| `command` | Set `--hero-provider-cmd CMD` or `SCENON_HERO_COMMAND`. The command runs locally without a shell and can use `{input_png}`, `{output_glb}`, `{brief}` and `{seed}`. |

Use `scenon create --hero-model-version VERSION` to override the cloud model or label a local generator version. New requests distinguish provider configuration, model version and sanitizer version. The separate `--model` option controls Codex visual authoring.

[`hero_sanitize.py`](creation/hero_sanitize.py) rebuilds generated meshes with embedded textures and validates the result with the hero decoder. After fit and scene checks pass, Create caches crops, concept sheets, sanitized GLBs and request records under `WORK_DIR/hero_cache`. Use `--hero-cache DIR` to choose a different private directory. Keep it outside the published destination and retain it for offline replay.

Both textured styles require strict engineering acceptance before [delivery](#scenon-deliver), including zero hard failures, a reachable route and a valid edit probe. If acceptance fails, `--allow-failed-preview` can keep a diagnostic draft in the work directory without publishing to the requested destination.

Use a new destination. By default, Create runs up to two refinement rounds. The example keeps checkpoints and `create_report.json` in `./.studio.scenon_work/`. Add `--resume` to retry the same input and brief after an interruption or `--skip-deliver` to stop before Godot verification.

Open-air Creation scenes can include a ground extension and distant horizon. For **Alive Worlds**, add `--alive` to Create or Restyle. In Godot, **V** toggles atmosphere and **E** triggers a nearby interaction when available.

## scenon theme

Compile a Theme Pack locally from a prompt, one to four reference images (`--ref`) or both. The built-ins are [`ghibli_meadow`, `cyberpunk` and `medieval_tavern`](style/themes/).

```sh
scenon theme list
scenon theme inspect ghibli_meadow
scenon theme create ./cafe --prompt "Cream plaster, oak and sage" --base-style genshin --preview
scenon theme inspect ./cafe
```

Pass the name, pack directory or `style.json` to `--style-spec` on Create, Restyle or Edit. The pack selects its base style. An explicit `--style` must agree. In a Genshin StyleSpec, `"role_materials": {"dining_table": "oak_planks"}` routes eligible procedural parts of `DiningTable` to oak. Valid explicit material IDs take priority. See [StyleSpec](core/style_spec.py) for each base style’s material IDs.

## scenon edit

Give Codex a Creation checkpoint, a new destination and a prompt. The planner receives selected views and scene context. Keep the input checkpoint and save a separate one with `--work-dir` for a follow-up edit.

```sh
scenon edit ./.studio.scenon_work ./evening_edit --prompt "Add a neon sign above the desk." --style-spec cyberpunk --mood night --work-dir ./evening_work
scenon edit ./evening_work ./morning_edit --prompt "Remove the sign and add a potted olive." --style-spec ghibli_meadow --mood day
```

Use `--render` for review frames. With `--skip-deliver`, Edit skips Godot and defaults the new checkpoint to `DEST_work`.

## scenon restyle

Replay a completed Create work directory deterministically into a new destination outside it. By default, Restyle runs locally without calling Codex and repeats Godot verification. Choose `--style` or `--style-spec`.

```sh
scenon restyle ./.studio.scenon_work ./evening --style endfield --mood golden --project-artwork
```

- **Creation** · Switch among `ink`, `toon`, `genshin` and `endfield` while preserving accepted geometry, locks and routes. Set the initial lighting with `--mood day|golden|night` and press **M** in play to cycle moods.
- **Hero replay** · Local assets must match bundled IDs and SHA-256 digests. Custom library entries cannot be replayed directly. Restyle checks the pinned SHA-256 digests of each generated asset's request, crop, concept sheet and GLB in `WORK_DIR/hero_cache`. Missing or changed bytes stop replay without contacting a provider. If Create used an external cache, pass the same directory with `scenon restyle WORK_DIR DEST --style endfield --hero-cache DIR`.
- **Textured Creation** · With a mood selected, `genshin` and `endfield` use a reflection probe during Forward+ playback in rooms with valid interior bounds. Open-air scenes omit it. Use `--project-artwork` to project calibrated source imagery onto eligible artwork and rugs. Keep the original capture available.
- **World** · Native World checkpoints can switch between `lowpoly` and `voxel`. These rebuild the meshes and do not support moods or projection.

## scenon deliver

Package one native scene in a new directory. Choose `lowpoly` or `voxel` for a World build or matching style directory. For a grouped Creation export, match its authored style (`ink`, `toon`, `genshin` or `endfield`). Textured `genshin` and `endfield` projects require Godot 4.7+ (headless for baking and verification; Forward+ display for playback and `--render` previews). Rebuild a previous delivery from its `Source/` directory with the same style.

```sh
scenon deliver ./room ./playable --style lowpoly
scenon deliver ./playable/Source ./rebuilt --style lowpoly --render
```

Delivery publishes only after Godot verifies the configured routes, a trial edit, undo, redo and save/reopen on a fresh extraction of `Game.zip`. These checks run headlessly. Add `--render` for camera previews on a Forward+ display. Open `Review.html` for offline Studio review or `verified.json` for the results. To play or edit, unzip the archive and import `Game/project.godot`. See [delivery settings](../docs/scene_understanding/creation80/DELIVERY.md) to override routes, locks or the trial edit with `--settings`.

For 2.5D terrain, the planner checks slopes, step heights, tread depth and clearance across walk surfaces. Godot checks the final elevation of each segment. See [multi-elevation tests](tests/test_terrain_elevation.py) for ramps, terraces and blocked routes.

## scenon showcase

Combine verified deliveries with rendered `Views/*.png` frames into an offline HTML comparison. Keep the delivery folders alongside the HTML or use `--embed` to inline the PNGs and omit delivery links.

```sh
scenon showcase ./review.html ./morning ./night --labels Morning Night --embed
```

## scenon intent

Resolve a brief against a World design or a JSON inventory of labeled objects. Review the resulting permissions and any clarification questions before editing. Use `--rules` in place of `--text` for a structured proposal.

```sh
scenon intent ./design.json --text "Keep the layout fixed" --output ./brief.json
```

## Generate a static world from one photograph

Install `pip install -e ".[world]"` and Blender for authoring or Godot 4 for playable projects (tested with Blender 5.3 and Godot 4.7.2). For new images, sign in to the Codex CLI and use a vision-capable model. A fresh visual task sends a resized scene image and any enabled reference image to Codex. The CLI uses a temporary working directory and the read-only sandbox. No external model is called when the input is a saved design, unless `--art-direction` is given an image.

```sh
scenon world room.jpg ./first --render
scenon world panorama.jpg ./directed --panorama --reference mood.png --render
scenon world ./first/design.json ./repaint --reference mood.png --strength 0.8
scenon world ./repaint/effective ./rebuilt
```

Each destination must be new. Use `--panorama` only for an equirectangular 2:1 image. The compiler projects six overlapping directions. Other photos use a single view. Dimensions and hidden surfaces are estimates. On a fresh image, the second image guides broad silhouettes, detail density and mood, followed by deterministic palette and light transfer. On saved designs it affects only color and lighting. Strength controls the local transfer. Zero disables reference guidance. It does not reproduce arbitrary brushwork, shaders, textures or individual objects from the art example.

Open `Godot/project.godot` and press F5. Use Tab to switch, Space to pause, F to explore, WASD and mouse to navigate, Esc to release the cursor. Edit named mesh instances in `LowPoly.scn` or `Voxel.scn`. To regenerate both styles, change the JSON source. Changes made directly to a single native Godot scene are separate and never imported into a new task.

### Blender-first rooms

Use a new destination for each revision. A saved design runs offline. `--blender-first` also accepts a photo or panorama through the visual authoring path above. World, Studio and `doctor` look for Blender in `BLENDER`, then on `PATH`, then in the standard macOS app location. Use `--blender PATH` to override this for one World build. Godot is optional in this mode.

```sh
scenon world design.json base --blender-first
scenon world base next --edit LowPoly-edit.blend --edit Voxel-edit.blend --fbx
scenon world next playable --edit next/LowPoly/Room.blend --godot /path/to/godot
```

- Open LowPoly/Room.blend or Voxel/Room.blend. Save a separate copy. Keep the project's effective/ and each baseline/ directory together. Retain your artist files for native modifiers and other Blender data. The compiler reads evaluated meshes. Only open trusted files.
- Move or yaw a furniture Empty. Change part geometry, add child meshes, edit opaque Principled BSDF Base Color, or edit a fixed mesh in Edit Mode. Use a complete hierarchy to duplicate furniture. Keep the original root name and custom properties. Delete the entire hierarchy to remove an item. Root scale, tilt, unparented new furniture and deleting architecture are unsupported. Preserve at least one movable object. For fitted replacements the original envelope and collision remain authoritative.
- Layout changes are shared between styles. One file suffices. Mesh and base paint changes affect only the submitted style. For dual edits use the same name for corresponding duplicates. Conflicting placements and stale project IDs fail before publishing. A new ID is assigned to each copy during compilation. Use the new project's Room.blend for the next round. changes.json lists affected IDs.
- Unchanged objects reuse their procedural or original mesh sources. The compact design can regenerate the evaluated edits without the Blender work files. Camera, lighting, shadow, roughness and emission settings come from the design. Shader graphs, animation and physics simulation are outside this round trip.
- `--fbx` implies Blender authoring and writes an additional FBX/ directory with runtime rooms, optional posed collision overrides and Blender reimport checks. See [editor probes](world/ports/README.md). These checks do not certify native Unity or Unreal behavior.
- `--godot PATH` adds the playable project and its camera-route verification. The Blender-only build checks movable intersections and reopens both native files. It does not check gameplay physics or camera clearance.

### World v1 contract

- `design.json` stores the authored geometry, colors, lights, movable IDs and camera keys before local color transfer. `effective/` contains the four exact final inputs as room.json, rig.json, items.json and guide.json. Use that directory without a reference to reproduce the graded result offline. Reuse the ungraded design for another palette.
- `LowPoly/` and `Voxel/` contain Room.glb, each local asset GLB and manifest.json keyed by instance ID. Coordinates are right handed, in estimated metres with Y up. The 4×4 transforms are row-major with translation in the last column. Materials, lighting and collision are preserved in the native Godot scenes.
- `world.json` records schema, verified counts, tool usage, repairs and timings. `verified.json` covers moves, attached colliders, restoration and the 600-point camera route per style. These checks do not establish physical accuracy, complete object discovery or traversability outside the route. `style.json` records the palette and color map if enabled. `--render` adds Walk.mp4 and Preview.jpg and requires a display.
- A new visual design can receive up to two targeted data corrections for structural or route errors. Use `--repairs 0` to disable. Model calls include the draft and diagnostics when correcting. Only a verified result is published. Failed visual attempts keep local staging files, including the image evidence and any response, in the reported private work folder. Delete these when no longer needed. Never submit sensitive photographs without authorization.

### Reference art on a locked scene

Use a verified design and a single concept image to direct both styles without reauthoring the room.

```sh
scenon world first/design.json study --art-direction concept.jpg --render
scenon world first/design.json softer --art-direction study/direction.json --strength 0.65
scenon world study/effective exact-rebuild
```

With an image, `--art-direction` sends only a resized art image to the Codex CLI. It requires an existing design or effective directory. Reuse the saved `direction.json` for offline application to any design. Use the original design for new variations, since applying a second direction to an already edited effective directory can compound changes. Strength zero skips inference and styling. The separate `--reference` option retains the earlier color-only behavior on saved designs.

The model describes a palette, a shape family, finish, light colors, intensity, contrast and an abstract tile of up to 24 strokes. The compiler can reshape movable prototypes and add inset aprons. Fixed geometry, shared fixed prototypes, IDs, instance poses, lamp locations, camera keys and collider policy stay fixed. An unsuitable proposal can keep its original form. Actual bounds and collision surfaces can change. For large matte architecture the native Godot materials also use a repeating pigment and emissive mask. Those masks are regenerated from `effective/rig.json` and are absent from the standalone geometry GLBs. `style.json` records the application and any skipped prototypes. For art-directed output `world.json` points to the profile via `art_direction`. Its `reference` flag is specific to the separate `--reference` mode.

### Scenon Studio

Install `scenon[world]` and provide Godot (tested with 4.7.2). Saved designs run locally. Generating new furniture from a photo requires a signed-in Codex CLI. Start with a saved world or reopen a Studio export.

```sh
scenon-designer first/design.json study/direction.json --output Exports
scenon-designer Exports/Scene-EXAMPLE/studio.json
```

Drop a PNG, JPEG or WebP into the window or browse for it. Studio estimates a palette, light colors, edge family, finish and ornament from local image statistics. For a model-authored interpretation, import the `direction.json` from the preceding section. Drop another `design.json` to add a room. Only pass trusted native scene libraries to the optional `--library` flag.

Drag the divider to compare both views at the same camera pose. Drag elsewhere to turn, scroll to move, press Space to follow the camera route and Tab to switch style. Geometry acts on movable forms, Material controls finishes and surface patterns, and Lighting affects the whole room. Click a mesh or list entry to preserve its original shape and finish. Each visited room retains its own direction, mix, style and locks. New rooms inherit the current mix without any locks. Undo restores the previous mix and locks. Reset returns to the original and can be undone.

Draft previews use the original or directed mesh and approximate color mixing. Without a cached direction the source stays visible during the first build. Wait for **Verified** to judge the exact result. Export snapshots the current settings, checks both styles, then writes a new directory without replacing previous work. Open `Godot/project.godot` for native editing. In Studio exports, `design.json` and `effective/` contain the applied design. Drop `studio.json` into Studio to recover the original design, direction, controls, style and locks. Direct edits in Godot do not flow back into this recipe. Studio saves one local draft per edited session in the Drafts/ subfolder of the export directory. Wait for **Draft saved** before interrupting a build. Click that badge to find the files. **Resume last** restores the latest session on startup, or drop a draft JSON to restore an older one. Drafts include the original designs and selected direction profiles. They omit image pixels, camera position, undo history and compiled scenes. Use Export for a verified Godot delivery.

### Local art direction

In Studio choose **Selection**, click one or more meshes or search for their IDs, then press **F** to frame them. Pick a reference or drop an image, adjust Geometry and Material, then click **Apply to N**. Click **Use room** to remove just those assignments. Deselect to hide the highlight. The divider always compares against the original design. Use Reset before editing for an otherwise untouched room.

Each selected ID gets its own treatment computed from source geometry and colors. Reassigning one member leaves the rest of its group alone. Whole-room lighting remains shared. Whole-room locks suppress local edits until unlocked. Linked instances split only where their designs differ. Walls must be independent mesh instances. Fixed architecture keeps its shape, with decorative masks only on eligible surfaces. During preview, cached full-strength treatments can appear before rebuilding colliders. Wait for Verified before assessing final geometry.

Local profiles are embedded in studio.json and session drafts. When present, the optional local array groups instance IDs by reference and strengths. The global direction.json alone cannot reproduce local assignments. Use studio.json with this version of Studio or rebuild the exported effective/ with this version of scenon world.

### Replace furniture

Choose **Replace**, select one unlocked movable item and press **F** to focus. Drop a photo of one piece of furniture. Only **Generate with Codex** sends the prepared photo, local dimensions and voxel pitch to the model. Invalid geometry can trigger one retry. Keep the selection until both styles verify. To work offline, drop a saved `Furniture/<id>.json` of similar size and choose **Load saved design**. Use **Restore previous furniture** to remove the override or Undo to step through edits.

Drafts and `studio.json` embed replacement parts without photos. Each replacement is fitted per style to the previous local bounds, after room and selection treatments. It preserves the instance transform and original collision triangles. Openings or new details can differ from collision. Keep `Room.collision.glb` beside `Room.glb` for baking. The native Godot scenes embed collision.

### Export an individual asset

Select one movable item in **Library**, **Replace** or **Selection**. Click **Export 3D**, then the folder icon. Studio creates a fresh folder in `Assets/` under your output directory. It exports editable GLB files and, when Blender is on PATH or installed in /Applications, native .blend files. Each collection is marked as an asset. The root is at the bottom center, with centered child origins and material slots. Copy a shared material before changing only one part.

Use **LowPoly** or **VoxelSolid** for part edits. **Voxel** preserves only game-visible surfaces. Moving a cushion can expose gaps. VoxelSolid adds internal contact faces and uses more triangles. The GLB coordinates are Y-up in metres. To recover the room placement, add the style pivot from asset.json, then apply the instance yaw and translation. Use **Import .blend** to explicitly apply Blender changes.

For a standalone extraction from an effective design without launching Studio or Godot, choose a new output directory. Omit the Blender flag for GLB only.

~~~sh
python -m scenon.world.interchange first/design.json Table04 out/table --blender /Applications/Blender.app/Contents/MacOS/Blender
~~~

### Return edited furniture from Blender

Select the same unlocked movable item in its original room. Keep the original parent empty named for the instance ID, parent every edited mesh to that hierarchy and keep the scene name LowPoly, Voxel or VoxelSolid. Save a copy. Drop one trusted .blend file or a pair onto Studio, or click **Import .blend**. This invokes local Blender with script auto-execution off. Only open trusted projects. Choose one file per style. A single import leaves the other style unchanged. The two styles are independently authored.

Studio reads evaluated static triangles under that parent and per-face opaque constant Principled BSDF base colors. It preserves the room's shading settings, including roughness. It does not import animation, rigging, UV textures, custom nodes or the Blender world. Positions use the root's local space and are fitted to the previous local bounds on each axis. The original instance transform and collision remain fixed. Moving the whole root in Blender will not move the furniture in the game. Use the same room because IDs are local to a room.

The edited mesh is stored inside the design and Studio recipe. Files are independent of the source .blend on replay. Both styles must verify before the change is applied. Undo, **Remove Blender edits**, export with **Export room**, or use **Export 3D** for another edit. Embedded mesh edits bypass procedural favorites. Keep the original .blend files for native modifiers and authoring data. The embedded copy stores evaluated meshes and base colors. No missing style is synthesized.

**Runtime geometry.** Install the world extra. On build, only Blender-edited styles are optimized. Low Poly uses bounded simplification of closed components with sampled surface checks (up to 3.5 mm) and culling of fully enclosed triangles. Voxel merges compatible grid faces and removes internal contacts. Export 3D retains the full edit meshes, including imported VoxelSolid contact faces. Each affected style writes geometry.json with triangle counts by asset. Use compile_world(..., optimize=False) for an unreduced reference in a separate folder.

The compiler writes Room.glb, individual asset GLBs and manifest.json before the Godot build. Asset GLBs have local coordinates, in metres with Y up. Room.glb already places each instance. Use linear vertex colors for albedo. For original_collision entries apply the instance transform once to the matching local mesh in Room.collision.glb. The Godot adapter interprets lighting, surface flags, collision and walkthrough controls.

### Reuse generated furniture

Click **+ Favorite** on a selected replacement to save its original parts locally under `Favorites/`. Favorites persist across sessions using the same output directory. In **Library** drag an entry onto a movable mesh or list row. Alternatively, choose the design and target and click **Fit to selection**. Batch replacement targets unlocked movable instances sharing the original asset key in this room. Hover to see the IDs. Undo restores the batch. Reuse performs no model calls. Each style fits the target bounds and keeps the original collision. Extreme aspect ratios can distort the design. Drafts and exports retain the actual parts even when opened without the library.

## Shared scene interface

Load a World style directory (`Room.glb` and `manifest.json`) or a Creation export (`world.glb` and `world.json`). Both expose stable instance IDs, prototypes, Y-up poses in metres, named mesh parts, materials, shadow and collision settings.

```python
from scenon.core.scene import Scene

scene = Scene.load("room/LowPoly")
chair = scene.instances["Chair"]
chair.transform[0, 3] += 0.25
chair.shadow = False
scene.save("edited")
```

`transform` is the authored pose. `mesh_transform` includes any offset to the GLB pivot. Use `chair.world_mesh()` for a placed copy of all visible parts of one instance, or `scene.to_trimesh()` for the full hierarchy. `scene.triangles` counts visible geometry once per instance. Collision overrides remain in local coordinates. `save` writes geometry and metadata in the input format, including original collision meshes or Creation evidence and settings. It does not regenerate design files, per-asset exports or an engine project.

### Static layout checks and repair

Use `scenon.core.layout` on either native scene format. Supply movable IDs explicitly.
Clearance is a sequence of world-space boxes given as pairs of minimum and maximum
XYZ coordinates. For a World camera path, `scenon.world.validation.walk_clearance`
converts sampled eye positions to conservative body and eye boxes.

```python
from scenon.core.layout import inspect, settle

edges = [{"kind": "support", "parent": "Floor", "child": "Chair"}]
aisle = [([.4, .075, -4], [.8, 1.505, 0])]
report = inspect(scene, ["Chair"], edges, aisle)
fixed, audit = settle(scene, ["Chair"], edges, aisle, limit=.12)
fixed.save("candidate")
```

Run after geometry export and before baking the engine project. The opt-in pass
returns a copy. It keeps `attach` groups rigid, pins groups containing fixed
objects and limits translation per axis in metres. It accepts a candidate only
when the set of failed support, contact, attachment, collision and clearance checks
strictly shrinks. Inspect `audit["after"]` for unresolved failures and use engine
verification on the final scene. A clearer layout can still change what a camera sees.

## Phone video or photo folder input (`ingest`)

Use `scenon ingest` to prepare a reusable capture for `scenon create` or the lower-level Creation tools. Run `python -m scenon.creation --help` to see the query, export and inspection commands.

```sh
scenon ingest ./scene.mp4 ./capture --max-frames 48 --scene-height-m 2.6 --level-from-depth --keep-sfm
python -m scenon.creation ./capture query 0 100 100
```

The same command accepts a photo directory. Use overlapping views with parallax. `--adaptive` allocates frames by motion as well as elapsed time. `--keep-sfm` retains sparse points and tracks for Creation. Scale comes from the estimated vertical span unless you provide `--scale-meters`. Use `--depth-dir` for aligned 16-bit depth PNGs in millimetres.

See the [delivery guide](../docs/scene_understanding/creation80/DELIVERY.md) for scene evaluation and Godot playback.

### Optional Gaussian reference

For a static scene, predict depth at a calibrated camera from other registered RGB-D frames. Frame numbers are zero-based. The examples use frames 0, 1, 3 and 4 as sources and only the calibration of frame 2 as the target.

```sh
python -m scenon.creation ./capture query 2 100 100 --gs-from 0 1 3 4
python -m scenon.creation ./capture inspect ./world.glb --frames 2 --gs-from 0 1 3 4
```

Without `--gs-from`, Creation uses the original capture. With it, the provider keeps visible reprojected depths and uses Gaussian Splatting to fill supported gaps. The default sampling stride is 4. Use `--stride 1` for full resolution. A query reports the method, Gaussian support and disagreement. Unsupported rays return null depth. Derived views have a `gs:` prefix and cannot enter the CLI revision journal. Fit once in Python to query several cameras.

## Source layout

`create/` coordinates autonomous authoring and replay. It uses `creation/` for calibrated observations and grouped scenes, `world/` for native Low Poly and Voxel builds, and `delivery/` for Godot verification. Run `python -m scenon.creation` to use the capture and scene tools independently.

| Path | Responsibility |
| --- | --- |
| `cli.py` | Dispatch `create`, `edit`, `restyle`, `theme`, `deliver`, `showcase`, `world`, `intent`, `ingest` and `doctor` |
| `adapters/video_ingest.py`, `adapters/sfm.py` | Frame selection, COLMAP registration, retries and capture export |
| `adapters/depth.py`, `adapters/leveling.py` | Stereo and monocular depth, cross-view filtering and gravity alignment |
| `adapters/hero_providers.py`, `adapters/hero_http.py` | Image-to-3D providers, destination checks, redirects and transport deadlines |
| `core/glb.py`, `core/scene.py` | Binary glTF data and the shared editable scene interface |
| `core/json_io.py`, `core/paths.py` | JSON I/O and local file checks |
| `core/executables.py` | Godot and Blender discovery |
| `core/collision.py`, `core/visibility.py` | Mesh intersections and calibrated depth rendering |
| `core/layout.py`, `core/placement.py` | Public layout checks, surface measurements, relationships and clearance |
| `core/settle.py`, `core/sweep.py`, `core/tolerances.py` | Bounded repairs, contact intervals and shared placement tolerances |
| `core/styles.py` | Style profiles, validation policies, shaders, lighting defaults and moods |
| `create/pipeline.py`, `create/agent.py` | Pipeline checkpoints and isolated Codex calls |
| `create/frame.py` | Floor alignment, ceiling detection and key views |
| `create/bind.py`, `create/binding_rules.py` | Intent binding, multi-view lifting, style hints and object relation rules |
| `create/author.py`, `create/batch_author.py` | Scene compilation, parallel object batches and targeted repairs |
| `create/looks.py` | Indoor and outdoor prompts, style guidance and lighting rigs |
| `create/assets.py` | Hero selection, fit checks and asset plans for replay |
| `create/geometry.py`, `create/seating.py` | Geometry checks and vertical seating of connected groups |
| `create/clearance.py`, `create/canopy.py` | Floor and overhead coverage, settling targets and camera clearance |
| `create/compile.py`, `create/corridor.py` | Edit probes, delivery settings, walk routes and blocker diagnostics |
| `create/refine.py`, `create/refine_gates.py`, `create/critique.py` | Refinement, edit permissions, repair prompts and engineering acceptance |
| `create/restyle.py`, `create/projection.py` | Checkpoint replay, mood settings and calibrated source view selection |
| `create/temporal.py`, `create/compare85.py` | Moving-camera stability checks and comparisons of delivered scenes |
| `creation/` | Capture queries, grouped construction, tracking, relations, repair and verification |
| `creation/depth.py`, `creation/observe.py` | Calibrated views, backprojection, surface sampling and depth transfer |
| `creation/hero.py`, `creation/hero_sanitize.py` | Hero mesh decoding, fitting and validation of generated GLBs |
| `creation/hero_library/`, `creation/endfield_hero_library/` | Native Genshin and Endfield GLBs and their indexes |
| `creation/projection.py`, `creation/restyle.py` | Planar texture export, material translation and geometry preservation checks |
| `delivery/config.py`, `delivery/build.py` | Resolve native sources, bake `Atelier.scn`, package and verify `Game.zip` |
| `delivery/textures.py`, `delivery/review.py` | Check embedded textures and UV bindings, generate offline review |
| `delivery/templates/` | Godot project, runtime, shaders, mood controls and verification scripts |
| `intent/` | Brief interpretation, design permissions, proposals and review |
| `style/color.py`, `style/lowpoly.py`, `style/voxel.py` | OKLab harmonization, mesh reduction and voxel meshing |
| `style/packs.py`, `style/handpainted.py`, `style/endfield.py` | Material pack interface, painted Genshin tiles and Endfield PBR finishes |
| `world/` | Dual-style authoring, art direction, furniture edits, compilation and runtime meshes |
| `world/primitives.py` | Shared asset identifiers, style names and bounds |
| `world/blender/` | Blender add-on backend, room and asset export, .blend round trips and verification |
| `world/ports/` | FBX export and [editor probes](world/ports/README.md) for Blender, Godot, Unity and Unreal |
| `world/studio/` | `scenon-designer`, Godot UI, visual feedback and paired room reviews |
| `world/engine.py`, `world/templates/` | Bake `LowPoly.scn` and `Voxel.scn` together and verify the shared camera route |
| [Tests](tests/README.md) | Development checks |
