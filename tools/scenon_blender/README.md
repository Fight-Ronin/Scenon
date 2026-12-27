# Scenon Rooms for Blender · V3

Install the Scenon Python package with its world dependencies in a separate environment. The Blender add-on uses only the bundled Python APIs and runs jobs in a separate interpreter. Tested on Blender 5.3 for macOS.

From the repository root, prepare an installable add-on.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[world]'
(cd tools && zip ../ScenonRooms.zip scenon_blender/__init__.py scenon_blender/local.py)
```

Use Edit → Preferences → Add-ons → Install from Disk, select ScenonRooms.zip and enable Scenon Rooms. In its preferences, set Python to the absolute path of .venv/bin/python (Scripts/python.exe on Windows). Keep the virtual environment symlink. Set the optional Godot executable if needed. The panel also accepts SCENON_PYTHON and SCENON_GODOT environment variables supplied when starting Blender.

## From a room image to both editable styles

1. In Object Mode press N and select Scenon. Start in a clean file, or expand **New room**. Drop one JPEG, PNG or WebP into the 3D View and choose **Scenon Room**. The drop only opens a local preview. Use **360° panorama** for a 2:1 equirectangular photo. Choose a writable output folder. For a game build enable **Check route in Godot** and set the Godot executable.
2. Choose the generation mode below. Click **Generate both styles**. Work continues in a separate process. Changes to a dirty scene remain in Blender. Save them before using **Open result**.
3. In **Review**, inspect movable counts, triangles, inference use, repairs and route sampling. **Compare room views** opens the saved Blender Workbench views with the input evidence when available. Use **Back to room** to return. These fixed viewpoints are for visual inspection. Godot checks sampled camera positions, colliders and object movements separately. With Godot disabled the panel reports an unchecked route.
4. Select a movable item or one of its mesh children. Use **Sliders** for local geometry and paint, or the furniture agent below. Check both styles and **Detect changes**. Sliders rebuild the current style only. Repeat for the second style when matching both. Open **Export both styles** to compile a fresh revision. Enable FBX and Godot as needed. Save unsaved work before switching between **Open result** and **Open original**.
5. Keep the project directory together. It includes design.json, the effective design, world.json, LowPoly and Voxel folders with Room.blend, Room.glb and the baseline data. The panel also writes review.jpg and review.json with the new revision ID and the parent ID for exports. The preview describes the last published files. Re-export to update it after editing.

### Generation modes

- **Live photo** requires the Codex CLI and sign-in. Check **Send this photo to Codex** only for an image you can share. The worker sends a resized RGB image or six panorama directions and requests a structured scene. Up to two further calls can correct invalid designs using the generated description and validation errors. The project retains the evidence image. Changing input or starting a job clears consent.
- **Offline photo replay** uses the original photo and matching panorama setting. Set **Replay** under the room photo to a previous design.json with its sibling evidence.jpg. The worker verifies the processed JPEG matches and rebuilds from that saved design without online fallback. JPEG encoders may differ across installations. The evidence comparison checks the image pairing only. Use trusted designs.
- **Offline design** takes a design.json directly as Source. No photo or login is required.
- Room review uses the installed Blender graphics backend. On a headless build without graphics, use the ordinary world command without the interactive review. A single photograph cannot establish measured scale or hidden details.

### Draft recovery

The worker saves working copies before switching styles, rebuilding, comparing or exporting. After a restart open the matching original Room.blend and choose **Recover drafts**. Select Scenon Drafts/<session>/session.json under the output directory. The worker checks both draft identities and reports changes before opening the last captured style. Edits made after a checkpoint require another snapshot. Saving the entire export gives you a separate reusable project.

Movable furniture edited inside its original bounds keeps the initial solid for runtime collision on the first import. Changes to already fitted furniture retain its fit constraint. Resizing a fresh, unconstrained object can change its collision. Check the exported game scene before delivery.

- Select a movable root or mesh child. Regenerate selection rebuilds that entire item from the current project baseline, keeping its anchor. Shape moves intermediate heights and preserves overall extents. Art takes a reference image or direction.json for palette transfer. Tint is applied after Art. Use zero shape and zero strength for the project original. Undo is available before switching files.
- Detect changes compares the captured working copies with the baseline. It lists changed IDs, pose, mesh, color, addition and deletion. Rerun after further edits. Edit the Principled base color. The viewport display color alone is not the export color.
- Switching loads a separate file and starts new undo history. The add-on saves snapshots under Scenon Drafts before switching, regenerating, detecting and exporting. A session.json checkpoint tracks the working pair. Export to create a reusable revision.
- Export both styles writes a new project with editable Blender files and runtime GLB. Enable FBX and Godot as needed. The paired styles share placements, additions and removals at compile time. Shape and paint stay separate. Open the new revision to start from its baseline. Conflicting placements fail before publication.

Keep native artist files for modifiers and advanced materials. The round trip reads evaluated static geometry and opaque paint. See the repository's scenon/README.md for whole-room edit constraints.

## Natural-language furniture edits

Select one movable furniture root or a child in Object Mode and describe the desired change in the Scenon sidebar. Include what to preserve. For a new plan, sign in to the Codex CLI and check **Send brief + parts to Codex** before **Propose A / B**. The prompt includes the request and both catalogs for that object (part numbers, labels, colors and local bounds). No room files or images are attached. Each new request needs consent. To run offline, choose **Replay** and point **Plan** at a saved plan.json with the same request, object ID and both catalogs. Clear the path to resume live requests.

Compare A and B, switch between Low Poly and Voxel, and inspect the repair notes. The star marks the planner's initial preference. **Restore** returns to the prior working copy. **Keep both styles** adopts the current pair. Check **Detect changes**, then **Export both styles** before closing. Plans and verification reports are saved with the drafts.

With remodeling off, available operations are per-part solid color and anchored scaling. Validation may reduce a scale or keep only paint to protect overall bounds and existing contacts. It uses part bounding boxes, not exact surface clearance. Preview both styles before accepting. Use remodeling mode below to add or replace parts.

## Remodeling parts

Turn on **Remodel parts** for a topology change. For example, ask for a scalloped upholstered back while keeping the arms and feet. The selected root must contain closed, outward-facing static mesh parts. Replacement targets must be local single-material leaves parented directly to the root. The planner identifies parts independently in each style and describes both alternatives as groups. Each group removes old parts and inserts new solids in the same local region. Empty removal lists add parts inside the whole item. Empty insertion lists delete parts. At least one original part must remain.

Each alternative can contain up to 12 groups and 48 new parts. The allowed solids are boxes, rounded pads, arches, tapers and three axes of cylinder. Low Poly uses a faceted surface and Voxel uses a local stepped grid. The worker checks dimensions, solid contact paths within 0.1 mm and fully buried additions. Small missing outer extents up to 15 mm can be restored inside the group's original bounding box. One corrective request is allowed for an invalid live plan. The scene's existing collision geometry stays in place. Contact checks allow internal overlaps and do not establish structural strength.

Preview shows removed and added counts. A saved remodeling plan requires the same toggle, source catalogs and brief. Keep both styles, then export to a new revision to continue editing the new parts. Turn the toggle off for ordinary paint and scale edits.

## Reference-guided remodeling

In Object Mode select one movable furniture root or one of its mesh children. Open the Scenon tab in the 3D View sidebar and turn on **Remodel parts**. Drop a PNG, JPEG or WebP into that viewport and select **Scenon Reference** in Blender's drop menu. **Choose reference** opens a file picker. The image appears in the panel locally. Click × to clear it. The image must be static and at most 40 megapixels.

Leave the brief empty for a visual interpretation or describe what to preserve. For a new plan, confirm **Send to Codex** and click **Propose A / B**. The planner receives one oriented image (at most 1440 pixels on the long side, no source metadata, transparency composited over white), optional text and the selected item's two catalogs. A correction attempt can send the same evidence a second time. Review both proposals in context before keeping one. To replay offline, select the same image, object, mode and brief, turn on **Replay**, and select the matching plan.json. Changing the file name alone is fine. No online consent is needed for replay.

With a reference only, a proposal can replace the entire set of visible children under the existing root. The single all-parts group must have a nonempty connected result. It uses the same original dimensions, pose and collision proxy. Check the part counts and shape before export. Text is guidance to the model, not a hard per-part lock. Single-photo inference estimates hidden sides, approximates decoration and uses solid colors. No reference is projected into the scene.

## Visual feedback on a paired remodel

Use a saved paired remodel with matching part names and local layouts in Low Poly and Voxel. Select furniture in either style and choose its target photo in **Remodel parts**. Clear any Replay path. Enable **Visual feedback**, then confirm **Send to Codex** and click **Review & repair**. This mode sends the target, optional brief, normalized part information and isolated Workbench evidence of the selected furniture. Front, oblique and side views are generated for both styles. The worker retains the evidence and decisions in the drafts. The room itself is excluded from the evidence renders.

A diagnosis may stop or propose up to 16 localized part edits and 8 additions per pass. The worker checks the geometry, writes and rereads Blender drafts, then compares both styles against the reference in shuffled order. An edit is accepted when at least one style improves and neither loses. Ties in both styles or conflicting preferences keep the last accepted pair. After two passes the planner explicitly weighs visible benefit against further inference cost. The hard limit is four passes and eight calls. Workbench requires a functioning Blender rendering backend.

Inspect **Before** and **After**, compare both styles, and look at the actual room angle before accepting. **Views and reports** contains the round folders and result.json. Each accepted trial is under its round's A directory. The panel exposes the last accepted pair. An earlier pair can be recovered with the room compiler's edit inputs for the same revision. **Restore** returns to the starting draft. No edits are applied when the model keeps the baseline.

### Correcting a failed live job

A live generation can leave a hidden .world-* folder containing its unpublished attempt. For a failed correction with saved evidence and a valid original model reply, the panel can set **Resume** to that folder's failed.json. You can also pick it manually using the room Replay field. Use only trusted job folders. Confirm that the generated scene and error may go to Codex. Resume starts from the stored initial response, rechecks it and can make up to two fresh correction calls. It does not request the whole design again. The new world.json includes the earlier usage. Clear the field for a fresh job.

The panel also checks for one spatial error in inferred designs and photo replays. When an opening in a translated slab is offset and its profile fits uniquely between the inner and outer contours of a matching fixed insert, the compiler can convert that cut into the slab's local coordinates. Changes are recorded in world.json under aligned_openings. Direct design imports and manual Blender exports preserve authored cut coordinates. The correction is limited to compatible profiles. Review the final room.
