# Scenon FBX editor probes

These optional probes test the same static runtime geometry across importers. Use fresh output folders and trusted inputs. The package uses plain FBX and JSON, without editor-specific plug-ins for geometry. Keep the original Blender projects and GLB manifests for authoring.

## Prepare

Run from the repository root with the Blender and Godot executables on PATH. The source directory may contain multiple compiled rooms. The examples below use zsh.

```sh
scripts="$PWD/scenon/world/ports"
export SCENON_ROOMS="$PWD/exports/fbx"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python "$scripts/fbx.py" -- "$PWD/exports/rooms" "$SCENON_ROOMS"
godot --headless --script "$scripts/fbx_smoke.gd" --quit-after 2 -- "$SCENON_ROOMS"/**/checks.json
```

Blender loads Room.glb with manifest.json and any local collision overrides from Room.collision.glb. Each mesh has a stable instance name. Room.fbx uses metre units. Paint slots are named Paint_RRGGBB using quantized linear RGB. Use the slots or vertex colors once, without multiplying the two. Colliders.fbx only contains collision overrides, already posed. Keep those meshes invisible. All other collidable objects use their visible mesh. checks.json records world bounds in Blender X, Y, Z and the intended collision flags. This package excludes gameplay, cameras, lighting, shader graphs and native physics materials.

Blender reopens each FBX, checks poses, triangle corners in world space, color values, material assignments and mesh names. A successful scene prints BLENDER OK. Godot independently imports FBX meshes and checks instance identity, world bounds, paint slots, vertex RGB and triangle counts. Require a final GODOT FBX checked line with the expected number of meshes and zero failures.

## Native editor smoke tests

These scripts create new assets and levels. Use an empty disposable project in each editor and close any unsaved work. Point SCENON_ROOMS at the folder containing the generated checks.json files. With the supplied archive, set scripts to the extracted scripts directory and SCENON_ROOMS to the extracted edit or base directory. Set UNITY and UE to the editor executables. Keep the resulting logs.

### Unity

Target Unity 6 with a blank built-in render pipeline project. Each successful room saves a Room.unity scene in a new folder under Assets. Check editor exit status and require SCENON UNITY OK followed by the expected room count. The test checks instance names, triangle counts, color-attribute presence, paint names, consistent world scale and orientation, and MeshCollider assignment. See [Unity axis conversion](https://docs.unity3d.com/kr/current/ScriptReference/ModelImporter-bakeAxisConversion.html).

```sh
mkdir -p "$UNITY_PROJECT/Assets/Editor"
cp "$scripts/ScenonSmoke.cs" "$UNITY_PROJECT/Assets/Editor/"
"$UNITY" -batchmode -nographics -quit -projectPath "$UNITY_PROJECT" -executeMethod ScenonSmoke.Run -logFile "$PWD/unity.log"
```

### Unreal Engine

Target UE 5.5 with Python Editor Script Plugin and Editor Scripting Utilities enabled. Use the legacy FBX importer so [FbxStaticMeshImportData](https://dev.epicgames.com/documentation/en-us/unreal-engine/python-api/class/FbxStaticMeshImportData?application_version=5.5) options apply. For versions using Interchange FBX by default, set Interchange.FeatureFlags.Import.FBX=False in the disposable project's ConsoleVariables section before starting the editor. Set UE_PROJECT to an absolute .uproject filename. The probe imports one static mesh per object, baking scene transforms, and saves a new map in /Game/Scenon_* per room. Check for SCENON UNREAL OK and the expected room count. The script checks mesh identities, world bounds, triangle counts, imported palette names, and static collision settings. A lone mesh can take its FBX filename. UE reads it as the unique expected entry.

```sh
"$UE" "$UE_PROJECT" -unattended -nosplash -ExecutePythonScript="$scripts/unreal_smoke.py" -abslog="$PWD/unreal.log"
```

Neither editor script tests visual parity or runs physics simulation. Confirm target lights, shader behavior, camera directions and collision queries before release. Syntax checks and other importers do not establish success in an untested editor.
