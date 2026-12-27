# Local tools

- **Blender add-on** · See [scenon_blender/README.md](scenon_blender/README.md) for local Blender 5+ scene editing and round-trip verification.
- **Output cleanup** · `tools/clean_artifacts.py` previews and prunes regenerable intermediate files under the ignored `outputs/` directory.

```sh
python3 tools/clean_artifacts.py
python3 tools/clean_artifacts.py --study <name> --list
python3 tools/clean_artifacts.py --study <name> --apply
```

The default invocation runs in preview mode without deleting files. Pass `--apply` only after active runs finish; deletions under `outputs/` cannot be undone via Git. Source captures, recordings, and delivery archives are excluded by default.
