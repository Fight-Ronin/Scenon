# Scenon Exhibition Asset Provenance & Attribution

## Original Scenon Stylized Exports — MIT License

Scenon generated all 13 interactive models in `assets/glb/`, the stylized WebP renders in `assets/views/` listed below (including posters), and the collage in `assets/og-preview.jpg`. The repository’s [MIT License](../../LICENSE) covers these exports.

| World | GLB files | Stylized WebPs by folder |
| --- | --- | --- |
| Citrus Attic | `citrus_anime.glb` | `citrus/toon_*.webp`, `citrus/ink_*.webp` |
| Poolside Lounge | `poolside_voxel.glb`, `poolside_lowpoly.glb` | `poolside/voxel_*.webp`, `poolside/lowpoly_*.webp` |
| Hearth Lounge | `hearth_genshin.glb`, `hearth_endfield.glb`, `hearth_lowpoly.glb`, `hearth_voxel.glb` | `hearth/genshin_*.webp` (including Night), `hearth/endfield_*.webp`, `hearth/lowpoly_poster.webp`, `hearth/voxel_poster.webp` |
| Checkered Kitchen | `kitchen_toon.glb` | `kitchen/toon_*.webp`, `kitchen/ink_poster.webp` |
| Meadow Courtyard | `meadow_ghibli.glb`, `meadow_golden.glb`, `meadow_endfield.glb` | `meadow/ghibli_meadow_*.webp`, `meadow/golden_*.webp`, `meadow/endfield_*.webp` |
| Bistro Edit | `bistro_ghibli.glb`, `bistro_cyber.glb` | `bistro/ghibli_morning_*.webp`, `bistro/cyber_bistro_*.webp` |

Both sides of the Meadow Courtyard and Bistro Edit comparisons use original Scenon renders.

## Real-Photo Comparison Frames

The 12 real-world camera frames used solely in the calibrated side-by-side comparison curtain:

- `assets/views/hearth/real_00.webp` through `assets/views/hearth/real_05.webp`
- `assets/views/kitchen/real_00.webp` through `assets/views/kitchen/real_05.webp`

are derived from the **ARKitScenes** dataset (Apple Inc., scenes `45663149` and `44358634`):

> Baruch, Gilad, Zhuoyuan Chen, Afshin Dehghan, Tal Dimry, Yuri Feigin, Peter Fu, Thomas Gebauer, Brandon Joffe, Daniel Kurz, Arik Schwartz, and Elad Shulman. "ARKitScenes: A Diverse Real-World Dataset for 3D Indoor Scene Understanding Using Mobile RGB-D Data." NeurIPS 2021 Datasets and Benchmarks Track.

These 12 comparison images are NOT covered by this repository's MIT License; they remain governed by the upstream [Apple ARKitScenes License](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE) (which sets specific non-commercial and conditional commercial terms). Any reuse or redistribution of these 12 frames must comply with the upstream Apple ARKitScenes License.
