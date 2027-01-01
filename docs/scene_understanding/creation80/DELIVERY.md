# Scenon 9.0 · 交付与验证 Godot 场景

`scenon deliver SOURCE DEST --style STYLE` 读取一份原生场景，在新目录中生成独立的 Godot 工程、源文件和离线复核页。使用 Python 3.11+。建议用 Godot 4.7.2 复核全部六种风格。可通过 `--godot`、环境变量 `GODOT` 或 `PATH` 指定可执行文件。烘焙与验证以无窗口模式运行，`--render` 需要支持 Forward+ 的图形环境。

## 选择输入与风格

| 输入 | `--style` | 所需文件 |
| --- | --- | --- |
| World 工程或单风格目录 | `lowpoly`、`voxel` | 对应的 `LowPoly/` 或 `Voxel/` 下的 `Room.glb`、`manifest.json`，使用原始碰撞体时还需 `Room.collision.glb` |
| Creation 分组场景 | `ink`、`toon` | `world.glb`、`world.json` |
| Creation 贴图场景 | `genshin`、`endfield` | `world.glb`、含贴图清单的 `world.json`。交付时核对贴图和 UV 绑定 |

`--style` 应与输入的原生风格一致。已有交付包可直接用 `Source/` 重新构建。以下示例各自使用独立的输入目录。

```sh
scenon deliver Pool LowPlay --style lowpoly
scenon deliver Pool VoxelPlay --style voxel
scenon deliver InkStudio InkPlay --style ink
scenon deliver Terrace ToonPlay --style toon --settings edit.json
scenon deliver Garden/Source GardenReplay --style genshin --render
scenon deliver Factory/Source FactoryReplay --style endfield --render
```

## 从检查点换主题或编辑

用 `scenon create` 保存工作目录。下例从同一个 Creation 检查点分别换主题和编辑场景，最后用 `scenon showcase` 将两份交付的渲染图嵌入离线 HTML。Create 和 Edit 会将选定的图像与指令交给 Codex。Restyle 默认在本地回放，保留场景布局。新一轮编辑可从 `night_work` 继续。

```sh
scenon create dining.mp4 Dining --intent "固定餐桌，保留窗边通道" --style genshin --work-dir dining_work
scenon theme list
scenon theme inspect ghibli_meadow
scenon theme create Cafe --prompt "晨光、浅色橡木和鼠尾草绿织物" --base-style genshin --preview
scenon restyle dining_work Morning --style-spec Cafe --mood day --alive --render
scenon edit dining_work Night --prompt "在墙上加一块霓虹招牌，保持通道畅通" \
  --style-spec cyberpunk --mood night --work-dir night_work --render
scenon showcase Dining.html Morning Night --labels Morning Night --embed
```

- **Theme Packs** 支持在 `create`、`restyle`、`edit` 中用 `--style-spec` 指定内置主题名、目录或 `style.json`。主题基于 `genshin` 或 `endfield`。若另传 `--style`，两者须一致。StyleSpec 可用 `role_materials` 为程序化部件指定材质，例如在 Genshin 主题中将 `dining_table` 映射到 `oak_planks`。
- **光照与户外地平线** 四种 Creation 风格在 Restyle 和 Edit 中支持 `--mood day|golden|night`。启用光照预设后，按 **M** 切换。露天场景可由 Creation 自动生成 `outdoor_horizon`，延伸地表并绘制远景。远景不计入可行走区域。室内反射探针与户外地平线互斥。
- **Alive Worlds** 在 `create` 或 `restyle` 中加 `--alive`，根据主题和物件生成环境效果与交互。运行时按 **V** 切换环境效果，按 **E** 触发附近可用的交互。

## 设置试移与多高度步行路线

`--settings edit.json` 按顶层键覆盖原设置。缺少相机或角色时需补充 `views`、`player`。坐标单位为米，Y 轴向上。下面假设地形从西侧的 0 米升至东侧的 2.5 米，场景中有可试移的 `Chair`。请按实际场景调整 ID、坐标和净空。

```json
{
  "views": [{"eye": [-4, 1.6, 0], "at": [4, 3, 0], "fov": 55}],
  "player": {"feet": [4, 2.535, 0], "at": [-4, 1.5, 0], "height": 1.65,
             "radius": 0.18, "walk_m": 8, "spawn_end_y": 0, "min_walk_y": -2},
  "routes": [
    {"id": "ascend", "from": [-4, 0], "to": [4, 0], "from_y": 0, "to_y": 2.5},
    {"id": "descend", "from": [4, 0], "to": [-4, 0], "from_y": 2.5, "to_y": 0}
  ],
  "locked": ["Terrain"],
  "editable": ["Chair"],
  "probe": {"uid": "Chair", "shift": [0.1, 0, 0]}
}
```

2.5D 地形用高度网格描述起伏。规划器检查局部支撑、坡度、踏面深度和角色净空。交付时根据碰撞体和物件 ID 生成 `walk_surfaces`，可识别 `Terrain`、`Ramp`、`Steps`、`UpperTerrace` 等地面。路线的 `from`、`to` 为 `[x, z]`，另用 `from_y`、`to_y` 指定高程。出生段用 `spawn_end_y` 指定目标地面高度。没有额外路线时，验证器加测返回段。

Godot 逐段驱动胶囊角色实走。查看 `verified.json` 中的 `save.routes`，核对 `status`、`blockers` 和实测 `end_y`。终点高程偏差超过 0.12 米会触发 `wrong_elevation`。将环境变量 `GODOT` 设为 Godot 4.7.2 可执行文件的路径后，可在仓库根目录复测[上下坡、台阶及阻塞用例](../../../scenon/tests/test_terrain_elevation.py)。

```sh
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q scenon/tests/test_terrain_elevation.py -k godot
```

## 打开与复核

1. 打开 `Review.html` 查看结果。加上 `--render` 时，`Views/` 保存各机位的 PNG。保留 `Source/` 中的原生文件和 `delivery.json`，便于复建。
2. 解压 `Game.zip`，导入 `Game/project.godot`。用 **F5** 启动，**Tab** 切换机位，**G** 步行。打开 `Atelier.scn` 可直接编辑几何层级。
3. 点击选择可编辑组，方向键和 **PageUp / PageDown** 移动，**R** 旋转，**T** 换色，**X** 重置。按住 **Ctrl / ⌘** 配合 **S、O、Z、Y** 保存、载入、撤销或重做。联动若触及锁定组，运行时编辑器会拒绝该操作。

发布前，Scenon 从交付 ZIP 全新解压工程，在两个 Godot 进程中检验试移、联动、撤销、重做、保存与重开。试移产生新的网格相交对或必检路线失败时，交付会中止。步行结果仅覆盖初始布局和指定路线，后续手动编辑仍需复核。
