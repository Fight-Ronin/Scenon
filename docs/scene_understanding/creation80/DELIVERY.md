# 8.0.1 · 交付已有的 Scenon 场景

`scenon deliver` 每次读取一份原生场景，输出一份可单独运行的 Godot 工程。需要 Python 3.11+、Scenon 基础依赖和 Godot 4。本轮验证环境是 macOS、Python 3.13、Godot 4.7.2 Forward+。在安装 Scenon 时，所有引擎模板都随 wheel 安装。运行工程本身只需 Godot。

## 使用

将可执行文件路径传给 `--godot`、设置 `GODOT` 或将 `godot` 放入 PATH。每条命令都可以单独运行，输出路径须为新目录。

```sh
scenon deliver Pool LowPlay --style lowpoly --render
scenon deliver Pool VoxelPlay --style voxel --render
scenon deliver Attic InkPlay --style ink --settings edit.json --render
scenon deliver Attic ToonPlay --style toon --settings edit.json --render
scenon deliver ToonPlay/Source Rebuilt --style toon --render
```

- **Low Poly 和 Voxel** 各取 `Pool/LowPoly` 或 `Pool/Voxel` 的 `Room.glb` 与 `manifest.json`，需要时带上原始 `Room.collision.glb`。也可直接传单个风格目录。保留切面、体素几何、顶点色、粗糙度、自发光和阴影选项。输入已选好几何，交付时不做网格转换。独立改名的裸 GLB 目录无法自动鉴别造型风格。
- **Anime** 读 `Attic/world.glb` 与 `world.json` 的分组、材质和灯光。Ink 强调轮廓、暗部排线和色块。Toon 使用更柔和的明暗和边线。两者独立烘焙，均可接受不同的 Creation 造型。
- **相机和任务** 优先沿用输入配置。标准 World 读取旁边的 `effective/{items,guide,rig}.json`，用导览相邻位置的水平投影逐段验证，默认地面 y=0、角色高 1.7 m、半径 0.20 m。飞行镜头、楼梯或离地路线应传入实际角色和地面任务。Creation 读取已有的视角、角色、路线和演示位移。没有其他路线时加测返回段。没有演示时默认试移首个未锁定且有碰撞体的可编辑组，沿世界 X 轴平移 10 cm。
- **范围** 支持这两套原生静态数据。暂不支持有颜色贴图的外来 GLB 或 World 的可选 ornament 贴花。相机、锁定、可移动范围和任务仍来自场景或显式配置。视频观测、自动绑定意图和资产创作在上游完成。

### 给定任务

`--settings` 的 JSON 按顶层键替换已有设置。独立场景缺少相机或角色时要提供 `views` 与 `player`。以下示例展示格式，ID 和坐标须与输入相符。采用 Y 向上、米制世界坐标，地面点写成 [x,z]。

```json
{
  "intent": "橘树原位，试移小罐，穿过工作间。",
  "views": [{"eye": [1.107, 1.464, 0.984], "at": [-1.299, 0.907, 0.087], "fov": 61}],
  "player": {"feet": [0.582, 0.051, 1.654], "at": [0.582, 1.176, -1.54],
             "height": 1.561, "radius": 0.145, "walk_m": 2.742},
  "routes": [{"id": "studio", "from": [-0.505, 1.594], "to": [-0.505, -1.602]}],
  "locked": ["Orange", "Floor", "Walls"],
  "editable": ["Tin", "Stand", "Desk"],
  "probe": {"uid": "Tin", "shift": [0.028, 0, 0.084]}
}
```

`editable` 指直接选择范围。未提供时沿用 World 的 items 或开放未锁定的组。原场景的 `relations` 继续生效。attach 双向随动，support 由支撑者向负载传递，contact 不联动。只要联动会触及 `locked`，该次选择就会被拒绝。保护适用于运行时编辑器，工程作者仍可在 Godot 内修改资产。

## 交付与复核

1. 解压 `Game.zip`，导入 `Game/project.godot`。打开 `Walk.tscn` 查看主场景，打开 `Atelier.scn` 直接编辑几何层级。F5 启动。Tab 切换机位，G 步行，按住鼠标右键搭配 WASD 与 QE 飞行。
2. 点击或用方括号选组。方向键与 PageUp / PageDown 移动，Shift 加大步幅，R 旋转，T 换色，X 重置。Ctrl 或 ⌘ 搭配 S 保存，O 载入，Z 撤销，Y 重做。运行时存档位于 Godot 的 user 目录，按项目路径和风格隔离。换目录后需自行迁移存档。重开后撤销的是本次载入。
3. `Source/` 保留原生 GLB、清单和解析后的 `delivery.json`，支持仅凭此目录重新交付同一方向。归档中不含历史实验脚本或旧工程缓存。`Review.html` 可离线查看，`--render` 额外用真实 GPU 渲染视角并检查尺寸与空帧。省略时页面明确提示尚未渲染。
4. `verified.json` 记录从交付 ZIP 新解压的两次启动。首个进程选中目标、试移、核对联动与物理服务器变换、撤销、重做、存档、恢复并按给定角色独立实走每段。第二个进程载入，核对全部组，再撤销、重做和恢复。烘焙核对数量，运行时核对各组与源文件的包围盒中心，容差 0.5 mm。
5. 复用 `scenon.core.collision` 检查试移前后涉及随动组的可见网格。新相交对阻止发布。原有相交仍记录，当前检查不量化同一对的加深程度，不保证连续扫掠、支撑稳定性、任意后续编辑或全局无碰撞。通行按初始布局验收。任何强制检查失败都不发布该目录。

## 本轮实测

从干净虚拟环境安装 wheel，在仓库外仅使用各自的 Source 重建。四个包随后独立解压并通过默认入口启动。所有数字均来自已有样例的回放。

| 样例 | 方向 | 可选组 / 总组 | 网格 / 三角面 | 角色实走 | 渲染机位 |
|---|---|---:|---:|---:|---:|
| 泳池 N2 | Low Poly | 18 / 74 | 74 / 82,092 | 10 / 10 | 11 |
| 泳池 N2 | Voxel | 18 / 74 | 74 / 112,872 | 10 / 10 | 11 |
| 橘树阁楼 7.7 | Ink | 49 / 58 | 128 / 103,692 | 4 / 4 | 8 |
| 橘树阁楼 7.7 | Toon | 49 / 58 | 128 / 103,692 | 4 / 4 | 8 |

泳池移动 ReclinerA 10 cm，Envelope 和 PalmSouth 锁定。ReclinerA 与 Grout 在两种原版几何中已相交，终点没有新增相交对。阁楼移动 Tin，保护 Orange 等六组，试移前后小罐均无相交。额外用 7.6 卧室 Toon 做无渲染复测，44 组、4 段路线及 Radio 的重开恢复通过。未用新视频做自动创作或四方向同场景盲测。

运行 `GODOT=/path/to/godot python -m pytest scenon/tests/test_delivery.py scenon/tests/test_cli.py` 可用临时构造的场景独立复测四个方向、联动、原始碰撞、存档与阻塞拒绝。缺少 GODOT 时会跳过五项引擎集成测试。
