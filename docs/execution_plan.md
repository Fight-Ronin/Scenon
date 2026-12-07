# Scenon 整体执行计划与多 Session 协同规范

2026-12-06 · 现行主计划（执行口令：`3 -> 2 -> 1`，双仓隔离：私有 `dev` 在 `Fight-Ronin/Scenon-dev`，公开 `main` 在 `Fight-Ronin/Scenon`）。历史实验与调研流水账保留在 [产品方向与里程碑](product_direction_plan.md) 与 [技术调研日志](agentic_scene_authoring_research.md)。

---

## 1. 产品总目标与核心架构

**一句话产品定义**：把一段真实环境的手机 RGB-D/位姿视频，在 ~10 分钟内变成 **Godot 中分件可编辑、可试玩的安全场景包（Track 2：`v0 -> v1`）**；当美术或程序后续修改拓扑、拆合部件或切换美术风格时，借助源视角与运动证据保住已有布局、局部材质与玩法绑定（Track 1：`v1 -> v2`）。

### 为什么是 `3 -> 2 -> 1`

1. **Stage 0（先做 `3`：最紧急）—— 工程收口 + 竞品基线对照**
   - 先把当前分散的脚本、Python 环境与超长文档收拢成单一可信入口，并在同一任务上亲手跑通原生工作流（Blender + Blendot + Godot）和现成竞品（HomeSpatial Restruct / LiteReality-Agent），确认哪些环节已经解决、哪些环节真正卡住开发者。
2. **Stage 1（产品底座 `2`：`v0 -> v1`）—— 陌生房间 10 分钟可编辑交付**
   - 基于已配准的手机 RGB-D，用路线覆盖体检、关键帧选区拆件/代理修补与自包含 Godot 工程包打通**任意陌生房间**的首次导入与编辑闭环。
3. **Stage 2（技术壁垒 `1`：`v1 -> v2`）—— 跨版本编辑存活与零静默误绑**
   - 当资产从 `v1` 重导出为不同拓扑/分件/风格的 `v2` 时，统一迁移三类编辑（物体位姿与父子关系、表面材质/贴花、交互绑定），遇到遮挡或相似件歧义时触发源图/运动消歧与人工点选修复。

---

## 2. 资产剪枝与边界锁定（Stop / Keep 清单）

在进入多 Session 并行开发前，所有成员与 Codex Session 必须遵守以下范围约束，避免在低收益分支上继续投入：

| 方向 / 模块 | 当前实测信号 | 现行决策 |
| --- | --- | --- |
| [采集适配](../scenon/adapters/arkitscenes.py)、[重建与评分](../scenon/core/reconstruct.py) | 餐厅与客厅 `41069021` 上 Spearman `0.961–0.984` 准确定位最差秒段（如电视墙 `92.4%` 错误率） | Keep，作为标准采集接入与风险体检入口 |
| [房间导出](../scenon/core/scene_export.py)、[原子发布](../scenon/core/scene_package.py)、[Godot 模板](../scenon/templates/godot_scene/README.md) | 历史实测重开后保留 `tabletop.tres` 与 `clue_card` 状态 | Keep，作为标准 Godot 工程包格式 |
| [跨拓扑匹配](../scenon/core/scene_transfer.py)、[Godot 编辑重放](../scenon/templates/godot_scene/room_sync.gd) | 历史实验验证拾取迁移、撤销与重做。现行修订支持玩法节点迁移、拆件确认与合件拦截 | Keep，复用源视角证据保护已有编辑 |
| 运动与多视角研究 | 运动轨迹成功将 RBO 徽章静默误绑转为确认请求；视差选帧优于纯共视点选帧 | 保留历史证据，当前房间匹配使用[可见性](../scenon/core/visibility.py) |
| 稀疏点自动补洞 | 办公室接受 `0` 面、大厅仅 `26` 面 | Freeze，缺损转为选区平面代理 |
| 仅改法线的面片分区 | `41069021` 盲评无明显偏好，易被纹理/颜色边界打断 | Freeze |
| LLM 纯数字路由 | 固定策略 `<1 ms` 零误绑；本地模型 `5.11 s` 且出现无依据猜测 | Freeze，使用固定规则 |
| 自定义 LOD 与手写场景 | Godot 默认 1 px 已够用；手写房间不可迁移到陌生视频 | Archive，历史结论保留在调研日志 |

---

## 3. 工作包状态与交付入口

| 阶段 | 工作包 | 状态 | 当前交付 |
| --- | --- | --- | --- |
| Stage 0 工程与基线 | WP-0A / WP-0B / WP-0C | 已完成 | [测试环境](../scenon/tests/README.md)、[原生与竞品基线](baselines/stage0_benchmark.md)、[统一 CLI](../scenon/cli.py) |
| Stage 1 首次交付 | WP-1A / WP-1B / WP-1S / WP-1C | 已完成 | [选区拆件与修补](../scenon/core/scene_export.py)、[可试玩工程](../scenon/templates/godot_scene/README.md)、[评分与叠加图交付](archive/tasks/WP-1S_handoff.md)、[交互选区](../scenon/core/selection_picker.py) |
| Stage 2 编辑迁移 | WP-2A / WP-2B / WP-2D / WP-2E | 已完成 | [15/15 跨拓扑基准](archive/tasks/WP-2A_handoff.md)、[修订发布](archive/tasks/WP-2B_handoff.md)、[玩法节点迁移](archive/tasks/WP-2D_handoff.md)、[TUM RGB-D 适配](../scenon/adapters/tum_rgbd.py) |
| Stage 3 多模态与编辑器生态 | WP-3A ~ WP-3E / WP-4A ~ WP-4C | 已完成 | [Godot EditorPlugin](../scenon/templates/godot_scene/addons/scenon/plugin.gd)、[Blender 桥接插件](../examples/blender_addon/scenon_bridge.py)、[Polycam 适配](../scenon/adapters/polycam.py)、[表面补全](../scenon/core/surface_completion.py)、[Texture Bake 2.0](../scenon/core/texture_bake.py) |
| Stage 4 纯 RGB 视频与闭环资产化 | WP-5A ~ WP-5D / WP-6A ~ WP-6C | 已完成 | [纯 RGB 视频接入](../scenon/adapters/video_ingest.py)（Depth Anything V2 CPU + `pycolmap`）、[跨模态基准报告](baselines/scenon_cross_modal_benchmark.md)、[资产升级与 RGB-D Verifier 2.0](../scenon/core/scene_upgrade.py)、[闭环资产化](../scenon/frontends/assetize.py) |
| Stage 5 PBR、动态物理与 Web 展示 | WP-7A / WP-7B / WP-11 / Web Demo | 已完成 | `--pbr-maps`（ORM + 法线贴图）、`RemoteTransform3D` 动态 `RigidBody3D`（`G`/`T`）、[接触 AO 重烘焙](../scenon/core/texture_bake.py)、[GitHub Pages 在线 WebGL2 Demo](demo/index.html)、`Scenon` 品牌与包更名、双仓隔离 |
| 模块整理 | WP-R1 / WP-R2 / 包模板化 | 已完成 | [核心与适配层拆分](archive/tasks/WP-R1_handoff.md)、[旧路径清理](archive/tasks/WP-R2_handoff.md)、Godot 模板入包、`scene_*` 泛化 |
| Stage 2 外部试验 | **WP-2C** | **待外测（P2）** | 3 位外部开发者 × 2 个陌生房间，两种流程交叉实测。[试验手册](trials/WP-2C_protocol.md) · [记录表](trials/WP-2C_scorecard.csv) |

历史环境基线为 21 项测试，现行全量回归已扩展至 **240+ 项**（含 AST 核心边界、跨模态重建、PBR/接触 AO、Blender 5.3 与 Godot 4.7.2 冷导入回归，GitHub Actions Python 3.12 / 3.13 双版本 CI 持续门禁）。

WP-2C 的验收以人工修复与返工时间减少 ≥ 30%、关键交互零静默误绑为门槛，并记录开发者是否主动导出第二版。技术回归与自动生成的修订仅用于试前校验。

---

## 4. Head Coach 协调规范（Multi-Session Codex 指挥协议）

为了防止多个 ChatGPT Codex session 并行工作时互相覆盖文件、破坏已有演示或偏离主线，**Antigravity（Head Coach）** 与 **Codex Sessions（Workers）** 按以下契约协作：

### 4.1 角色分工

- **Head Coach（本对话）负责**：
  1. 维护全局架构、接口契约（JSON Schema / CLI 参数 / Godot 场景节点命名）和本计划文档；
  2. 将每个 WP 拆解为 **单 Session 可在 15–45 分钟内闭环** 的原子任务卡（Codex Brief）；
  3. 控制文件写入隔离（同一时刻绝不让两个 Codex session 修改同一文件）；
  4. 在 Codex 完成后执行跨模块审查、跑全量测试与 Godot 集成验证，再决定合并或下发下一个任务。
- **Codex Session（执行者）负责**：
  1. 严格在任务卡划定的 **Owned Files** 内编码与修改；
  2. 只针对任务卡给定的 **Verification Commands** 自测并如实上报全部输出；
  3. 遇到契约需要变更或超出 Owned Files 的改动时，**停下来汇报给 Head Coach**，不擅自重构无关代码。

### 4.2 跨 Session 硬性不变量（Invariants）

所有 Codex session 的 Prompt 必须包含以下四条铁律：
1. **禁止触碰冻结模块**：已归档的实验保持冻结，当前可写范围以任务卡为准。
2. **禁止在代码里写死新场景坐标**：所有新功能必须通过 CLI 参数或 JSON 清单接收选区/路径，禁止再出现类似 `CORNERS = [...]` 的模块级硬编码。
3. **Godot 包自包含原则**：`examples/` 下的导出物不得引用 `../../outputs/` 或仓库外部硬编码路径，保证复制到任意路径都能 `godot --headless --import` 通过。
4. **原子输出与可复现验证**：所有新模块必须在 `scenon/tests/` 补对应单测；脚本退出码、哈希校验和 JSON 字段保持确定性。

## 5. 标准 Codex 任务卡模板（Head Coach 下发用）

每次让 Head Coach 生成给 ChatGPT Codex 的指令时，均采用如下结构，并在完成后把 Codex 的输出贴回本对话由 Head Coach 验收：

```markdown
### Task Card: <WP-ID> — <一句话任务目标>

**Context**:
- 当前项目主线：`3 -> 2 -> 1`（见 `docs/execution_plan.md`）。
- 相关参考文件（只读）：<列出 1-3 个核心文件>

**Owned Files (只能创建或修改以下文件)**:
- `<path/1>`
- `<path/2>`

**Do NOT Touch**:
- 禁止修改本卡未列出的文件。

**Requirements**:
1. <具体要求 1，写明输入输出格式/函数签名>
2. <具体要求 2，写明边界条件与错误处理>
3. <补齐或更新对应单元测试>

**Verification (交付前必须运行并贴出完整结果)**:
- `<exact test command 1>`
- `<exact smoke/godot command 2>`

**Handoff Format**:
完成后只汇报：1) 修改文件清单；2) 关键设计或契约字段；3) 上述验证命令的真实输出（含通过数/报错）；4) 遗留风险或阻塞。
```

---

## 6. 当前执行队列

- **P0（收口完成）**：合并并修复 Set-of-Mark 审计 / VLM Hero 发现 / 多视角外源对齐与壳体修补增强；补齐 `LICENSE`、`pyproject.toml` 元数据与本执行计划。
- **P1（下一步重点）**：
  1. 补一条零外部数据的 60 秒本地体验命令（`python -m scenon demo`）。
  2. 使用真实手机手持拍摄的 `.mp4` 端到端实测 `ingest-video -> freeze -> export --pbr-maps -> open`，打磨真实拍摄边界并沉淀示范案例。
  3. 跑通完整 `audit -> plan -> assetize --rebake-ao -> render-qa` 真实房间对比样板。
- **P2（外部验证）**：按[外部试验手册](trials/WP-2C_protocol.md)开展 WP-2C 外部开发者对照试验，收集返工耗时与 UX 反馈。
- **P3（对外发布）**：确认 P1 体验达标后，对外发布 `v0.1.0` Release 与 PyPI 包（`pip install scenon`），并完善公开仓库主页元信息。
