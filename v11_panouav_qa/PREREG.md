# v11 预注册：全景无人机真实漂移基准（SAM 3 + 本地 Gemma 4 + PVR/CTM/GTS 消融）

- 日期：2026-12-11（在生成 `bench40` 样本及运行任何模型/人工标注前冻结）
- 基准数据集：`kkk2026/PanoUAV-AntiUAV-V1`（Apache 2.0，1920×960 ERP 全景图，每 50 帧人工关键帧 + OSTrack-384 + Kalman RTS 自动传播）

## 1. 样本构成与真值协议（40 帧跨多序列分层集）

从 ≥ 8 条不同实拍全景序列中通过 HTTP Range 按需抽取 **40 帧**：
1. `review_segment`（目标 15 帧）：命中 `metadata/review_segments.csv`（`next_anchor_iou < 0.3` 或低 `score`）的自动传播高风险帧；
2. `manual_clean`（目标 10 帧）：非首帧人工关键帧（`frame >= 51`，保证与 PVR 首帧锚点独立），作为正常好框对照；
3. `empty_frame`（目标 8 帧）：真实 `shapes: []` 空标注帧（通过扫描 ZIP Central Directory 定向抽取）；
4. `seam_or_high_elev`（目标 7 帧）：`bbox_wraparound=true` 跨 `±180°` 接缝帧或 `|elevation| >= 30°` 高仰角帧。

若某稀有分层在扫描窗口内不足目标配额，则取实际扫描到的全部合格样本，并用 `review_segment` / `manual_clean` 补足 40 帧并如实报告构成。

**金标准真值（`human_gt.json`）**：
- 通过本地盲审复核台（`07_human_gt_workbench.py`）由人工对全部 40 帧独立定性：
  - 有框帧：`good_box`（有效）、`bad_box`（漂移/切边/过宽/背景误检，无效）、`unrecognizable`；
  - 空帧：`true_empty`（有效）、`missed_target`（漏标，无效）、`unrecognizable`。
- 复核界面严格隐藏所有分层标签、`review_segments`、SAM 3 输出与 VLM 判定。

## 2. 评测组别与级联策略（在读取 `human_gt.json` 前完成盲跑）

1. **Arm A（`v5 --geometry sam3` 摸底）**：`facebook/sam3`（文本提示 `"drone"`）+ `v10` 冻结分流规则（`TAU=0.5, T_KEEP=0.85, T_LOW=0.30, AMBIG_IOU=0.3`）跑全图 `1920×960`（另附局部裁剪对照诊断尺度敏感性）。
2. **Arm B（纯本地小 VLM 闭环）**：本机 Ollama `gemma4:12b-it-q4_K_M`（`think=false`）分别跑 `baseline`（单帧双栏）与 `pvr_ctm_gts`（五区复合图），验证“去除坐标回归、仅做跨帧视觉对比与轨迹连续性判别”时本地小模型能否可用。
3. **Arm C（强模型上限参考）**：当前多模态客户端以 `local_client` 盲审 `baseline` 与 `pvr_ctm_gts`。
4. **Cascade（`SAM 3 → PVR+CTM+GTS` 级联分流）**：将 Arm A 自动通过（`KEEP`/`REPLACE`）的框再送入 `PVR+CTM+GTS` 质检，若判 `is_valid=false` 则转交人工，目标是在总送审率 `≤ 35%` 内把自动通过坏框率压低至 `≤ 5%`。

## 3. 预注册判定标准

- **判定 1（方法有效性：`pvr_ctm_gts` vs `baseline`）**：在人工确认的缺陷帧（`bad_box + missed_target`）上，`pvr_ctm_gts` 召回率高于 `baseline`（同时报告精确双侧 McNemar 检验 p 值），且在有效帧（`good_box + true_empty`）上的误报率 `≤ 15%`。
- **判定 2（本地 `gemma4:12b` 可用性）**：`gemma4:12b` 在 `pvr_ctm_gts` 下二分类准确率 `≥ 75%`，且高于同模型 `baseline`。
- **判定 3（级联收益）**：`SAM 3 → PVR+CTM+GTS` 级联的自动通过坏框率低于单独 `v5 --geometry sam3`。

## 4. 事先声明的局限

- 本基准针对全景无人机单类别（`drone`），不能代替 COCO/VisDrone 的多类别拥挤场景评测。
- 当单帧在夜间极端暗光下连人眼都无法辨认（`unrecognizable`）时，准确率分母会将其剔除并单独报告数量。
