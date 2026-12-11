# v11 预注册：全景无人机标注质检消融实验（PVR + CTM + GTS + 局部透视重投影）

- 日期：2026-12-11
- 基准数据集：`kkk2026/PanoUAV-AntiUAV-V1`（Apache 2.0，1920×960 ERP 全景图，每 50 帧人工关键帧 + OSTrack-384 + Kalman RTS 自动传播）

## 1. 研究假设

1. **H1（PVR + CTM + GTS 降低高风险片段漏检与误判）**：相比仅看当前帧的 `baseline`（Clean + Boxed），加入人工关键帧 **PVR**、固定窗口 2×2 历史 **CTM** 及 **GTS** 连续性推理链后，VLM 在 `review_segments.csv` 低 `next_anchor_iou` / 低跟踪分数片段中的漂移与误检召回率提升，同时在 `manual_clean` 正常帧上的误报率不上升。
2. **H2（空帧幻觉抑制）**：面对 `shapes: []` 空标注帧，结合 PVR 与 CTM 固定窗口连续轨迹可区分“目标真实飞离（`true_empty`）”与“算法漏标（`missed_target`）”，减少单帧盲猜导致的幻觉误报。
3. **H3（局部透视重投影消除高仰角/接缝畸变）**：当目标处于高仰角（`|elevation| >= 30°`）或跨 `±180°` 接缝时，环绕拼接 + 切平面重投影使候选框边沿判断更稳定。

## 2. 样本分层与盲审隔离协议

- **分层来源**：
  1. `review_segment`：命中 `metadata/review_segments.csv`（优先 `next_anchor_iou < 0.3` 或低 `score`）的自动传播帧；
  2. `empty_frame`：`shapes: []` 空帧；
  3. `seam_or_high_elev`：`bbox_wraparound=true`、靠近 `x=0/W` 边缘或 `|elevation| >= 30°` 的帧；
  4. `manual_clean`：非首帧人工关键帧（与 PVR 首帧锚点独立），作为合格帧对照。
- **严格隔离**：导出的 `results/queue/blind_queue_*.json` 仅包含 `sample_id`、`image_path`、`candidate_mode`（`boxed` / `empty`）与 `prompt_path`，绝不泄露 `is_manual`、`tracker_score`、`next_anchor_iou`、`review_segments` 或 GTS 规则告警标志。
- **配对盲跑**：先独立完成乱序 `baseline` 队列，再独立完成乱序 `pvr_ctm_gts` 队列，最后由 `03_evaluate_and_report.py` 合并计算分歧与分层检出率。

## 3. 局限声明

- `review_segments.csv` 代表跟踪算法自估风险线索（`mean_score`、`min_score`、`next_anchor_iou`），并非逐帧人工金标准真值；对分歧帧的最终定性仍需人工抽查复核。
- 若轻量测试序列中无高仰角或空帧样本，需从 `manifest.json` 进一步按需抽取对应序列补齐分层。
