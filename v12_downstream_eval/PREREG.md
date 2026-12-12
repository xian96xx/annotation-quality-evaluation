# v12 预注册：下游 YOLO11s 端到端收益（Track A，DUT Anti-UAV）

- 日期：2026-12-12。写于下载数据、清洗和训练之前；数据划分、超参和判定规则在这里冻结。
- 问题：前面几版（v4–v11）都在测框和真值的 IoU。这一版问的是：用 v5 `qwen_native` 流水线清洗脏标注，能不能让下游检测器在测试集上变好？变好多少？

## 数据（`scripts/01_prepare_dut_track_a.py`）

- **来源**：Hugging Face `aegean-ai/dut-anti-uav`，config 为 `detection`，用 parquet 文件。
- **抽样**：train 1000 张、val 200 张、test 400 张，分别取自对应的官方 split。
- **筛选**：
  - 只要单目标图像；
  - 目标短边 ≥ 25 px，长边 ≤ 0.85 × min(w, h)；
  - 目标离图像四边都 ≥ 3 px。
- **随机种子**：20261212。
- **互斥**：三份 split 的 `image_id` 两两不重复，由脚本断言。
- **缺陷注入**：只对 train 注入，用 v4 的 `inject_defect`。
  - 共 1000 张：loose_box 250、clipped_edge 250、offset_drift 200、clean_gt 300。
  - 也就是 70% 是坏框。
  - val 和 test 保持人工真值。

## 三组对照（`scripts/03_train_and_eval_downstream.py`）

| 组 | 训练标签 | val / test 标签 |
|---|---|---|
| `dirty` | 注入缺陷后的标签 | 人工真值 |
| `qwen4_cleaned` | v5 `qwen_native` 清洗后的标签（`scripts/02_clean_with_qwen4.py`：Basalt Qwen4，`reasoning_effort=none`，T = 0.80 保好框护栏） | 人工真值 |
| `clean_oracle` | 人工真值 | 人工真值 |

**超参**：三组完全相同。
- `yolo11s.pt`，imgsz 640，epochs 50，batch 32，seed 42，`deterministic=True`，patience 50，device 0。
- 显存不够时，三组一起改用 batch 16，并在报告里注明。

**标签隔离**：
- 每组都有独立的 `images/` 和 `labels/` 目录，图像用硬链接。
- 训练前用 Ultralytics 自己的 `img2label_paths` 逐张核对，确认每组读到的是自己的标签。

## 指标

在 400 张 test 上，对 `best.pt` 和 `last.pt` 分别计算：
- Ultralytics 的 mAP50、mAP50-95、mAP75、Precision、Recall；
- Gap Recovery = (cleaned − dirty) / (oracle − dirty)，按 mAP50-95 计算；
- 配对 bootstrap 95% CI：1000 次，按测试图重采样，三组用同一组抽样。AP 由逐图预测自行计算（conf ≥ 0.001，每图最多 10 个框）。

## 判定（以 best.pt 为准）

- **H1 清洗有下游收益**：`qwen4_cleaned − dirty` 的 AP50-95 配对 CI 下界 > 0。
- **H2 收回大半差距**：Gap Recovery（Ultralytics mAP50-95）≥ 50%。

无论通过与否，所有数字都写进 `REPORT.md`。`last.pt` 的结果作为对照，不参与判定。

## 局限（事先说明）

- 每组只训练一次，bootstrap 只反映测试集抽样，反映不了训练过程的随机性。
- 缺陷是合成的，真实标注错误的分布可能不同。
- 只有单类、单目标的 DUT 图像，结论不能外推到拥挤场景或其它类别。
