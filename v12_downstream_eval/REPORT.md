# v12 报告：下游 YOLO11s 端到端收益（DUT Anti-UAV，Track A）

> 本文件由 `scripts/03_train_and_eval_downstream.py` 生成；预注册见 [PREREG.md](PREREG.md)。

- 训练集 1000 张（70% 合成缺陷），验证 200 张、测试 400 张均为人工真值，三组只差训练标签。
- 超参（三组相同）：`{"imgsz": 640, "epochs": 50, "batch": 32, "seed": 42, "deterministic": true, "patience": 50, "device": 0}`；Ultralytics 8.4.234，torch 2.11.0+cu128，GPU NVIDIA GeForce RTX 5060 Ti。
- 清洗：v5 `qwen_native`（T = 0.8），训练标签均值 IoU 0.6836 → 0.8326；保好框 223/300，缺陷修到 ≥0.75 516/700。

## 1. 测试集指标（Ultralytics val，split=test）

| 组 | 权重 | mAP50 | mAP50-95 | mAP75 | Precision | Recall | Gap Recovery（mAP50-95） |
|---|---|---:|---:|---:|---:|---:|---:|
| dirty | best | 0.8919 | 0.5218 | 0.5381 | 0.9255 | 0.8388 | — |
| dirty | last | 0.8919 | 0.5218 | 0.5381 | 0.9255 | 0.8388 | — |
| qwen4_cleaned | best | 0.9415 | 0.6875 | 0.7867 | 0.9608 | 0.8925 | 92.9% |
| qwen4_cleaned | last | 0.9415 | 0.6875 | 0.7867 | 0.9608 | 0.8925 | 94.4% |
| clean_oracle | best | 0.9603 | 0.7001 | 0.8302 | 0.9519 | 0.9275 | — |
| clean_oracle | last | 0.9563 | 0.6974 | 0.8098 | 0.9534 | 0.9175 | — |

Gap Recovery = (cleaned − dirty) / (oracle − dirty)。

## 2. 配对 bootstrap（按测试图重采样，自算 AP；不含训练随机性）

| 权重 | 对比 | 指标 | 差值 | 95% CI |
|---|---|---|---:|---|
| best | qwen4_cleaned − dirty | ap50 | +0.0552 | [+0.0319, +0.0797] |
| best | qwen4_cleaned − dirty | ap50_95 | +0.1703 | [+0.1430, +0.1930] |
| best | qwen4_cleaned − dirty | top1_iou | +0.0628 | [+0.0434, +0.0829] |
| best | clean_oracle − dirty | ap50 | +0.0688 | [+0.0458, +0.0933] |
| best | clean_oracle − dirty | ap50_95 | +0.1758 | [+0.1496, +0.1987] |
| best | clean_oracle − dirty | top1_iou | +0.0761 | [+0.0573, +0.0940] |
| best | clean_oracle − qwen4_cleaned | ap50 | +0.0136 | [-0.0001, +0.0265] |
| best | clean_oracle − qwen4_cleaned | ap50_95 | +0.0055 | [-0.0140, +0.0282] |
| best | clean_oracle − qwen4_cleaned | top1_iou | +0.0133 | [-0.0000, +0.0282] |
| last | qwen4_cleaned − dirty | ap50 | +0.0552 | [+0.0319, +0.0797] |
| last | qwen4_cleaned − dirty | ap50_95 | +0.1703 | [+0.1430, +0.1930] |
| last | qwen4_cleaned − dirty | top1_iou | +0.0628 | [+0.0434, +0.0829] |
| last | clean_oracle − dirty | ap50 | +0.0674 | [+0.0449, +0.0916] |
| last | clean_oracle − dirty | ap50_95 | +0.1756 | [+0.1491, +0.1994] |
| last | clean_oracle − dirty | top1_iou | +0.0796 | [+0.0633, +0.0952] |
| last | clean_oracle − qwen4_cleaned | ap50 | +0.0122 | [-0.0015, +0.0260] |
| last | clean_oracle − qwen4_cleaned | ap50_95 | +0.0054 | [-0.0140, +0.0282] |
| last | clean_oracle − qwen4_cleaned | top1_iou | +0.0168 | [+0.0028, +0.0316] |

## 3. 预注册判定（best.pt）

- H1 清洗有下游收益（cleaned − dirty 的 AP50-95 配对 CI 下界 > 0）：[+0.1430, +0.1930] → **PASS**
- H2 Gap Recovery（Ultralytics mAP50-95）≥ 50%：92.9% → **PASS**

## 4. 局限

- 每组只训一次（seed 42）；bootstrap 只反映测试集抽样，不反映训练随机性。
- 缺陷是合成的（v4 `inject_defect`），真实标注错误的分布可能不同；只有单类、单目标的 DUT 图像。
- 自算 AP（单目标、全点插值）与 Ultralytics 的 mAP 定义不完全相同，只用于配对区间。
