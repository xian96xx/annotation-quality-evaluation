# 本地模型 vs Claude：单图原生 0–1000 定位（qwen4-35b-a3b_think-off_native）

在相同的 98 道 `v8_local_vlm` 非超小 refine 题上，去掉左右拼图与 0–100 标尺，改用单张 512×512 裁剪图（保留 1px 红虚线粗框）+ Qwen 原生 0–1000 `bbox_2d` 定位。

## 1. 主判定（n = 98）

| 方法 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |
|---|---:|---:|---:|
| INPUT（合成缺陷粗框） | 0.6345 | 15/98 | 31/98 |
| Claude R1（标尺协议） | 0.8560 | 37/98 | 85/98 |
| 本地 R1（qwen4-35b-a3b_think-off_native） | 0.8692 | 53/98 | 83/98 |

| 配对差 | 均值 | 95% CI（按题 bootstrap） | 变好/变差/不变 |
|---|---:|---|---:|
| **本地 R1 − Claude R1（主判定）** | +0.0132 | [-0.0097, +0.0371] | 52/40/6 |
| 本地 R1 − INPUT | +0.2347 | [+0.1920, +0.2749] | 79/17/2 |
| Claude R1 − INPUT | +0.2215 | [+0.1848, +0.2556] | 75/6/17 |

- 预注册判定一（能否替代 Claude，margin −0.03）：CI 下界 -0.0097 → **PASS**。
- 预注册判定二（是否显著优于 INPUT）：CI 下界 +0.1920 → **PASS（有用）**。

## 2. 动作判断与护栏

| 作答 | 判断正确 | 好框误判 refine | 坏框漏判 keep | 好框被改坏（R1 IoU < 0.90） | 回退（解析失败/非法框） |
|---|---:|---:|---:|---:|---:|
| Claude R1 | 88/98 | 4/15 | 6/83 | 3/15 | - |
| qwen4-35b-a3b_think-off_native | 83/98 | 14/15 | 1/83 | 7/15 | 0/98 |

置信度分布：high 98

## 3. 分组均值 IoU

| 分组 | n | INPUT | Claude R1 | 本地 R1 |
|---|---:|---:|---:|---:|
| 缺陷=clean_gt | 15 | 1.000 | 0.961 | 0.890 |
| 缺陷=clipped_edge | 33 | 0.702 | 0.863 | 0.877 |
| 缺陷=loose_box | 26 | 0.453 | 0.836 | 0.867 |
| 缺陷=offset_drift | 24 | 0.510 | 0.803 | 0.848 |
| 集=drone | 20 | 0.633 | 0.869 | 0.858 |
| 集=drone2 | 20 | 0.657 | 0.912 | 0.877 |
| 集=heldout | 20 | 0.625 | 0.840 | 0.882 |
| 集=heldout2 | 13 | 0.662 | 0.862 | 0.871 |
| 集=heldout3 | 25 | 0.612 | 0.810 | 0.861 |
| 领域=coco | 58 | 0.628 | 0.832 | 0.870 |
| 领域=drone | 40 | 0.645 | 0.891 | 0.867 |

## 4. 坐标回归（折算到 0–100 裁切坐标系）

| 作答 | n | 中心 x 斜率 / 截距 / 平均误差 | 中心 y 斜率 / 截距 / 平均误差 | 宽度 斜率 / 平均误差 | 高度 斜率 / 平均误差 |
|---|---:|---|---|---|---|
| qwen4-35b-a3b_think-off_native | 96 | 0.95 / +2.4 / 1.4 | 0.94 / +3.0 / 1.2 | 0.92 / 4.0 | 1.01 / 2.5 |

## 5. 速度与思考开销

- 每题耗时：均值 1.12 s，中位数 1.11 s，总耗时 109.6 s（n = 98）
- 思考 token：均值 0，中位数 0

## 6. 与 Claude R1 差距最大的 10 题

| 集 | 图 | 缺陷 | INPUT | Claude R1 | 本地 R1 | 动作/置信度 | 理由 |
|---|---|---|---:|---:|---:|---|---|
| drone2 | DUT_00524.jpg | clipped_edge | 0.636 | 0.841 | 0.515 | refine/high | The original box is too loose and misaligned. It includes e… |
| drone | DUT_01338.jpg | offset_drift | 0.499 | 0.886 | 0.588 | refine/high | The original box is too tight and clips the outer edges of … |
| heldout2 | 000000038118.jpg | offset_drift | 0.538 | 0.826 | 0.582 | refine/high | The current box is too tight and cuts off the skier's head/… |
| heldout3 | 000000023034.jpg | clean_gt | 1.000 | 1.000 | 0.809 | refine/high | The original box was too wide, including significant backgr… |
| drone | DUT_02035.jpg | loose_box | 0.387 | 0.846 | 0.660 | refine/high | The original bounding box is too loose, containing signific… |
| drone | DUT_02037.jpg | clipped_edge | 0.650 | 0.832 | 0.650 | keep/high | The red dashed box tightly encloses the visible drone objec… |
| drone | DUT_02033.jpg | clean_gt | 1.000 | 0.852 | 0.685 | refine/high | The original box is too wide, including significant backgro… |
| drone2 | DUT_01229.jpg | clean_gt | 1.000 | 1.000 | 0.867 | refine/high | The original box has excessive padding on the left, right, … |
| drone2 | DUT_01380.jpg | clean_gt | 1.000 | 1.000 | 0.874 | refine/high | The original box has significant loose margins on the right… |
| drone2 | DUT_00049.jpg | clipped_edge | 0.777 | 0.943 | 0.823 | refine/high | The current bounding box is too tight and clips the outer e… |
