# 本地模型 vs Claude：单图原生 0–1000 定位（qwen4-35b-a3b_think-high_native）

在相同的 98 道 `v8_local_vlm` 非超小 refine 题上，去掉左右拼图与 0–100 标尺，改用单张 512×512 裁剪图（保留 1px 红虚线粗框）+ Qwen 原生 0–1000 `bbox_2d` 定位。

## 1. 主判定（n = 98）

| 方法 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |
|---|---:|---:|---:|
| INPUT（合成缺陷粗框） | 0.6345 | 15/98 | 31/98 |
| Claude R1（标尺协议） | 0.8560 | 37/98 | 85/98 |
| 本地 R1（qwen4-35b-a3b_think-high_native） | 0.8529 | 38/98 | 80/98 |

| 配对差 | 均值 | 95% CI（按题 bootstrap） | 变好/变差/不变 |
|---|---:|---|---:|
| **本地 R1 − Claude R1（主判定）** | -0.0031 | [-0.0260, +0.0196] | 47/41/10 |
| 本地 R1 − INPUT | +0.2184 | [+0.1745, +0.2576] | 76/14/8 |
| Claude R1 − INPUT | +0.2215 | [+0.1848, +0.2556] | 75/6/17 |

- 预注册判定一（能否替代 Claude，margin −0.03）：CI 下界 -0.0260 → **PASS**。
- 预注册判定二（是否显著优于 INPUT）：CI 下界 +0.1745 → **PASS（有用）**。

## 2. 动作判断与护栏

| 作答 | 判断正确 | 好框误判 refine | 坏框漏判 keep | 好框被改坏（R1 IoU < 0.90） | 回退（解析失败/非法框） |
|---|---:|---:|---:|---:|---:|
| Claude R1 | 88/98 | 4/15 | 6/83 | 3/15 | - |
| qwen4-35b-a3b_think-high_native | 88/98 | 9/15 | 1/83 | 8/15 | 0/98 |

置信度分布：high 33, low 1, medium 64

## 3. 分组均值 IoU

| 分组 | n | INPUT | Claude R1 | 本地 R1 |
|---|---:|---:|---:|---:|
| 缺陷=clean_gt | 15 | 1.000 | 0.961 | 0.900 |
| 缺陷=clipped_edge | 33 | 0.702 | 0.863 | 0.847 |
| 缺陷=loose_box | 26 | 0.453 | 0.836 | 0.863 |
| 缺陷=offset_drift | 24 | 0.510 | 0.803 | 0.820 |
| 集=drone | 20 | 0.633 | 0.869 | 0.853 |
| 集=drone2 | 20 | 0.657 | 0.912 | 0.879 |
| 集=heldout | 20 | 0.625 | 0.840 | 0.816 |
| 集=heldout2 | 13 | 0.662 | 0.862 | 0.888 |
| 集=heldout3 | 25 | 0.612 | 0.810 | 0.843 |
| 领域=coco | 58 | 0.628 | 0.832 | 0.844 |
| 领域=drone | 40 | 0.645 | 0.891 | 0.866 |

## 4. 坐标回归（折算到 0–100 裁切坐标系）

| 作答 | n | 中心 x 斜率 / 截距 / 平均误差 | 中心 y 斜率 / 截距 / 平均误差 | 宽度 斜率 / 平均误差 | 高度 斜率 / 平均误差 |
|---|---:|---|---|---|---|
| qwen4-35b-a3b_think-high_native | 91 | 0.99 / -0.2 / 1.8 | 0.96 / +1.7 / 1.3 | 0.90 / 5.0 | 0.99 / 2.5 |

## 5. 速度与思考开销

- 每题耗时：均值 6.60 s，中位数 6.19 s，总耗时 646.9 s（n = 98）
- 思考 token：均值 956，中位数 921

## 6. 与 Claude R1 差距最大的 10 题

| 集 | 图 | 缺陷 | INPUT | Claude R1 | 本地 R1 | 动作/置信度 | 理由 |
|---|---|---|---:|---:|---:|---|---|
| heldout | 000000001584.jpg | clipped_edge | 0.754 | 0.754 | 0.327 | refine/medium | The candidate box extends rightward across the red window d… |
| heldout | 000000047571.jpg | offset_drift | 0.468 | 0.839 | 0.516 | refine/high | Current box has loose left margin (includes carriage/driver… |
| heldout3 | 000000023034.jpg | clean_gt | 1.000 | 1.000 | 0.742 | refine/medium | Candidate box has loose left margin (includes background le… |
| heldout | 000000054593.jpg | clipped_edge | 0.785 | 0.945 | 0.717 | refine/medium | The box clips the top of the umpire's helmet/mask and has a… |
| drone2 | DUT_00049.jpg | clipped_edge | 0.777 | 0.943 | 0.741 | refine/medium | Candidate box clips the outer propeller arms on both left a… |
| drone | DUT_02033.jpg | clean_gt | 1.000 | 0.852 | 0.679 | refine/medium | Candidate box has loose margins, especially on the right an… |
| drone2 | DUT_01380.jpg | clean_gt | 1.000 | 1.000 | 0.847 | refine/medium | Candidate box clips the top propeller tip and has loose mar… |
| drone | DUT_02037.jpg | clipped_edge | 0.650 | 0.832 | 0.691 | refine/medium | Candidate box top is loose above the dark body, while the r… |
| drone | DUT_00997.jpg | loose_box | 0.432 | 0.898 | 0.765 | refine/medium | The red dashed box is much larger than the actual drone; th… |
| heldout | 000000025424.jpg | clean_gt | 1.000 | 1.000 | 0.873 | refine/medium | Candidate box has a loose left margin extending into backgr… |
