# v7 第三轮：无人机外部验证（DUT Anti-UAV，30 个粗框精修 + 6 个零框；CPU 结果为准）

R1 判 refine 26 框、keep 4 框。

| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |
|---|---:|---:|---:|
| 输入缺陷粗框 | 0.6323 | 6/30 | 8/30 |
| M0 R1 | 0.8365 | 9/30 | 23/30 |
| S0 SAM(R1) 守卫（全部） | 0.8568 | 16/30 | 24/30 |
| **E1** | 0.8596 | 16/30 | 24/30 |
| SI SAM(输入框)，不用 VLM | 0.6434 | 5/30 | 11/30 |

| 对比 | 均值差 | 95% CI | 变好/变差/不变 |
|---|---:|---|---:|
| E1 − M0 | +0.0230 | [-0.0016, +0.0451] | 18/7/5 |
| S0 − M0 | +0.0202 | [-0.0053, +0.0431] | 19/9/2 |
| SI − M0 | -0.1932 | [-0.2571, -0.1283] | 4/24/2 |

**预注册主判定（E1−M0 ≥ +0.01 且 CI 下界 > 0）**：+0.0230，下界 -0.0016 → **不满足：未证实 E1 在无人机上有提升**

**次要·非劣判定（CI 下界 > −0.02）**：下界 -0.0016 → 满足：E1 不伤害无人机框

### 分组

| 分组 | n | 输入 | M0 | E1 | SI |
|---|---:|---:|---:|---:|---:|
| R1=keep | 4 | 0.858 | 0.858 | 0.858 | 0.837 |
| R1=refine | 26 | 0.598 | 0.833 | 0.860 | 0.614 |
| 尺寸=large | 4 | 0.670 | 0.874 | 0.889 | 0.662 |
| 尺寸=medium | 8 | 0.641 | 0.847 | 0.877 | 0.645 |
| 尺寸=small | 8 | 0.606 | 0.889 | 0.910 | 0.640 |
| 尺寸=tiny | 10 | 0.631 | 0.771 | 0.793 | 0.637 |
| 缺陷=clean_gt | 6 | 1.000 | 0.913 | 0.922 | 0.916 |
| 缺陷=clipped_edge | 9 | 0.655 | 0.833 | 0.887 | 0.731 |
| 缺陷=loose_box | 9 | 0.434 | 0.783 | 0.811 | 0.450 |
| 缺陷=offset_drift | 6 | 0.529 | 0.845 | 0.827 | 0.529 |

### 零框（6 个单机图片，描述）

| 图片 | 尺寸 | S1 粗框 | R1 | E1 |
|---|---|---:|---:|---:|
| DUT_00539.jpg | small | 0.391 | 0.850 | 0.936 |
| DUT_00578.jpg | small | 0.405 | 0.908 | 0.746 |
| DUT_01039.jpg | tiny | 0.158 | 0.764 | 0.764 |
| DUT_01502.jpg | medium | 0.574 | 0.838 | 0.750 |
| DUT_01671.jpg | tiny | 0.177 | 0.881 | 0.858 |
| DUT_02133.jpg | medium | 0.547 | 0.874 | 0.950 |
| 均值 | | 0.375 | 0.852 | 0.834 |

### 一致度检查（最终框按 E1，含零框）

- A ≥ 0.85 自动通过：23/36 框，均值 IoU 0.8709，最低 0.4323，IoU<0.75 共 4 个
- A < 0.85 进人工：13/36 框，均值 IoU 0.8279，最低 0.6803，IoU<0.75 共 3 个

### 运行与一致性

- CPU（torch 2.15.0+cpu）：36 张图 / 72 个提示框共 56.84 s，每图编码中位数 1460.0 ms
- GPU（NVIDIA GeForce RTX 4060 Laptop GPU，torch 2.11.0+cu128）：36 张图 / 72 个提示框共 5.55 s，每图编码中位数 82.3 ms；与 CPU 比较 72 个框，72 个完全相同，坐标最大差 0.0 px
- v5 集成运行（`--sam-env`，GPU）与本脚本 E1 结果比较：36 个框，36 个完全相同，坐标最大差 0.0 px

### v5 完整分流（集成运行，所有无 GT 信号，抽检关闭）对照 GT（bad = IoU<0.75）

- 自动通过：12/36 框，均值 IoU 0.9193，最低 0.5773，bad 1 个：DUT_01374.jpg(0.58)
- 进人工：24/36 框，均值 IoU 0.8234，最低 0.4323，bad 6 个：DUT_00578.jpg(0.75), DUT_00979.jpg(0.74), DUT_01338.jpg(0.72), DUT_01425.jpg(0.68), DUT_02023.jpg(0.74), DUT_02055.jpg(0.43)
- 触发原因计数：{'sam_disagree': 13, 'tiny_target': 12, 'low_confidence': 5, 'large_change': 1}

### 逐框（精修）

| 图片 | 尺寸 | 缺陷 | R1 | 置信 | 输入 | M0 | E1 | SI | A |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| DUT_00401.jpg | large | clipped_edge | refine | high | 0.786 | 0.885 | 0.959 | 0.807 | 0.887 |
| DUT_00403.jpg | large | loose_box | refine | high | 0.461 | 0.918 | 0.977 | 0.461 | 0.907 |
| DUT_00404.jpg | large | clean_gt | refine | medium | 1.000 | 0.954 | 0.941 | 0.943 | 0.986 |
| DUT_00442.jpg | medium | offset_drift | refine | high | 0.508 | 0.903 | 0.994 | 0.508 | 0.898 |
| DUT_00450.jpg | small | offset_drift | refine | high | 0.506 | 0.914 | 0.928 | 0.506 | 0.894 |
| DUT_00452.jpg | medium | clean_gt | keep | high | 1.000 | 1.000 | 1.000 | 0.961 | 0.961 |
| DUT_00470.jpg | small | clipped_edge | refine | medium | 0.482 | 0.769 | 0.898 | 0.592 | 0.834 |
| DUT_00553.jpg | medium | clipped_edge | refine | high | 0.618 | 0.951 | 0.930 | 0.851 | 0.942 |
| DUT_00562.jpg | small | clipped_edge | refine | medium | 0.731 | 0.888 | 0.935 | 0.811 | 0.848 |
| DUT_00731.jpg | tiny | clean_gt | refine | medium | 1.000 | 0.672 | 0.764 | 0.806 | 0.744 |
| DUT_00768.jpg | tiny | clipped_edge | refine | medium | 0.637 | 0.867 | 0.888 | 0.637 | 0.956 |
| DUT_00775.jpg | tiny | loose_box | refine | medium | 0.480 | 0.742 | 0.778 | 0.480 | 0.915 |
| DUT_00883.jpg | tiny | loose_box | refine | medium | 0.426 | 0.785 | 0.840 | 0.556 | 0.874 |
| DUT_00979.jpg | tiny | clipped_edge | refine | medium | 0.564 | 0.701 | 0.740 | 0.564 | 0.855 |
| DUT_00997.jpg | small | loose_box | refine | medium | 0.432 | 0.898 | 0.924 | 0.432 | 0.880 |
| DUT_01092.jpg | medium | loose_box | refine | high | 0.421 | 0.816 | 0.924 | 0.421 | 0.855 |
| DUT_01285.jpg | small | clean_gt | keep | low | 1.000 | 1.000 | 1.000 | 0.932 | 0.932 |
| DUT_01338.jpg | small | offset_drift | refine | medium | 0.499 | 0.886 | 0.718 | 0.499 | 0.707 |
| DUT_01374.jpg | medium | offset_drift | refine | medium | 0.542 | 0.575 | 0.577 | 0.542 | 0.925 |
| DUT_01425.jpg | large | loose_box | refine | medium | 0.435 | 0.741 | 0.680 | 0.435 | 0.771 |
| DUT_01451.jpg | small | loose_box | refine | high | 0.428 | 0.867 | 0.939 | 0.428 | 0.844 |
| DUT_01478.jpg | tiny | offset_drift | refine | medium | 0.574 | 0.877 | 0.927 | 0.574 | 0.866 |
| DUT_01527.jpg | small | clipped_edge | refine | high | 0.767 | 0.892 | 0.941 | 0.919 | 0.879 |
| DUT_01985.jpg | tiny | clean_gt | keep | medium | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| DUT_01995.jpg | tiny | offset_drift | refine | medium | 0.547 | 0.916 | 0.821 | 0.547 | 0.895 |
| DUT_02023.jpg | tiny | clipped_edge | refine | low | 0.655 | 0.717 | 0.743 | 0.753 | 0.871 |
| DUT_02033.jpg | medium | clean_gt | refine | low | 1.000 | 0.852 | 0.829 | 0.853 | 0.856 |
| DUT_02035.jpg | medium | loose_box | refine | medium | 0.387 | 0.846 | 0.808 | 0.387 | 0.741 |
| DUT_02037.jpg | medium | clipped_edge | refine | low | 0.650 | 0.832 | 0.951 | 0.641 | 0.791 |
| DUT_02055.jpg | tiny | loose_box | keep | low | 0.432 | 0.432 | 0.432 | 0.454 | 0.859 |
