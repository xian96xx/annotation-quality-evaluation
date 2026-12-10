# v5 COCO 演示集对 GT 评测（19 个框任务，bad 阈值 IoU<0.75）

| 指标 | 修前 | 修后 |
|---|---:|---:|
| 粗框精修 14 框均值 IoU | 0.6391 | 0.8917 |
| 其中注入缺陷 11 框均值 IoU | 0.5407 | 0.8622 |
| 粗框精修 IoU≥0.75 | 4/14 | 13/14 |
| 粗框精修 IoU≥0.85 | 3/14 | 11/14 |
| 零框 4 框：命中 / 均值 IoU（S1 粗框 → 终框） | 4/4 · 0.6343 | 0.875 |

## 按样本类型 / 缺陷类型

| 分组 | n | 修前均值 IoU | 修后均值 IoU | ΔIoU 为正 |
|---|---:|---:|---:|---:|
| case=normal | 10 | 0.6268 | 0.8835 | 7/10 |
| defect=loose_box | 4 | 0.5015 | 0.8809 | 4/4 |
| defect=clean_gt | 3 | 1.0 | 1.0 | 0/3 |
| defect=clipped_edge | 4 | 0.6223 | 0.7955 | 2/4 |
| defect=offset_drift | 3 | 0.484 | 0.9261 | 3/3 |
| case=tiny | 2 | 0.7109 | 0.9502 | 1/2 |
| case=crowded | 2 | 0.6285 | 0.8743 | 1/2 |

## GT-free 分流 vs GT（流水线运行时未见 GT）

| | 修后 good（IoU≥阈值） | 修后 bad |
|---|---:|---:|
| 信号分流进人工 | 5 | 1 |
| 随机抽检进人工 | 2 | 1 |
| 自动通过 | 9 | 0 |

R2 自检：18 个 VLM 框中 0 个被 R2 改动。
R1 后均值 IoU 0.8698 → R2 后 0.888（18 框）。

P0 无效几何：1/1 直接进入人工队列（未调用 VLM）。

人工队列合计 10/19 个框任务。

## 逐框明细

| 图片 | 类型 | 类别 | 缺陷 | 尺寸 | 修前 | 修后 | R1/R2 | 置信 | 分流原因 |
|---|---|---|---|---|---:|---:|---|---|---|
| 000000001000.jpg | normal | handbag | loose_box | 35-60px | 0.505 | 0.9162 | refine/skipped(sam) | medium/- | 自动通过 |
| 000000001503.jpg | normal | tv | clean_gt | 60-120px | 1.0 | 1.0 | keep/skipped(sam) | high/- | 自动通过 |
| 000000002157.jpg | normal | cake | loose_box | >=120px | 0.5846 | 0.8867 | refine/skipped(sam) | high/- | sam_disagree |
| 000000005060.jpg | zero_box | person | zero_box | >=120px | - | 0.988 | refine/skipped(sam) | high/- | 自动通过 |
| 000000015497.jpg | p0 | mouse | invalid_geometry | 60-120px | - | 0.0 | -/- | -/- | p0_invalid_geometry |
| 000000016249.jpg | normal | chair | loose_box | 35-60px | 0.4947 | 0.8203 | refine/skipped(sam) | low/- | low_confidence;sam_disagree |
| 000000018837.jpg | normal | person | clipped_edge | 35-60px | 0.5206 | 0.5206 | keep/skipped(sam) | low/- | tiny_target;low_confidence;sam_disagree |
| 000000020553.jpg | normal | dining table | offset_drift | 35-60px | 0.5204 | 0.8908 | refine/skipped(sam) | medium/- | 自动通过 |
| 000000021167.jpg | zero_box | wine glass | zero_box | 35-60px | - | 0.9446 | refine/skipped(sam) | high/- | audit_sample |
| 000000021839.jpg | tiny | traffic light | loose_box | <35px | 0.4218 | 0.9003 | refine/skipped(sam) | medium/- | tiny_target |
| 000000023937.jpg | crowded | cow | clipped_edge | 35-60px | 0.8046 | 0.7864 | refine/skipped(sam) | low/- | low_confidence;sam_disagree |
| 000000025096.jpg | normal | skateboard | clean_gt | >=120px | 1.0 | 1.0 | keep/skipped(sam) | medium/- | 自动通过 |
| 000000025393.jpg | tiny | person | clean_gt | <35px | 1.0 | 1.0 | keep/skipped(sam) | low/- | tiny_target;low_confidence;sam_disagree |
| 000000026465.jpg | zero_box | cell phone | zero_box | 60-120px | - | 0.9097 | refine/skipped(sam) | high/- | 自动通过 |
| 000000029596.jpg | normal | potted plant | clipped_edge | 35-60px | 0.5774 | 0.9634 | refine/skipped(sam) | medium/- | audit_sample |
| 000000032610.jpg | crowded | laptop | offset_drift | >=120px | 0.4524 | 0.9623 | refine/skipped(sam) | medium/- | 自动通过 |
| 000000032887.jpg | zero_box | backpack | zero_box | 60-120px | - | 0.6577 | refine/skipped(sam) | medium/- | audit_sample |
| 000000039785.jpg | normal | person | clipped_edge | 60-120px | 0.5867 | 0.9117 | refine/skipped(sam) | high/- | 自动通过 |
| 000000054605.jpg | normal | cake | offset_drift | >=120px | 0.4791 | 0.9253 | refine/skipped(sam) | medium/- | 自动通过 |
