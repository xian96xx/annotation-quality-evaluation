# v7_sam_refine：大模型认实例 + SAM 2.1 贴像素边界

本模块独立于 v1–v6：不修改它们的文件，只读复用 v5 的 `aqe_pipeline` 和 v6 的留出集与作答。

**结论**：规则 E1 已在全新的 COCO 留出集上通过预注册确认（+0.027 IoU，CI [+0.011, +0.044]）。做法是：R1 判 refine 的框交给 SAM 2.1 贴边，判 keep 的框保持不动，R2 不再需要。在**无人机**上（DUT Anti-UAV，验证与 test 两个划分，各 30 个精修框），E1 两次单独检验都差一点没过线（+0.023 / +0.019），合并 60 框描述为 +0.021，CI [+0.005, +0.038]。针对「框要包含桨盘」的口径试了 4 种后处理，选出的 X4（提示框放大 10%）在全新数据上没有得到确认，与 E1 几乎相同，因此没有接入 v5。只用 SAM、不用大模型，效果比输入粗框还差。

**第五轮（超小无人机 + 视频前后帧）**：把局部放大后再给 SAM、取前后帧尺寸中位数，都没有效果。在有人工关键帧的视频里，用前后人工关键帧校准 SAM 框（规则 A1）在 DUT tracking 的 8 段全新视频上得到确认：相对 E1 **+0.119 IoU，CI [+0.069, +0.168]**。增益主要来自对齐标注员的框口径，不是像素更准。A1 已作为 v5 的 `--sam-keyframe-calib` 接入，默认关闭。

详见 [REPORT.md](REPORT.md)，预注册内容见 [PLAN.md](PLAN.md)。

| 目录 | 内容 |
|---|---|
| `env/setup_sam_env.py` | 在仓库外建独立环境（CPU 或 `--torch-index cu128` 的 GPU 版）。固定 sam2 提交，下载权重时支持断点续传并校验 SHA-256 |
| `sam_refine/` | `runner.py`（SAM 框提示推理，需要 torch；含第五轮的局部窗口推理）、`postprocess.py`（预注册的连通域过滤和守卫，只需 numpy/OpenCV）、`zoom.py`（第五轮放大窗口几何）、`temporal.py`（第五轮关键帧偏差、尺寸中位数、插值） |
| `scripts/` | `01_run_sam.py`（在 SAM 环境中运行，不读 GT；可加多掩码和放大提示）、`02_eval.py`（COCO 预注册评测）、`03_prepare_drone_set.py`（DUT 无人机集：`--name drone` / `drone2`）、`04_eval_drone.py`（第三轮评测与失败案例叠加图）、`05_explore_rules.py`（第四轮规则探索与冻结）、`06_confirm_rule.py`（第四轮确认）、`07_pooled_drone.py`（两集合并描述）；第五轮：`08_scan_dut_tracking.py`（tracking 元数据）、`09_diag_tiny.py`（超小目标诊断）、`10_prepare_track_set.py`（视频划分与中心帧）、`11_run_track_sam.py`（中心帧、关键帧、前后帧的 SAM）、`12_eval_track.py`（探索冻结 / 确认）、`13_v5_a1_check.py`（v5 集成一致性） |
| `results/` | 评测报告、逐框 CSV、原始 SAM 输出框 |

生产用法是在 v5 中加上 `--sam-env <环境目录> --sam-device cuda`，见 [`../v5_prod_pipeline/README.md`](../v5_prod_pipeline/README.md)。

```powershell
python -m unittest discover -s v7_sam_refine/tests -v      # 基础环境：10 项通过，SAM 冒烟测试跳过
$env:AQE_SAM2_CHECKPOINT = "..\_envs\sam2-cpu\checkpoints\sam2.1_hiera_tiny.pt"
..\_envs\sam2-cpu\Scripts\python.exe -m unittest discover -s v7_sam_refine/tests -v   # 含真实 SAM 冒烟测试
```
