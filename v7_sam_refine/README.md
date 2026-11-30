# v7_sam_refine：大模型认实例 + SAM 2.1 贴像素边界

本模块独立于 v1–v6：不修改它们的文件，只读复用 v5 的 `aqe_pipeline` 和 v6 的留出集与作答。

**结论**：规则 E1 已在全新的 COCO 留出集上通过预注册确认（+0.027 IoU，CI [+0.011, +0.044]）。做法是：R1 判 refine 的框交给 SAM 2.1 贴边，判 keep 的框保持不动，R2 不再需要。在**无人机**外部验证（DUT Anti-UAV，30 个精修框）上，点估计 +0.023 方向一致，但 CI [−0.002, +0.045] 没过线；非劣判定通过。主要失败模式是 SAM 漏掉细而淡的桨叶和桨盘。只用 SAM、不用大模型，效果比输入粗框还差。详见 [REPORT.md](REPORT.md)，预注册内容见 [PLAN.md](PLAN.md)。

| 目录 | 内容 |
|---|---|
| `env/setup_sam_env.py` | 在仓库外建独立环境（CPU 或 `--torch-index cu128` 的 GPU 版）。固定 sam2 提交，下载权重时支持断点续传并校验 SHA-256 |
| `sam_refine/` | `runner.py`（SAM 框提示推理，需要 torch）、`postprocess.py`（预注册的连通域过滤和守卫，只需 numpy/OpenCV） |
| `scripts/` | `01_run_sam.py`（在 SAM 环境中运行，不读 GT）、`02_eval.py`（COCO 预注册评测）、`03_prepare_drone_set.py`（DUT 无人机验证集）、`04_eval_drone.py`（无人机预注册评测与失败案例叠加图） |
| `results/` | 评测报告、逐框 CSV、原始 SAM 输出框 |

生产用法是在 v5 中加上 `--sam-env <环境目录> --sam-device cuda`，见 [`../v5_prod_pipeline/README.md`](../v5_prod_pipeline/README.md)。

```powershell
python -m unittest discover -s v7_sam_refine/tests -v      # 基础环境：4 项通过，SAM 冒烟测试跳过
$env:AQE_SAM2_CHECKPOINT = "..\_envs\sam2-cpu\checkpoints\sam2.1_hiera_tiny.pt"
..\_envs\sam2-cpu\Scripts\python.exe -m unittest discover -s v7_sam_refine/tests -v   # 含真实 SAM 冒烟测试
```
