# v6_precision_lab：让大模型框得更准的对照实验（零 API）

本模块独立于 v1–v5：不修改它们的文件，只读复用 v5 的 `aqe_pipeline`（几何、渲染、护栏），用 v5 CLI 的 `local_client` 跑 R1。

- **P2 精度视图**（`precision_lab/views.py`）：以当前框为中心重新做 1.6× 裁剪。840 px 图块，四边都有 0~100 标尺，每 1 格一个刻度；用角标表示当前框，不遮挡边缘像素；偏暗的图自动做 CLAHE。提示词见 `prompts/p2_precision_prompt.md`。
- **零模型后处理**（`precision_lab/snap.py`）：GrabCut 吸附（有移动上限）和按边偏差校准。
- **实验脚本**（`scripts/`）：误差解剖 → 生成留出集 → 导出和导入 P2 队列 → 预注册评测。

结论与数字见 [REPORT.md](REPORT.md)，事先写定的对比方案与判定规则见 [PLAN.md](PLAN.md)。一句话总结：在清晰目标上，「R1 + P2 自评 high」平均能到约 0.91 IoU；但没有任何变体通过预注册的确认检验，剩下的误差主要来自语义层面（认错实例、口径、遮挡）。下一步建议接本地分割模型，需要你批准下载。

```powershell
python -m unittest discover -s v6_precision_lab/tests -v   # 6 项，不联网
```

下载的 COCO 图片、运行目录、作答队列都在被 gitignore 的 `data/` 和 `runs/` 下，不入库。
