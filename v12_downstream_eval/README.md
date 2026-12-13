# v12：下游端到端收益（Track A）

v4–v11 都在测框和真值的 IoU。v12 问的是：用 v5 `qwen_native` 流水线清洗脏标注，下游 YOLO11s 在测试集上会不会变好。

- 预注册：[`PREREG.md`](PREREG.md)，在拿到数据和训练之前写好。
- 结果：[`REPORT.md`](REPORT.md)、[`results/track_a_metrics.csv`](results/track_a_metrics.csv)、[`results/track_a_metrics.json`](results/track_a_metrics.json) 与 [`results/cleaning_summary.json`](results/cleaning_summary.json)。在 RTX 5060 Ti 上已完成实测：1000 张脏标经 `v5 qwen_native`（T=0.80）清洗后均值 IoU 从 `0.6836 → 0.8326`；400 张 test 上 `YOLO11s (best.pt)` 的 `mAP50-95` 从 `0.5218 → 0.6875`（Oracle `0.7001`，**Gap Recovery 92.9%**），配对差 `+0.1703`（95% CI `[+0.1430, +0.1930]`），**H1 / H2 双 PASS**。（注：DUT 各 official split 自身存在从 `00001` 重置的 `image_id`，已改用 `<split>_<id>` 命名并校验跨划分图像 sha256 零重叠；DUT `test` 官方划分内部本身含 13 组字节重复帧。）

## 运行（Windows PowerShell，本机 RTX 5060 Ti）

数据、标签、权重和训练输出都放在 `D:\GPU-Workspace\Models\track_a_dut_downstream\`，不进 Git。这个位置可以用 `--base-dir` 或环境变量 `TRACK_A_BASE` 修改。

```powershell
$py = "D:\GPU-Workspace\Tools\uav_yolo_env\Scripts\python.exe"
# 0) 一次性：给 YOLO 环境装 pyarrow；把 yolo11s.pt 放到 D:\GPU-Workspace\Models\track_a_dut_downstream\
$env:NO_PROXY='*'; & D:\GPU-Workspace\Tools\uav_yolo_env\Scripts\pip.exe install -i https://pypi.tuna.tsinghua.edu.cn/simple pyarrow
# 1) 建数据集（经 127.0.0.1:7890 下载 parquet；断言三份 split 互斥）
& $py v12_downstream_eval/scripts/01_prepare_dut_track_a.py
# 2) 启动 Basalt 后，用 v5 qwen_native 清洗 1000 张脏标（单线程，可断点续跑）
& D:\GPU-Workspace\Tools\basalt\start_basalt.ps1
python -I v12_downstream_eval/scripts/02_clean_with_qwen4.py
# 3) 先停 Basalt，用 nvidia-smi 确认显存已释放，再训练三组、评测并生成报告
& $py v12_downstream_eval/scripts/03_train_and_eval_downstream.py --prepare-only   # 只建并核对三组目录
& $py v12_downstream_eval/scripts/03_train_and_eval_downstream.py
```

**显存互斥**：Basalt 和 YOLO 不要同时运行。第 2 步只用 Basalt，第 3 步只用 YOLO。

## 文件

| 文件 | 作用 |
|---|---|
| `scripts/track_a_common.py` | 筛选、缺陷配比、YOLO 标签、互斥检查、按组隔离标签、AP / 配对 bootstrap / Gap Recovery（纯 Python） |
| `scripts/01_prepare_dut_track_a.py` | 下载 parquet、筛选抽样、注入缺陷，并写出 `images/`、`labels_oracle/`、`labels_dirty/` 和 `manifest.json` |
| `scripts/02_clean_with_qwen4.py` | 直接调用 v5 `Pipeline`（`protocol="qwen_native"`，T = 0.80），写出 `labels_cleaned/` 和 `cleaning_summary.json` |
| `scripts/03_train_and_eval_downstream.py` | 建三组目录（硬链接）、核对标签映射、用相同超参训练、在 test 上评测，并生成报告 |
| `tests/test_v12_track_a.py` | 单元测试：不需要 GPU、网络和真实数据（parquet 用例需要 pyarrow） |

**为什么用硬链接而不是 NTFS 目录联接**：Ultralytics 会对数据集路径调用 `Path.resolve()`，而在 Windows 上它会跟随目录联接。这样三组会被重新指回同一个 `labels/`，交接文档提醒的就是这个陷阱。硬链接是独立的文件路径，`resolve()` 不会改写它；`verify_arm` 会在训练前逐张确认这一点。
