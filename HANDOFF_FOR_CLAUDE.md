# Claude Code 交接文档（`annotation-quality-evaluation`）

> 仓库路径：`C:\Users\Administrator\.gemini\antigravity\scratch\annotation-quality-evaluation`  
> 当前分支：`feat/v11-panouav-qa`  
> 状态（2026-12-13 实机收官）：第四节 4 项任务的代码、单测、**以及第五节步骤 0–7 在本机 RTX 5060 Ti 上的全部实机运行与结果归档均已完成**（`v5` 两种新模式冒烟通过；`v10` D3b `fresh1` 4.4% / `fresh2` 9.1% 判 FAIL；`v12` Track A 清洗后 YOLO11s mAP50-95 从 `0.5218 → 0.6875`，Gap Recovery `92.9%`，H1/H2 双 PASS）。本文件仅保留作交接历史与复现操作记录。

---

## 一、已完成工作与核心结论（已归档入库，勿重复跑）

本阶段已完成局部探索并将脚本、CSV 与报告提交到仓库：

1. **`v8_local_vlm`（98 道非超小 refine + 12 道 drone zero-box）**
   - 诊断发现：原 `v5` 双栏 0–100 标尺拼图（`1072×552`）导致 `Qwen4-35B-A3B` X 轴向右侧半区漂移；改为单张 `512×512` 1.6× 裁切图（仅画 1px 红虚线候选框）+ Qwen 原生 `0–1000` `bbox_2d` 坐标，且**关闭思考（`reasoning_effort="none"`）**显著优于 `high` 且快约 6×。
   - 精修结果（`v8_local_vlm/scripts/06_run_basalt_native_r1.py`）：
     - `qwen4-35b-a3b_think-off_native`：均值 IoU **`0.8692`**（vs Claude R1 `0.8560`，95% CI `[-0.0097, +0.0371]`），单框 **`1.12 s`**，两条预注册判定均 `PASS`。
     - **Track D1 保好框护栏**（`if IoU(orig, qwen4) >= 0.80: keep orig`）：均值 IoU 提升至 **`0.8794`**（57/98 ≥ 0.90，vs Claude R1 `+0.0234`，95% CI `[+0.0025, +0.0457]`，统计显著胜过 Claude R1）。
   - 零框定位（**Track D2**，`v8_local_vlm/scripts/07_run_track_d_zerobox.py`）：S1 全图→R1 1.6× 裁切，8 道非超小 drone 均值 IoU **`0.8814`**（`8/8 ≥ 0.75`，`2.15 s/题`），优于 Claude `0.8518`（7/8）与 Gemma 4 12B `0.4243`（0/8）。
   - 汇总报告：`v8_local_vlm/results/track_d_exploration_report.md`、`v8_local_vlm/results/track_d2_zerobox.md`。

2. **`v10_triage`（COCO `fresh1` 181 题 & `fresh2` 44 题）**
   - **Track D3**（`v10_triage/scripts/06_qwen4_crosscheck.py`）：负发现。给 Qwen4 看带有 SAM 3 红虚线框的图做复核，存在强烈“锚定/确认偏置”，`fresh1` 自动放行坏框率仅从 `7.6%` 微降至 `7.2%`，未能压破预注册的 `<5%` 门槛。
   - 报告：`v10_triage/results/track_d3_sam3_qwen4_crosscheck.md`。

3. **`v11_panouav_qa`（夜间全景无人机 `bench40`，有效真值 `n_eval=32`）**
   - **Track D4**（`v11_panouav_qa/scripts/10_run_native_bbox_bench40.py`）：在纯净 `448×448` 无框图上让 Qwen4 独立输出 `0–1000` 坐标与候选框算 IoU，准确率 **`75.0%`**、`F1=0.800`（`IoU≥0.70`），`0.84 s/帧`。
   - **Track B**（`v11_panouav_qa/scripts/11_build_uav_crop_dataset.py`、`12_train_uav_detector.py`、`13_eval_uav_detector_bench40.py`）：用未见过的 PanoUAV 序列（严格排除 `bench40`）构造零泄漏 `448×448` 数据集，训出专用 `YOLO11m` 检测器；在未碰过的 `bench40` 上达到准确率 **`87.5%`**、召回 **`80.0%`**、误报 **`0.0%` (0/12)**、**`F1=0.889`**、推理 **`12.44 ms/帧`**（约 80 FPS）。
   - 归档报告：`v11_panouav_qa/results/track_d4_native_bbox.md`、`v11_panouav_qa/results/track_b_yolo11m_report.md`。

---

## 二、严格红线（务必遵守）

1. **禁止修改任何冻结报告与基线代码**：
   - `v8_local_vlm/REPORT.md`、`v10_triage/REPORT.md`、`v11_panouav_qa/REPORT.md` 保持原样只读；
   - `v5_prod_pipeline/prompts/*.md`（3 个 prompt 的 SHA-256 在 `v5_prod_pipeline/tests/test_v5_parity.py` 中与 `v4` 严格校验，**绝对不要改这 3 个文件**，也不要削弱 `test_v5_parity.py`）；
   - `frameguard-case/`、`tracking-case/`、`v2`–`v4`、`v6`–`v9` 保持冻结只读。
2. **禁止大文件入库**：原图、数据集、`*.pt`、`*.basalt`、`*.sqlite`、`*.jsonl`、`runs/` 严禁提交进 Git。Track A 的所有图片、标签、训练输出统一放在 `D:\GPU-Workspace\Models\track_a_dut_downstream\`。
3. **显存互斥（RTX 5060 Ti 16GB）**：**Basalt 与 YOLO 训练/推理严禁同时跑**。先集中跑完所有需要 Basalt 的任务，停掉 Basalt 并用 `nvidia-smi` 确认显存释放后，再跑 YOLO 任务；收工前确保没有任何后台服务占着显卡。
4. **不要主动执行 `git push`**，除非用户明确要求。

---

## 三、本机环境、路径与踩坑备忘

- **Shell**：Windows PowerShell 5.1（**不要使用 `&&` 或 `||`**，改用 `;` 并检查 `$LASTEXITCODE`）。
- **本地 Basalt（Qwen4-35B-A3B-NVFP4）**：
  - 启动脚本：`D:\GPU-Workspace\Tools\basalt\start_basalt.ps1`
  - 配置：`D:\GPU-Workspace\Tools\basalt\basalt_config.json`（端口 `8080`，模型别名 `qwen4-35b-a3b`，权重 `D:\GPU-Workspace\Models\basalt\Qwen4-35B-A3B-NVFP4.basalt`）
  - OpenAI 兼容地址：`http://127.0.0.1:8080/v1`，默认传 `reasoning_effort: "none"`（**`high` 会变慢 6 倍且夜间空帧误报更高**）。
- **隔离 YOLO 环境（Torch 2.11.0+cu128 + Ultralytics 8.4.234）**：
  - 解释器：`D:\GPU-Workspace\Tools\uav_yolo_env\Scripts\python.exe`
  - 状态：已装 `torch`、`ultralytics`、`huggingface_hub`、`requests`、`Pillow`；**缺 `pyarrow`**（跑任务 3 前用 `$env:NO_PROXY='*'; & D:\GPU-Workspace\Tools\uav_yolo_env\Scripts\pip.exe install -i https://pypi.tuna.tsinghua.edu.cn/simple pyarrow` 安装，切勿修改 `sam3_env`）。
  - Track B 已训权重：`D:\GPU-Workspace\Models\panouav_yolo_track_b\runs\yolo11m_pano448\weights\best.pt`。
- **代理坑**：
  - 本机开着系统代理 `http://127.0.0.1:7890`，**`urllib.request` 请求 `127.0.0.1:8080` 时会被系统代理劫持导致报错**，代码里访问回环地址必须用 `urllib.request.ProxyHandler({})`（或环境变量 `NO_PROXY=127.0.0.1,localhost`）。
  - 拉 Hugging Face 数据（`aegean-ai/dut-anti-uav` parquet API 已验证通畅：`https://huggingface.co/api/datasets/aegean-ai/dut-anti-uav/parquet`）使用代理 `http://127.0.0.1:7890`。
- **其他已验证细节**：
  - `v10_triage/results/confirm_fresh2.csv` 的 R1 决策列叫 `decision_r1`（而 `fresh1` 是 `decision`）。
  - Ultralytics 会按图像路径把 `\images\` 替换成 `\labels\` 自动找标签！做 Track A 三组对比时，**千万不要让 3 组共享同一个 `images/` 父路径**。
    - **已改为硬链接，不用 NTFS 目录联接**：Ultralytics 解析 data.yaml 时会对路径调用 `Path.resolve()`，Windows 上它会穿过目录联接，三组又会落回同一个 `labels/`。`03_train_and_eval_downstream.py` 为每组建 `arms\<组>\images\<split>\*.jpg`（对 `images\` 的逐文件硬链接，同盘不占空间）和 `arms\<组>\labels\<split>\*.txt`（独立副本），清理 `*.cache`，并在训练前用 Ultralytics 自己的 `img2label_paths` 逐张核对。

---

## 四、已完成的 4 项任务（代码层面，2026-12-13）

| 任务 | 提交 | 产物 | 状态 |
|---|---|---|---|
| 1 v5 生产整合 | `40e45a3` | `aqe_pipeline/native.py`、`yolo_geometry.py`；`providers.py`（回环免代理、`reasoning_effort`、`max_tokens`）；`render.py` / `geometry.py` / `triage.py` / `engine.py` / `aqe.py` 扩展；`tests/test_v5_qwen_native.py`（17）、`tests/test_v5_yolo.py`（9） | v5 单测 62 项全绿；**未接真实 Basalt / YOLO 冒烟**（第五节步骤 2、5） |
| 2 v10 Track D3b | `e3a2b06` | `PREREG_track_d3b.md`（运行前冻结：主配置 `t=0.75 + crowded`，判定=两集自动放行坏框率均 <5% 且 fresh1 送人工 ≤30%）、`scripts/07_qwen4_boxless_crosscheck.py`、`tests/test_track_d3b.py` | 单测确认 157/34 个自动放行项与 confirm CSV 逐题一致；**未运行**（步骤 3） |
| 3 v12 Track A | `7bc8b84` | `PREREG.md`（H1：清洗组−脏组 AP50-95 配对 CI 下界 >0；H2：Gap Recovery ≥50%）、`scripts/track_a_common.py`、`01_prepare_dut_track_a.py`、`02_clean_with_qwen4.py`（直接调用 v5 `Pipeline`，`qwen_native` + T=0.80）、`03_train_and_eval_downstream.py`、`tests/test_v12_track_a.py`（16） | **未运行**（步骤 4、6、7） |
| 4 文档与全量测试 | `f3c9eb0` | 根 `README.md`（v5 行扩展、v12 行、Track D/B 进展段）、`v5_prod_pipeline/README.md`（两种新模式用法与证据） | 13 个模块单测全绿；冻结文件零改动 |

实现中的几个决定（接手者请知悉）：
- `qwen_native` 的 T=0.80 护栏只作用于 **refine 框**；零框 R1 不加护栏（D2 测量时无护栏）。`qwen_native` 不能与 `--sam-env` 或 `--geometry sam3/yolo` 同用（未验证组合，CLI 直接报错）。
- `--protocol qwen_native` + `--provider openai` 默认发 `reasoning_effort="none"`、不发 `response_format`、`max_tokens=1024`（与 Track D 相同）；可用 `--reasoning-effort` / `OPENAI_REASONING_EFFORT` / `OPENAI_JSON_MODE=on` 覆盖。
- `--geometry yolo` 的阈值直接沿用 v10，未针对 YOLO 标定。Track B Eval B 显示同形规则下自动放行坏框率 42.9%，**只能当初筛工具，不能用于自动放行**（README 已写明）。
- 两份预注册的判定标准由 Claude 拟定，运行前请用户确认；确认后不要再改。

---

## 五、本机运行步骤（Windows PowerShell 5.1，在仓库根目录执行）

> 约定：PowerShell 5.1 **不要用 `&&` / `||`**，每条命令后看 `$LASTEXITCODE`（0 = 成功）。`python` 指日常用的主环境（有 Pillow 即可）；`$py` 指隔离的 YOLO 环境。全程**先跑完所有 Basalt 任务，再跑所有 YOLO 任务**。

### 步骤 0：准备（一次性）

```powershell
cd C:\Users\Administrator\.gemini\antigravity\scratch\annotation-quality-evaluation
git fetch origin; git checkout feat/v11-panouav-qa; git pull
$py = "D:\GPU-Workspace\Tools\uav_yolo_env\Scripts\python.exe"
$base = "D:\GPU-Workspace\Models\track_a_dut_downstream"
New-Item -ItemType Directory -Force $base | Out-Null
# YOLO 环境补装 pyarrow（不要动 sam3_env）
$env:NO_PROXY='*'; & D:\GPU-Workspace\Tools\uav_yolo_env\Scripts\pip.exe install -i https://pypi.tuna.tsinghua.edu.cn/simple pyarrow; Remove-Item Env:NO_PROXY
# 预训练权重：把 yolo11s.pt 放到 $base\yolo11s.pt（03 脚本找不到会直接报错，不会自动下载）
Test-Path "$base\yolo11s.pt"
# 本机单测全绿再开跑
python -m unittest discover -s v5_prod_pipeline/tests
python -m unittest discover -s v10_triage/tests
python -m unittest discover -s v12_downstream_eval/tests
& $py -m unittest discover -s v12_downstream_eval/tests     # 这个环境有 pyarrow，会多跑 parquet 用例
nvidia-smi                                                  # 确认此时没有别的进程占显存
```

### 步骤 1：建 v12 数据集（不占 GPU，可在启动 Basalt 前跑）

```powershell
& $py v12_downstream_eval/scripts/01_prepare_dut_track_a.py      # 默认经 http://127.0.0.1:7890 拉 parquet
```
- 产物：`$base\raw_parquet\`、`images\{train,val,test}\`、`labels_oracle\`、`labels_dirty\train\`、`manifest.json`。
- 检查：日志里三份 split 都打印 `N images pass the filter -> 1000/200/400 sampled`，最后一行有 `train dirty mean IoU`（约 0.6–0.7 量级才正常；clean_gt 300 张 IoU=1）。
- 若报 `boxes are not xyxy`：加 `--bbox-format xywh` 重跑（先删 `manifest.json`）。若某 split 候选不足：报错停止，不要放宽筛选条件，先告诉用户。
- `manifest.json` 已存在时脚本直接跳过；要重建先删它。

### 步骤 2：启动 Basalt + v5 `qwen_native` 冒烟（任务 1 实机验证）

```powershell
& D:\GPU-Workspace\Tools\basalt\start_basalt.ps1             # 在单独窗口启动
curl.exe --noproxy "*" http://127.0.0.1:8080/v1/models        # 能列出 qwen4-35b-a3b 再继续
python v5_prod_pipeline/scripts/01_prepare_coco_demo.py       # 约 19 张 COCO 公开图（已 gitignore）
$env:OPENAI_BASE_URL = "http://127.0.0.1:8080/v1"; $env:OPENAI_API_KEY = "not-needed"
python v5_prod_pipeline/aqe.py run --input v5_prod_pipeline/demo_data/coco/input/images --tasks v5_prod_pipeline/demo_data/coco/input/tasks.csv --workdir v5_prod_pipeline/runs/smoke_qwen_native --provider openai --model qwen4-35b-a3b --protocol qwen_native --workers 1
python v5_prod_pipeline/scripts/02_eval_demo_vs_gt.py --workdir v5_prod_pipeline/runs/smoke_qwen_native --name coco_demo_qwen_native   # 必须带 --name，默认名会覆盖已提交的 coco_demo_eval.*
```
- 期望：日志有 `[qwen_native] reasoning_effort=none`，退出码 0，`calls` 里只有 `R1` / `S1`（没有 R2），无代理报错。
- 产物 `v5_prod_pipeline/results/coco_demo_qwen_native_eval.{csv,md}`（小文本，可提交；R2 一栏应全为 skipped）。冒烟 workdir 不进 Git。

### 步骤 3：Track D3b（Basalt，约 191 次调用，每次约 1 s）

```powershell
python -I v10_triage/scripts/07_qwen4_boxless_crosscheck.py
```
- 需要本机已有 `v10_triage\data\fresh1|fresh2\`（v10 当时生成的题，不在 Git 里）。缺失时先告诉用户，**不要重新生成**（会换题，破坏可比性）。
- 中断后重跑同一命令即可（缓存 `v10_triage\runs\qwen4_boxless_*.jsonl`）；只想重出报告：加 `--report-only`。
- 产物：`v10_triage\results\track_d3b_boxless_crosscheck.{csv,md}`，开头写有预注册判定 PASS / FAIL。**不论结果好坏都照实提交，不得调阈值重跑。**

### 步骤 4：用 v5 清洗 1000 张脏标（Basalt，单线程约 15–20 分钟）

```powershell
python -I v12_downstream_eval/scripts/02_clean_with_qwen4.py
```
- 走的就是 v5 `Pipeline`（`qwen_native`，T=0.80），运行目录 `$base\v5_clean_run\`；中断后重跑同一命令续跑，不会重复调用。
- 退出码 1 = 有调用失败，重跑即可。
- 产物：`$base\labels_cleaned\train\*.txt`、`$base\cleaning_summary.json`（清洗前后均值 IoU、保好框 `clean_gt_kept_ge_090`、护栏保留数、回退数、耗时）。

### 步骤 5：关掉 Basalt，确认显存释放（必须）

```powershell
# 关闭 start_basalt.ps1 打开的窗口（或结束对应进程）
nvidia-smi        # 显存占用应回到接近 0、无 Basalt 进程，才能继续
```

### 步骤 6：`--geometry yolo` 冒烟（任务 1 实机验证，YOLO，几秒）

```powershell
python v5_prod_pipeline/aqe.py run --input "$base\images\test" --zero-box-classes drone --workdir v5_prod_pipeline/runs/smoke_yolo --geometry yolo --yolo-env D:\GPU-Workspace\Tools\uav_yolo_env --yolo-weights D:\GPU-Workspace\Models\panouav_yolo_track_b\runs\yolo11m_pano448\weights\best.pt --sam-device cuda --audit-rate 0
```
- 400 张 DUT 测试图做零框（Track B 检测器是 PanoUAV 训练的，这里只验证子进程、映射和导出能跑通，不评估精度）。
- 期望：退出码 0，日志 `[yolo] decisions {...}; device=cuda`。

### 步骤 7：v12 三组训练与评测（YOLO）

```powershell
& $py v12_downstream_eval/scripts/03_train_and_eval_downstream.py --prepare-only   # 建 arms\ 并逐张核对标签映射
& $py v12_downstream_eval/scripts/03_train_and_eval_downstream.py
```
- `--prepare-only` 必须打印 `[verify] every arm maps each image to its own labels`，并且 `[arm ...] images {'link': 1600, ...}`（`copy` 很多说明不在同一个盘）。
- 三组超参完全相同（`yolo11s.pt, imgsz 640, epochs 50, batch 32, seed 42, deterministic, patience 50, device 0`）。若 OOM：脚本会停下，**删除 `$base\runs\` 后三组一起用 `--batch 16` 重跑**，并在 README 注明。
- 已跑满 50 轮的组会复用；中途中断的组会被删掉重训。
- 产物：`v12_downstream_eval\REPORT.md`、`v12_downstream_eval\results\track_a_metrics.{csv,json}`（bootstrap 约 3 分钟）。
- 收工：`nvidia-smi` 确认没有残留进程占显卡。

---

## 六、跑完之后（提交与收尾）

1. 只提交这些文件（全部是小文本）：
   - `v10_triage/results/track_d3b_boxless_crosscheck.csv`、`.md`
   - `v12_downstream_eval/REPORT.md`、`v12_downstream_eval/results/track_a_metrics.csv`、`.json`
   - `v5_prod_pipeline/results/coco_demo_qwen_native_eval.csv`、`.md`（步骤 2）
   - 可选：`$base\cleaning_summary.json` 复制为 `v12_downstream_eval/results/cleaning_summary.json`
2. 更新文档里“尚未运行”的地方，**照实写数字，不论 PASS / FAIL**：
   - 根 `README.md`：v12 行、Track D3b 那一条；
   - `v5_prod_pipeline/README.md`：两处“这条 CLI 还没有接真实 … 冒烟”，换成步骤 2 / 6 的实测结果；
   - `v10_triage/README.md` 文件表里的 D3b 说明；`v12_downstream_eval/README.md` 的“尚未运行”。
3. 提交前检查：
   - `git status` 里没有 `*.pt`、`*.jsonl`、`*.sqlite`、`*.parquet`、图片、`runs/`、`arms/`；
   - `git diff --stat 0c08c2e -- v8_local_vlm/REPORT.md v10_triage/REPORT.md v11_panouav_qa/REPORT.md v5_prod_pipeline/prompts v5_prod_pipeline/tests/test_v5_parity.py` 输出为空；
   - 全部模块单测仍为绿（frameguard-case、tracking-case 要在各自目录里运行）。
4. 推送前先问用户。
