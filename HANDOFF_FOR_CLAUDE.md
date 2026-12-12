# Claude Code 交接文档（`annotation-quality-evaluation`）

> 仓库路径：`C:\Users\Administrator\.gemini\antigravity\scratch\annotation-quality-evaluation`  
> 当前分支：`feat/v11-panouav-qa`（本交接文档随 Track D / Track B 阶段性成果一并提交）  
> 目标：在既有实验成果基础上，完成工程化整合、补充核验与下游收益闭环，不要重做已完成实验。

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
  - Ultralytics 会按图像路径把 `\images\` 替换成 `\labels\` 自动找标签！做 Track A 三组对比时，**千万不要让 3 组共享同一个 `images/` 父路径**；应建 `arm_dirty/`、`arm_cleaned/`、`arm_oracle/` 三个独立目录，各用 NTFS 目录联接（`cmd /c mklink /J`）指向 `D:\GPU-Workspace\Models\track_a_dut_downstream\images\{train,val,test}`，并各自放 `labels\{train,val,test}`，跑前清理 `*.cache`。

---

## 四、待你接手完成的 4 项任务（按推荐顺序执行）

> **推荐显存调度策略**：先把任务 1 代码、任务 2 脚本、任务 3 数据准备全部做好 → **只启动 1 次 Basalt**，连续完成「任务 2 (D3b) + 任务 1 (`qwen_native`) 实机冒烟 + 任务 3 (1,000 张脏标清洗)」 → 关闭 Basalt 确认显存释放 → 再跑「任务 1 (`--geometry yolo`) 实机冒烟 + 任务 3 三组 YOLO11s 训练评估」 → 最后做任务 4 文档与全量测试提交。

### 任务 1：`v5_prod_pipeline` 生产整合（`--protocol qwen_native` 与 `--geometry yolo`）

在保持既有 26 个单测 100% 通过前提下，改以下文件：

1. `v5_prod_pipeline/aqe_pipeline/providers.py`
   - `http_post_json`：对 `127.0.0.1` / `localhost` / `::1` 自动用 `urllib.request.build_opener(urllib.request.ProxyHandler({}))` 绕过系统代理。
   - `OpenAICompatProvider`：增加可选参数 `reasoning_effort: str | None = None`；非空时加入请求体 `"reasoning_effort"`，并反映进 `cache_id`（`:re=<val>`）。`make_provider` 读取 `--reasoning-effort` 或环境变量 `OPENAI_REASONING_EFFORT`。
   - `MockProvider`：若 prompt 中含 `"bbox_2d"`，返回原生格式 mock JSON（`S1`: `{"found": false, "bbox_2d": null, ...}`；`R1`: `{"action": "keep", "bbox_2d": null, ...}`）。
2. `v5_prod_pipeline/aqe_pipeline/render.py`
   - 新增 `render_native_crop(orig_rgb, crop_box, box_px, tile_size=512)`：单张 `512×512` 1.6× 裁切，只画 1px 红虚线框（无标尺无网格）。
   - 新增 `render_native_fullframe(orig_rgb, max_w=1280, max_h=720)`：干净等比缩放整图（用于原生 `S1`）。
3. `v5_prod_pipeline/aqe_pipeline/geometry.py`
   - 新增 `validate_box_1000(vals) -> list[float] | None`：校验 `[0..1000]` 合法框并按 `/ 10.0` 转为 `0..100` 供 `validate_and_map_box` / `bbox_100_to_px` 复用。
4. `v5_prod_pipeline/aqe_pipeline/yolo_geometry.py`（新增，仿 `sam3_geometry.py`）
   - 规则常量：`DEFAULT_CONF=0.25, T_KEEP=0.85, T_LOW=0.30, AMBIG_IOU=0.30, STORE_CONF=0.05, DEFAULT_IMGSZ=448`，`REVIEW_REASONS = ("yolo_not_found", "yolo_low_agreement", "yolo_ambiguous")`。
   - 实现 `decide_refine`、`decide_zero_box`、`YoloRunner.from_env_dir(env, weights, device, conf, imgsz, crop_mode)` 及子进程 `--worker`（支持 `local_crop` 和 `full` 两种模式；测试模式支持 `AQE_YOLO_FAKE=1`，复用同款非背景前景框逻辑以便无 Torch 单测）。
5. `v5_prod_pipeline/aqe_pipeline/triage.py`
   - 在 `REASON_TEXT` 增加 `yolo_not_found` / `yolo_low_agreement` / `yolo_ambiguous`；`box_signals` 将 `sam.get("geometry") == "sam3"` 扩展为 `in ("sam3", "yolo")`。
6. `v5_prod_pipeline/aqe_pipeline/engine.py` 与 `v5_prod_pipeline/aqe.py`
   - `RunConfig` / CLI `run` 扩展：
     - `--protocol {ruler,qwen_native}`（默认 `ruler`）
     - `--keep-guardrail-iou`（`qwen_native` 默认 `0.80`，`ruler` 默认 `0.0`）
     - `--reasoning-effort`
     - `--geometry` 增加 `yolo`（新增 `--yolo-env`、`--yolo-weights`、`--yolo-conf`、`--yolo-imgsz`、`--yolo-crop-mode {local_crop,full}`，校验必填项与互斥规则）。
   - `qwen_native` 执行流：复用 `06_run_basalt_native_r1.py` 与 `07_run_track_d_zerobox.py` 验证过的 prompt，`_apply` 自动剥离 `<think>...</think>`，在 `refine` 阶段执行 `IoU(fallback, r1) >= keep_guardrail_iou` 保好框护栏，完成后直达 `state="final"`（跳过 R2）。
   - `Pipeline.yolo_stage` 仿照 `sam3_stage` 实现。
7. 新增单测 `v5_prod_pipeline/tests/test_v5_qwen_native.py` 与 `v5_prod_pipeline/tests/test_v5_yolo.py`，跑通 `python -m unittest discover -s v5_prod_pipeline/tests -v`（旧 26 项 + 新增全绿），并用真实 Basalt / YOLO11m 跑小样本 CLI 冒烟验证。

---

### 任务 2：`v10_triage` Track D3b —— 无框独立定位交叉核对

- 背景：D3 给 Qwen4 看 SAM 3 红框导致锚定偏置，自动放行坏框率仅 `7.6% → 7.2%`（预注册目标是 `<5%`）。
- 做法：新建 `v10_triage/scripts/07_qwen4_boxless_crosscheck.py`（勿改 `06_qwen4_crosscheck.py` 与 `v10_triage/REPORT.md`）：
  - 对 `fresh1`（157 个自动放行项）和 `fresh2`（34 个自动放行项），以 SAM 3 `proposed_box` 为中心裁剪 **干净无任何画框的 `512×512` 1.6× 图**；
  - 让 Basalt Qwen4（`reasoning_effort="none"`）独立找出最靠近图像中心 `(500, 500)` 的 `{label}` 并返回 `bbox_2d` 与 `crowded`；
  - 用 `agree = IoU(qwen4_box, proposed_box)` 在多档阈值（`0.65 / 0.70 / 0.75 / 0.80 / 0.85` 及 `not found -> REVIEW`、`crowded & agree<0.85 -> REVIEW`）下评估送人工率与自动放行坏框率，另单列“满足一致阈值时 `REPLACE` 改用 Qwen4/均值框”的探索性消融；
  - 缓存写入 `v10_triage/runs/qwen4_boxless_*.jsonl`，报告输出至 `v10_triage/results/track_d3b_boxless_crosscheck.{csv,md}`。

---

### 任务 3：`v12_downstream_eval` Track A —— 下游 YOLO11s mAP 端到端收益验证

1. **建零泄漏数据集（D 盘，脚本 `v12_downstream_eval/scripts/01_prepare_dut_track_a.py`）**：
   - 先给 `uav_yolo_env` 装好 `pyarrow`；从 Hugging Face Parquet API（走 `127.0.0.1:7890`）下载 `aegean-ai/dut-anti-uav`（`detection` config）：
     - `train` 1,000 张（`train/*.parquet`）
     - `val` 200 张（`validation/0.parquet`）
     - `test` 400 张（`test/*.parquet`）
   - 过滤条件：单目标、`bw>0, bh>0`、短边 `>= 25 px`、长边 `<= 0.85 * min(w, h)`、距边界 `>= 3 px`，固定种子 `20261212`，断言 `train/val/test` `image_id` 严格互斥；
   - 对 1,000 张 `train` 只读复用 `v4_multi_dataset_bench/scripts/01_prepare_multidataset.py` 的 `inject_defect` 注入 70% 缺陷（`250 loose_box` / `250 clipped_edge` / `200 offset_drift` / `300 clean_gt`），`val` 与 `test` 保持纯真值；
   - 数据、标签（`labels_oracle`、`labels_dirty`）与 `manifest.json` 全部落盘到 `D:\GPU-Workspace\Models\track_a_dut_downstream\`。
2. **用 Qwen4 原生流水线清洗 1,000 张脏标（`v12_downstream_eval/scripts/02_clean_with_qwen4.py`）**：
   - 复用 `v5_prod_pipeline` 的单图原生 `0–1000` + `T=0.80` 保好框护栏（`reasoning_effort="none"`，增量缓存到 D 盘 `qwen4_clean_cache.jsonl`，单线程约 14–18 分钟）；
   - 输出 `labels_cleaned/` 与清洗统计 `cleaning_summary.json`（清洗前后均值 IoU、保好框比例等）。
3. **停掉 Basalt 后，同超参三组对照训练与评测（`v12_downstream_eval/scripts/03_train_and_eval_downstream.py`）**：
   - 三组：`dirty`、`qwen4_cleaned`、`clean_oracle`（NTFS Junction 隔离各组 `images/`，训练前校验标签目录确已隔离且清理 `*.cache`）；
   - 模型 `yolo11s.pt`（存 D 盘），统一超参：`imgsz=640, epochs=50, batch=32, seed=42, deterministic=True, patience=50, device=0`（遇 OOM 可退至 `batch=16`）；
   - 在严格未碰过的 400 张 `test` 上同时测 `best.pt` 与 `last.pt` 的 `mAP50`、`mAP50-95`、`mAP75`、`Precision`、`Recall`、**Gap Recovery %**，以及单图预测框配对 bootstrap 95% CI；
   - 输出 `v12_downstream_eval/results/track_a_metrics.{csv,json}`、`v12_downstream_eval/REPORT.md`、`v12_downstream_eval/README.md`，以及 `v12_downstream_eval/.gitignore` 和 `v12_downstream_eval/tests/test_v12_track_a.py`。

---

### 任务 4：文档收口与全量验证

1. 更新 `v5_prod_pipeline/README.md`（补充 `--protocol qwen_native` 与 `--geometry yolo` 用法及实测数据）；
2. 更新根 `README.md` 的 `## 后续实验` 表格（加入 `v12_downstream_eval`，补充本轮 `v5/v8/v10/v11` 本地双引擎进展，注意不修改历史冻结数字与 `REPORT.md`）；
3. 全仓库单测全绿：
   - `python -m unittest discover -s v5_prod_pipeline/tests -v`
   - `python -m unittest discover -s v8_local_vlm/tests -v`
   - `python -m unittest discover -s v10_triage/tests -v`
   - `python -m unittest discover -s v11_panouav_qa/tests -v`
   - `python -m unittest discover -s v12_downstream_eval/tests -v`
4. 检查 `git status` 干净、冻结 `REPORT.md` 零改动、D 盘显存已彻底释放，再做清晰分步提交。
