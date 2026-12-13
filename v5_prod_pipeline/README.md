# v5_prod_pipeline：规则粗筛 → 标尺精修 / 零框 → 无 GT 分流 → 验收台，一条 CLI 跑完

本模块完全独立于 `v1`（`frameguard-case/`、`tracking-case/`）、`v2_vlm_judge/`、`v3_auto_refine/`、`v4_multi_dataset_bench/`。它不修改这些目录里的任何文件，只在单测里**只读**导入 v1/v4 代码，用来证明协议一致。

它把前几版验证过的能力串成一条可以直接用在新数据上的流水线：

```mermaid
flowchart LR
  IN["图片目录 / 视频 / tasks.csv<br/>(+ X-AnyLabeling 侧车 JSON)"] --> L1["L1 规则（v1 语义）<br/>无效几何→P0 · 越界→裁剪 · 超小目标/跳变→标签"]
  L1 -->|有框| R1["R1 1.6× 标尺精修（v4 协议）"]
  L1 -->|无框 + 指定类别| S1["S1 零框整图定位"] --> R1
  R1 --> R2["R2 绿框自检 / 微调"] --> G["几何护栏<br/>(v3/v4 同款)"]
  G --> T["无 GT 分流信号<br/>+ 15% 随机抽检"]
  T -->|自动通过| EX["导出 X-AnyLabeling JSON<br/>(四点框, 独立目录)"]
  T -->|待人工| WB["分流验收台 :8768"] --> EX
```

- **协议与 v4 逐像素一致**：1.6× 正方形裁剪、0~100 标尺图、坐标回映、几何护栏、JSON 解析，以及 3 份提示词（逐字复制，SHA-256 相同），都由 `tests/test_v5_parity.py` 和 v4 代码对比锁定。
- **同一条代码路径**：Gemini / OpenAI 兼容接口 / Ollama 用线程池并发，带共享限速和指数退避重试；`local_client` 模式把请求导出成匿名队列，交给能看图的客户端（人或智能体）作答，再导入。
- **缓存与续跑**：每次 VLM 请求都以（阶段, provider, 提示词, 渲染图）的内容哈希为键缓存在 `run.sqlite`。中断后重跑不会重复计费；`--warm-cache` 能把另一次运行的答案搬过来（例如只改了分流阈值时）。
- **只读原件**：原图、原 JSON 一律只读。导出写到单独目录，指向输入图片目录时会直接拒绝。带 `flags.aqe_skip` 或描述里含 `aqe:skip` 的框（例如人工关键帧）原样保留，不会被精修。

## 快速开始（仓库根目录，Python 3.10+，只依赖 Pillow；视频输入需要 OpenCV 或 ffmpeg）

**以不用 API 为主流**：默认 provider 是 `local_client`，由本机能看图的客户端或智能体作答。其次是 `ollama`，即自己部署的本地模型（例如主机 GPU 上的 Qwen-VL）。云端 API（`gemini` / `openai`）只作为可选项。

```powershell
pip install -r v5_prod_pipeline/requirements.txt

# 1) 主流：零 API 本地客户端（默认）。run 导出匿名队列（退出码 10）→ 在 queue\round_xxx\answers.json 作答 → import → 再 run，直到退出码 0
python v5_prod_pipeline/aqe.py run    --input D:\data\frames --workdir runs\job1
python v5_prod_pipeline/aqe.py import --workdir runs\job1 --answers runs\job1\queue\round_001\answers.json
python v5_prod_pipeline/aqe.py run    --workdir runs\job1

# 2) 主流：本地或自托管模型（不出本机或局域网），可以并发
$env:OLLAMA_HOST = "http://127.0.0.1:11435"     # 例如经 SSH 隧道接到主机 GPU
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job2 --provider ollama --model qwen2.5vl:7b --workers 2

# 3) 可选：云 API（Key 只从环境变量读取，不会打印或落盘）
$env:GEMINI_API_KEY = "<你的 key>"            # 或 OPENAI_API_KEY (+ OPENAI_BASE_URL)
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job3 --provider gemini --model gemini-2.5-flash --workers 8 --rpm 120

# 演练：mock provider 不做视觉推理（全部 keep / 未找到，并标为低置信），只验证读入、渲染、导出这条链路
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\dry --provider mock

# 只看待人工的框（默认 http://127.0.0.1:8768；1/Space 采纳，2 需微调，3 不采纳并保留原框）
python v5_prod_pipeline/aqe.py review --workdir runs\job1
python v5_prod_pipeline/aqe.py export --workdir runs\job1      # 验收后重新导出
python v5_prod_pipeline/aqe.py status --workdir runs\job1
```

### 可选：SAM 2.1 像素贴边（v7 已确认的规则 E1，零 API，笔记本 GPU 可跑）

```powershell
# 一次性：在仓库外建 SAM 环境（GPU 版 4.6 GB / CPU 版 1.1 GB，放 E 盘），见 v7_sam_refine/env/setup_sam_env.py
python v7_sam_refine/env/setup_sam_env.py --env-dir ..\_envs\sam2-cu128 --torch-index cu128 --tmp-dir ..\_envs\_tmp
# 运行时加两个参数即可
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job4 --sam-env ..\_envs\sam2-cu128 --sam-device cuda
```

开启后流程为 S1（零框时）→ R1 → SAM，**跳过 R2**。R1 判 refine 的框采用守卫后的 SAM 框（IoU ≥ 0.70），判 keep 的框保持不动。所有框都计算一致度 A = IoU(SAM, VLM)，A < 0.85 时以 `sam_disagree` 送人工。在全新的 COCO 留出集上，相对只用 R1 提升 +0.027 IoU（CI [+0.011, +0.044]），自动通过的框里没有坏框；VLM 调用减少约 45%。RTX 4060 Laptop 上每张图约 0.08 s。

**无人机数据请注意**（DUT Anti-UAV，口径包含桨盘）：E1 在两个 30 框的集上都差一点没过预注册线（+0.023 / +0.019），合并 60 框描述为 +0.021，CI [+0.005, +0.038]；SAM 会漏掉细而淡的桨叶和桨盘。为解决这个问题试过的 4 种后处理（只外扩、多掩码、放大提示等）都没有在全新数据上确认优于 E1，所以 v5 只保留 E1。在全新无人机数据上，E1 加完整分流（超小目标、低置信、SAM 不一致）自动通过 13/35 框，其中只有 1 个是 IoU 0.74 的边缘框。**用于无人机时请保留完整分流，不要单独依赖一致度。**详见 [`../v7_sam_refine/REPORT.md`](../v7_sam_refine/REPORT.md)。

### 可选：视频里的超小目标用人工关键帧校准（v7 第五轮已确认的规则 A1）

```powershell
python v5_prod_pipeline/aqe.py run --input D:\data\seq01 --workdir runs\job5 --sequence --sam-env ..\_envs\sam2-cu128 --sam-device cuda --sam-keyframe-calib
```

适用条件：序列模式（`--sequence` 或视频输入）+ 开启 SAM + 同一轨迹里有人工关键帧，即带 `flags.aqe_skip` 的框，同类别、同 `group_id`。对每个短边 < 35 px、且已采纳 SAM 的框，取前后各一个最近的关键帧（距离 ≤ `--keyframe-max-gap`，默认 16 帧；距离按序列内的帧序号计算）。在这些关键帧上用人工框提示 SAM，测出 SAM 框相对人工框的各边偏差（按 SAM 框宽高归一化，两帧取平均），再把这个偏差加到本帧的 SAM 框上。关键帧本身不会被改动；校准前的框记录在 `sam_json.keyframe_calib`，便于审计。

- **证据**：DUT Anti-UAV tracking 的 8 段全新视频共 30 个超小帧，相对 E1 +0.119 IoU，CI [+0.069, +0.168]，IoU ≥ 0.75 从 7/30 增加到 18/30。
- **它做的是口径对齐**：增益主要来自学到「人工框比 SAM 掩码大多少」（DUT tracking 的标注偏宽松），定位并没有变准。关键帧与中间帧口径不一致时，它会把不一致带进来（实测最差一帧 0.916 → 0.665）。
- **分流不变**：只验证了精度，所以超小目标仍然一律送人工；判断是否超小时用校准前的框。只测过关键帧在 ±16 帧的情况；没有关键帧的框不受影响。详见 [`../v7_sam_refine/REPORT.md`](../v7_sam_refine/REPORT.md) 第 9 节。

### 可选：不用大模型的 SAM 3 模式（`--geometry sam3`，v9/v10 的结论做成的工具）

这个模式完全不调用大模型，也不需要 API。SAM 3 按类别名找出图里的所有同类实例，挑出和原框重叠最多的那个；然后用 v10 预注册并确认过的规则，逐个框决定怎么处理：

| 情况 | 处理 |
|---|---|
| 没有候选和原框重叠 | 送人工 |
| SAM 3 的框和原框的一致度 IoU < 0.30 | 送人工 |
| 至少 2 个候选和原框重叠（分不清是哪一个） | 送人工 |
| 一致度 ≥ 0.85 | 保留原框，自动通过 |
| 其余 | 换成 SAM 3 的框，自动通过 |

零框任务取分数最高的候选。找不到就记为没找到；候选不止一个时送人工（这条是保守规则，没有经过实验验证）。

```powershell
# 一次性准备：
#   1) 建一个独立的 venv（Python 3.12），装 torch cu128 和 transformers >= 5.27，放在 E 盘；
#   2) 在 Hugging Face 申请 facebook/sam3 的访问权限（需要登录并同意条款），再在本机执行 hf auth login；
#   3) 设置 HF_HUB_CACHE，让 3.4 GB 的权重放在空间够的盘上。
$env:HF_HUB_CACHE = "E:\path\hf-hub-cache"
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job6 --geometry sam3 --sam3-env E:\path\sam3-cu128
python v5_prod_pipeline/aqe.py review --workdir runs\job6     # 工作台默认只列出送人工的框
```

**实测**：在 v10 的 fresh1（181 道新题，COCO，合成缺陷）上，笔记本 RTX 4060 跑完用了 147 s。
- 逐题的决定和最终框都和 v10 的确认结果完全一致（181/181）。
- 加上 v5 的通用检查后：送人工 14.4%（26/181）；自动通过的框里坏框（IoU < 0.75）7.1%（11/155）。v10 当时预注册的要求是 5%，这一项没有达到。
- 通用检查多送了 2 个框：一个是超小目标，确实是坏框；另一个是「像同图的另一个实例」，其实是好框，属于误报。

**分流规则**：这个模式下，v10 的规则取代了大模型专用的三项检查（中心跑出参考框、改框幅度过大、SAM 不一致）。超小目标、越界、同图其他实例、时序跳变、随机抽检照常生效。随机抽检默认 15%，想和 v10 对齐时用 `--audit-rate 0`。

**局限**
- 只在合成缺陷的 COCO 新题上确认过。
- 拥挤的同类场景是主要短板。
- 无人机数据上的表现见 [`../v9_sam3_geometry/REPORT.md`](../v9_sam3_geometry/REPORT.md)。
- 完整证据见 [`../v10_triage/REPORT.md`](../v10_triage/REPORT.md)。

### 可选：本地 Qwen4 原生协议（`--protocol qwen_native`，v8 Track D 的结论做成的工具）

v8 Track D 发现，本地 Qwen4-35B-A3B（Basalt，OpenAI 兼容接口）在 v4 的左右双栏 0~100 标尺图上，会把整张 1072 px 画布当成一个坐标系，X 坐标整体右偏 15~27 个刻度。改成**单张干净视图 + Qwen 原生 0~1000 `bbox_2d`** 并关闭思考后，精度超过了 Claude 用标尺协议的结果。这个模式把同一套做法接进了流水线：

| 阶段 | 发给模型的图 | 答案 |
|---|---|---|
| S1（零框） | 干净整图，等比缩小到 1280×720 以内 | `{"found", "bbox_2d" (0~1000), "confidence", "reason"}` |
| R1（精修） | 512×512 的 1.6× 裁剪，只画 1 px 红色虚线候选框，没有标尺和网格 | `{"action": keep/refine, "bbox_2d", ...}` |

- **没有 R2**：Track D 没有测过 R2，所以 refine 框走 R1 → final，零框走 S1 → R1 → final。
- **保好框护栏**（Track D1）：refine 框满足 `IoU(原框, 模型框) ≥ --keep-guardrail-iou`（默认 0.80，设为 0 即关闭）时保留原框，记为 `keep`，并在 `guardrail_note` 写入 `guardrail_keep`。零框的 R1 不加护栏，因为 D2 测量时没有护栏。
- **提示词与视图**：逐字、逐像素复刻 `v8_local_vlm/scripts/06_run_basalt_native_r1.py` 和 `07_run_track_d_zerobox.py`，由 `tests/test_v5_qwen_native.py` 锁定。`prompts/` 下 3 份标尺提示词没有改动，`test_v5_parity.py` 的 SHA-256 校验照旧。
- **请求参数**：用 `--provider openai` 时默认发送 `reasoning_effort: "none"`（可用 `--reasoning-effort` 或 `OPENAI_REASONING_EFFORT` 覆盖），不发送 `response_format`（设 `OPENAI_JSON_MODE=on` 可以打开），`max_tokens` 为 1024，与 Track D 一致。`reasoning_effort` 计入缓存键。
- **不走系统代理**：发往 `127.0.0.1` / `localhost` / `::1` 的请求一律绕过系统代理和环境变量代理。像 `127.0.0.1:7890` 这样的桌面代理会劫持发往本机 8080 端口的请求，这个改动对所有 provider 生效。
- `local_client` 队列同样可用：每个请求的完整提示词写在 `prompts/<alias>.txt` 里，导入时按原生格式校验。不能与 `--sam-env` 或 `--geometry sam3/yolo` 同时使用。

```powershell
# Basalt 已在 127.0.0.1:8080 启动（D:\GPU-Workspace\Tools\basalt\start_basalt.ps1）
$env:OPENAI_BASE_URL = "http://127.0.0.1:8080/v1"; $env:OPENAI_API_KEY = "not-needed"
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job7 --provider openai --model qwen4-35b-a3b --protocol qwen_native --workers 1
```

**依据**（Track D 的离线脚本，不是这条 CLI；见 [`../v8_local_vlm/results/track_d_exploration_report.md`](../v8_local_vlm/results/track_d_exploration_report.md)）：
- v8 的 98 道非超小 refine 题：均值 IoU 0.8692，加 T = 0.80 护栏后 0.8794（Claude R1 为 0.8560，差值 +0.0234，CI [+0.0025, +0.0457]），每题 1.12 s。
- 8 道非超小无人机零框题：0.8814，8/8 ≥ 0.75。

**实机冒烟结果**（RTX 5060 Ti，Basalt `qwen4-35b-a3b`，`reasoning_effort=none`，`workers=1`，见 [`results/coco_demo_qwen_native_eval.md`](results/coco_demo_qwen_native_eval.md)）：
- 19 张 COCO 演示图（23 个框任务）0 错误完成导出：14 个精修框均值 IoU 从 `0.6391 → 0.8274`（IoU ≥ 0.75 从 `4/14 → 12/14`），其中 11 个注入缺陷框从 `0.5407 → 0.8017`；4 个零框任务 4/4 全部命中（S1 `0.8342` → 终框 `0.8637`）；GT-free 自动通过框中仅 1 个边缘坏框（`1/11`）。（注：`02_eval_demo_vs_gt.py` 末尾的两行「R2 自检」文本对本协议不适用——本协议跳过 R2，直接看终框 IoU。）
- 在 `v12_downstream_eval/scripts/02_clean_with_qwen4.py` 对 1,000 张 DUT 脏标的实战清洗中，均值 IoU 从 `0.6836 → 0.8326`，并使下游 YOLO11s 收回 92.9% 的 mAP50-95 差距。

### 可选：不用大模型的 YOLO 模式（`--geometry yolo`，接 v11 Track B 检测器）

用法与 `--geometry sam3` 相同，只是候选框改由训练好的 Ultralytics 检测器给出。检测器在独立 venv 里以子进程运行，主流程仍然只依赖 Pillow。规则也与 v10 同形：没有重叠、一致度 < 0.30、≥ 2 个候选的 IoU ≥ 0.30 时送人工；一致度 ≥ 0.85 时保留原框；其余换成检测框。零框任务取置信度最高的检测，没检出或检出多个时送人工。

```powershell
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job8 --geometry yolo `
  --yolo-env D:\GPU-Workspace\Tools\uav_yolo_env `
  --yolo-weights D:\GPU-Workspace\Models\panouav_yolo_track_b\runs\yolo11m_pano448\weights\best.pt `
  --yolo-crop-mode local_crop --yolo-conf 0.25 --yolo-imgsz 448
```

- `local_crop`（默认，与 Track B 的训练方式一致）：围绕每个框取 1.6× 正方形裁剪，缩放到 `imgsz` 再检测，结果映射回原图坐标。零框任务没有参考框，用整图检测。`full`：整图检测。
- 设备沿用 `--sam-device`（auto/cpu/cuda）。**显存互斥**：本机不要和 Basalt 同时运行。

**请勿把这个模式当作自动放行工具。**阈值直接沿用 v10，没有针对 YOLO 重新标定。v11 Track B 在 bench40（n_eval = 32）上用同形规则（local_crop，conf 0.25）的结果是：送人工 34.4%，**自动放行的框里坏框 42.9%（9/21）**，缺陷只抓到 11/20。详见 [`../v11_panouav_qa/results/track_b_yolo11m_report.md`](../v11_panouav_qa/results/track_b_yolo11m_report.md) Eval B；那次「歧义」的判定条件是 IoU > 0，这里是 IoU ≥ 0.30。Track B 在 DUT 上的跨域检出率是 62.5%。它目前适合做快速初筛或给人工提供候选框，自动放行仍需完整的人工分流。实机权重冒烟（使用 PanoUAV `best.pt` 跑 400 张 DUT 测试图零框，`--sam-device cuda`）：10.9 s 跑通退出码 0（`FOUND=192 / REVIEW=208`），子进程与坐标映射已实测验证。

精度研究的完整过程（P2、校准、GrabCut 都未通过确认）见 [`../v6_precision_lab/REPORT.md`](../v6_precision_lab/REPORT.md)。

`run` 的退出码：`0` 跑完并已导出；`10` 在等 local_client 作答；`1` 有调用失败（重跑同一命令即可续跑）；`2` 参数或输入错误。

### 输入约定

| 输入 | 处理方式 |
|---|---|
| 图片目录（可递归） | 同名 `*.json`（X-AnyLabeling / LabelMe）里的矩形框进入**粗框精修**；其他形状原样保留 |
| `--tasks tasks.csv` | 列为 `image,label[,x1,y1,x2,y2][,track_id]`：带坐标的行做精修，不带坐标的行做**零框**（每张图每个类别找一个主实例，与 v3/v4 已验证的协议一致） |
| `--zero-box-classes a,b` | 对**没有任何标注**的图片按这些类别做零框 |
| 视频文件 | 按 `--video-every N`（默认 15）或 `--video-fps` 抽帧到 workdir，视为一条时序序列 |
| `--sequence` | 把每个图片目录当作有序视频帧，启用 v1 中心跳变规则；**默认关闭**，即一批互不相关的图片不会做时序比较 |
| `--route flagged` | 只把带 L1 标签的框送 VLM，省成本；其余标为 `rule_pass_unrefined`。v2 实测规则漏掉 12/25 个缺陷，所以默认用 `all` |

### 无 GT 分流信号（生产环境没有真值，只用模型输出、同图其他标注和几何关系）

| 信号 | 对应的已知风险 |
|---|---|
| `tiny_target`（短边 < 35 px） | v3/v4 实测的精修下界 |
| `center_left_reference` / `matches_other_instance` / `duplicate_of_other_box` | v4 中的拥挤同类实例跳变（如 `VD_0000291`） |
| `low_confidence`、`guardrail_fallback`、`parse_error`、`r2_large_change` | 模型不稳定或输出格式问题 |
| `zero_box_not_found` | 零框拒答或没找到 |
| `temporal_jump` | 序列模式下，用 v1 跳变规则检查最终框 |
| `p0_invalid_geometry` / `out_of_bounds_clamped` | v1 确定性错误 |
| `audit_sample` | 对自动通过的框做随机抽检（默认 15%，`--audit-rate` 可调，取自 v2 建议的 ≥15%） |

这些阈值是配置项，不是调出来的最优值。小样本实测见 [PIPELINE_REPORT.md](PIPELINE_REPORT.md)。

### 输出（全部在 `--workdir` 下）

`run.sqlite`（状态与缓存）· `views/`（发给模型的标尺图；`qwen_native` 用 `views_native/`）· `sam3/` / `yolo/`（几何 worker 的请求与结果）· `queue/round_xxx/`（local_client 匿名队列）· `review/`（验收对比图）· `export/`（X-AnyLabeling JSON、`review_queue.csv`、`_export_manifest.json`）· `report/`（`summary.md`、`boxes.csv`、`stats.json`）。

导出的每个框会在 `description` 里写入结果标签：`[aqe:auto_accepted]`、`[aqe:needs_review(...)]`、`[aqe:audit_sample]`、`[aqe:human_accepted]`、`[aqe:needs_fix]`、`[aqe:human_rejected_original_kept]`、`[aqe:p0_invalid_geometry]`。在 X-AnyLabeling 里打开原图目录，并把标注目录指向 `export/`，就只需要处理标成待复核或需微调的框。

## 测试与演示

```powershell
python -m unittest discover -s v5_prod_pipeline/tests -v      # 62 项，不联网、不需要 Key、不需要 GPU
python v5_prod_pipeline/scripts/01_prepare_coco_demo.py       # 下载约 19 张 COCO val2017 公开图（CC BY 4.0 标注，约 2.7 MB，已 gitignore）
python v5_prod_pipeline/aqe.py run --input v5_prod_pipeline/demo_data/coco/input/images --tasks v5_prod_pipeline/demo_data/coco/input/tasks.csv --workdir v5_prod_pipeline/runs/coco_demo --provider local_client
python v5_prod_pipeline/scripts/02_eval_demo_vs_gt.py --workdir v5_prod_pipeline/runs/coco_demo   # 全部轮次完成后才读 GT
```

单测覆盖：与 v4/v1 的协议一致性；Gemini / OpenAI / Ollama 三种请求格式（本地假服务）；429 重试、400 不重试、Key 脱敏；线程池确实并发执行；缓存续跑零重复调用；local_client 多轮闭环；非法答案拒收；序列模式开关；`--warm-cache`；视频抽帧；导出格式、原件不变、拒绝导出到输入目录；验收台的接口、写回、导出和路径穿越防护；SAM 阶段（E1 路由、与 v7 后处理逐值一致）和关键帧校准（只校准同轨迹 ±16 帧内的超小框、默认关闭、不改变超小目标分流、与 v7 公式一致）；SAM 3 模式（与 v10 规则和 fresh1 决定逐题一致）；`qwen_native`（提示词与视图和 v8 Track D 逐字逐像素一致、0~1000 校验、T = 0.80 护栏、`<think>` 剥离、`reasoning_effort` 与回环免代理、原生 local_client 队列）；YOLO 模式（规则与 SAM 3 规则同阈值时逐题一致、裁剪回映、假 worker 子进程、CLI 参数校验）。

## 局限

- 本仓库没有调用过任何真实付费 API：并发、重试和三种请求格式只在本地假服务上验证过，真实 Key 下的吞吐和限流行为需要你自己跑一次确认。
- 零框每张图每个类别只找一个主实例；多实例检测请接检测器（方向 C）。
- 演示集只有 19 张图、18 个 VLM 框，作答的 VLM 是 Claude（local_client），不能和 v4 的数字直接横比；人工验收字段全部留空。详见 [PIPELINE_REPORT.md](PIPELINE_REPORT.md)。
- 自写代码采用仓库的 MIT 许可；COCO 图片不入库，演示结果只提交数值和文字。
