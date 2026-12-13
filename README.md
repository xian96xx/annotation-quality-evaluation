# 标注质量评测与本地精修流水线（annotation-quality-evaluation）

研究目标框标注质量评测、自动修框、无真值分流与下游检测器收益的公开实验与可运行工具链。项目从长序列跟踪框边界问题（`v1`）演进至全本地双引擎流水线（`v5`–`v12`）；所有实验仅使用公开数据集，不含任何公司数据，也不代表私有生产指标。

> 想直接使用工程工具看 [主流水线快速开始](#直接使用主工具v5_prod_pipeline)；想按版本看所有研究结论和原始报告见 [完整演进与实验证据链（v1–v12）](#完整演进与实验证据链v1v12)。

---

## 核心成果总览

| 方向 | 方法与关键设置 | 核心实测结果 | 详细报告 |
|---|---|---|---|
| **通用多域精修 & 零框**<br>（`v8` Track D1 / D2） | 本地 Basalt `Qwen4-35B-A3B-NVFP4`，单张 512×512 裁切 + 原生 `0–1000` `bbox_2d`（`reasoning_effort=none`）+ `T=0.80` 保好框护栏 | 98 道非超小精修均值 IoU **`0.8794`**（超 Claude 标尺 R1 `+0.0234`，95% CI `[+0.0025, +0.0457]`，`1.12 s/框`）；8 道非超小无人机零框 S1→R1 均值 IoU **`0.8814`**（8/8 ≥ 0.75） | [`track_d_exploration_report.md`](v8_local_vlm/results/track_d_exploration_report.md)<br>[`track_d2_zerobox.md`](v8_local_vlm/results/track_d2_zerobox.md) |
| **360° 夜间全景无人机质检**<br>（`v11` Track B） | 针对 SAM 3 在夜间全景失效的问题，用零泄漏 PanoUAV 序列专训 `448×448 YOLO11m` 检测器 | 未见过的 `bench40`（`n_eval=32`）最好档（`IoU≥0.70`）准确率 **`87.5%`**、缺陷召回 **`80.0%`**、误报 **`0.0%` (0/12)**、**`12.44 ms/帧`**（目前仅作快速初筛/候选，自动放行仍需人工分流） | [`track_b_yolo11m_report.md`](v11_panouav_qa/results/track_b_yolo11m_report.md) |
| **下游检测器端到端收益**<br>（`v12` Track A） | 用 `v5 --protocol qwen_native`（`T=0.80`）自动清洗 1,000 张 70% 合成缺陷的 DUT Anti-UAV 训练集，再用同超参训三组 `YOLO11s` | 清洗使训练标签 IoU `0.6836 → 0.8326`；400 张人工真值测试集上 `mAP50-95` 从 `0.5218 → 0.6875`（Oracle `0.7001`），**Gap Recovery 92.9%**，AP50-95 配对 CI `[+0.1430, +0.1930]`（H1 / H2 双 **PASS**） | [`v12_downstream_eval/REPORT.md`](v12_downstream_eval/REPORT.md) |

**诚实边界提醒**：
- **拥挤同类场景的无真值自动放行尚未攻克**：`v10` 第一/二轮、Track D3 与无框交叉核对 Track D3b 在常规图 `fresh1` 将自动放行坏框率压到 `4.4%`（送人工 `25.4%`），但在 84% 拥挤场景的 `fresh2` 上仍为 `9.1%`（整体判 `FAIL`）；拥挤同类目标现阶段应直接送人工复核。
- **数据局限**：除 `v11`（`bench40` 真实夜间全景标注漂移）外，v4–v10 与 v12 的缺陷框均通过确定性规则合成；`v12` 为单类单目标单随机种子训练（bootstrap 仅反映测试集抽样方差）。

---

## 直接使用主工具：`v5_prod_pipeline`

主流水线（[`v5_prod_pipeline/aqe.py`](v5_prod_pipeline/aqe.py)）**仅依赖 Pillow** 即可完成 L1 几何规则检查、裁剪渲染、VLM 并发/缓存、无 GT 分流、X-AnyLabeling JSON 导出和本地审核台，重型模型通过子进程或本地服务接入，原图与原标注一律只读：

```powershell
pip install -r v5_prod_pipeline/requirements.txt

# 1) 本地大模型自动精修 / 零框（已实测 Basalt Qwen4-35B-A3B，单图原生 0–1000 + T=0.80 护栏）
$env:OPENAI_BASE_URL = "http://127.0.0.1:8080/v1"; $env:OPENAI_API_KEY = "not-needed"
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job_qwen --provider openai --model qwen4-35b-a3b --protocol qwen_native --workers 1

# 2) 零 API 本地客户端模式（导出匿名队列，由人或智能体填写 answers.json 后导入）
python v5_prod_pipeline/aqe.py run    --input D:\data\frames --workdir runs\job_lc
python v5_prod_pipeline/aqe.py import --workdir runs\job_lc --answers runs\job_lc\queue\round_001\answers.json

# 3) 无 LLM 初筛模式（YOLO11 专训检测器或 SAM 3 实例分割 + v10 分流规则；勿与 Basalt 同时占显存）
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job_yolo --geometry yolo --yolo-env D:\GPU-Workspace\Tools\uav_yolo_env --yolo-weights D:\GPU-Workspace\Models\panouav_yolo_track_b\runs\yolo11m_pano448\weights\best.pt

# 启动只看待人工框的本地审核台（http://127.0.0.1:8768），验收后重新导出
python v5_prod_pipeline/aqe.py review --workdir runs\job_qwen
python v5_prod_pipeline/aqe.py export --workdir runs\job_qwen
```

完整 CLI 参数、SAM 2.1 边界贴边、视频序列/关键帧校准及分流信号说明见 [`v5_prod_pipeline/README.md`](v5_prod_pipeline/README.md)。

---

## 完整演进与实验证据链（v1–v12）

**方法**：从 `v7` 开始，重要实验先冻结预注册方案（`PREREG*.md`）再在未见过的新题上运行，结果不论 `PASS` 或 `FAIL` 都如实写入各模块报告，不改写冻结结论。

### v2–v12 实验总表

| 模块 | 回答的问题 | 主要结论 |
|---|---|---|
| [v2_vlm_judge](v2_vlm_judge/README.md) | 大模型能不能判断框好不好 | 看局部裁剪图时召回 56%（14/25），0 误报；只看整图时 24% |
| [v3_auto_refine](v3_auto_refine/README.md) | 0–100 标尺精修和零框找目标 | 见模块说明 |
| [v4_multi_dataset_bench](v4_multi_dataset_bench/README.md) | 在 5 个公开数据集的合成缺陷上，大模型修框效果如何 | 平均 IoU 0.636 → 0.820；会改坏部分好框（好框从 1.0 降到 0.919） |
| [v5_prod_pipeline](v5_prod_pipeline/README.md) | 端到端流水线：规则筛查、精修、零框、分流、审核 | 支持 `local_client` / Ollama / 云 API；已接入 `--protocol qwen_native`（Basalt Qwen4，19 张 COCO 演示图精修 IoU `0.6391 → 0.8274`，零框 4/4 命中 `0.8637`）与 `--geometry yolo`（已接真实权重跑通 400 张 DUT 零框冒烟，10.9 s） |
| [v6_precision_lab](v6_precision_lab/REPORT.md) | 能不能把精度再往上提 | 没有一个方案被确认有效；目标清晰时上限约 0.91 |
| [v7_sam_refine](v7_sam_refine/REPORT.md) | 大模型修框之后再接 SAM 2.1 贴边 | COCO 留出集上提升 0.027（95% CI `[+0.011, +0.044]`），无人机上不显著；另有关键帧校准的结果，见报告 |
| [v8_local_vlm](v8_local_vlm/REPORT.md) | 本地模型能不能替代 Claude 作答 | **标尺协议下不能**（冻结结论）：Gemma 4、Qwen 的平均 IoU 是 0.48–0.63，Claude 是 0.856；本地模型读不准画在图上的标尺坐标 |
| [v9_sam3_geometry](v9_sam3_geometry/REPORT.md) | 不用大模型，只用 SAM 3 修框 | 0.833，和 Claude 单独修框（0.856）统计上分不出高下，但没达到 Claude + SAM（0.881）的线 |
| [v10_triage](v10_triage/REPORT.md) | 不用真值，决定哪些框送人工 | 在新题上，人工只审 13%，大错抓到 11/13；自动通过的框里坏框 7.6%，没达到预注册的 5% |
| [v11_panouav_qa](v11_panouav_qa/REPORT.md) | 真实全景无人机漂移上，SAM 3 + 本地 Gemma 4 + PVR/CTM/GTS 能否闭环质检 | 40 帧（28 条 PanoUAV 序列，全量人工真值）三条预注册判定全 `FAIL`：SAM 3 文本提示 `"drone"` 在真实全景下 `96.9%` 送人工；本地 `gemma4:12b` 干净双栏单帧准确率 `75.0%`，但在 5 区复合图上误报率升至 `83.3%`；强模型用 `pvr_ctm_gts` 将误报从 `25.0%` 降至 `8.3%`（高仰角/接缝 `6/6`），但召回仅 `55.0%` |
| [v12_downstream_eval](v12_downstream_eval/REPORT.md) | 用 v5 清洗脏标签后，下游 YOLO11s 的 mAP 会不会变好（DUT，dirty / 清洗 / 真值三组） | 1000 张 train（70% 合成缺陷）清洗 IoU `0.6836 → 0.8326`；400 张 test 上 `mAP50-95` 从 `0.5218 → 0.6875`（Oracle `0.7001`），**Gap Recovery 92.9%**，AP50-95 配对差 `+0.1703`（CI `[+0.1430, +0.1930]`），H1/H2 双 **PASS** |

**本地双引擎补充研究（Track D / B，只新增结果文件，上表历史结论和各冻结 `REPORT.md` 不改）**
- **v8 Track D1 / D2**：本地 Qwen4-35B-A3B（Basalt）改用单图 + 原生 0–1000 坐标并关闭思考后，98 道精修题均值 IoU `0.8692`，加 `T=0.80` 保好框护栏后达 **`0.8794`**（比 Claude 标尺 R1 高 `+0.0234`，95% CI `[+0.0025, +0.0457]`）；无人机零框 8 题为 **`0.8814`**。见 [`track_d_exploration_report.md`](v8_local_vlm/results/track_d_exploration_report.md)。
- **v10 Track D3 / D3b**：D3 给 Qwen4 看画着 SAM 3 红框的图复核，有锚定效应，坏框率仅从 `7.6%` 降到 `7.2–7.3%`；**Track D3b**（不画框、独立定位，见 [`track_d3b_boxless_crosscheck.md`](v10_triage/results/track_d3b_boxless_crosscheck.md)）将 `fresh1` 自动放行坏框率压到 **`4.4% (6/135)`**（送人工 `25.4%`），但以拥挤场景为主的 `fresh2`（44 题）仍为 **`9.1% (2/22)`**（送人工 `50.0%`），按预注册条件整体判 **`FAIL`**。
- **v11 Track D4 / B**：在 `bench40` 上，Qwen4 原生定位准确率为 `75.0%`；专用 `YOLO11m`（PanoUAV 裁剪图，与 `bench40` 零泄漏）在 `IoU≥0.70` 档位达到 **`87.5%`** 准确率、误报 **`0/12`**、速度 **`12.44 ms/帧`**，但套用 v10 同形分流规则时自动放行坏框率为 `42.9%`，暂仅用于初筛/候选。见 [`track_b_yolo11m_report.md`](v11_panouav_qa/results/track_b_yolo11m_report.md)。

---

### v1 起源：长序列标注质量评测（`tracking-case` / `frameguard-case`）

用公开无人机视频分析自动跟踪框的边界问题，并检查 FrameGuard 规则质检的覆盖范围。项目关注**测试设计、人工复核与问题分析**；实验不代表生产准确率。

![公开样本：绿色是数据集参考框，红色是定制跟踪器结果](tracking-case/reports/usc_worker_comparison.jpg)

*图像：USC MCL Drone Dataset，© 2019 University of Southern California；为裁剪叠框衍生图，[来源及许可](tracking-case/THIRD_PARTY_LICENSES.md)。仓库不含公司图片、视频、标注或私有配置。*

#### 问题和方法

长序列用少量关键帧生成中间帧时，边界可能漏包或过宽。规则可以检查越界等错误，但不能保证框贴合目标。评测应把**自动结果**和**质检覆盖**分开看。

```mermaid
flowchart LR
 A[公开连续帧] --> B[关键帧跟踪]
 B --> C[留出帧对照]
 B --> D[FrameGuard 规则检查]
 C --> E[人工复核与改进尝试]
 D --> E
```

- **数据**：USC MCL 公开数据的两段视频，每段取 61 张连续帧；数据集每 15 帧提供一个参考框。
- **跟踪对照**：首段分别使用 2 个和 3 个关键帧，第 16、46 帧留出检查；第二段用于检查候选规则。
- **质量检查**：将跟踪结果输入 FrameGuard，区分规则无告警与边界已经确认准确。
- **人工复核**：项目使用者对首段 3 张公开叠框图反馈了左侧漏包或上方过宽；其余复核项仍待判断。

#### 发现与改进结果

| 观察 | 结果及解释 |
|---|---|
| 两个留出帧的跟踪结果 | 两关键帧 IoU 为 **0.7528 / 0.7729**；三关键帧为 **0.7564 / 0.7812**。只说明这两个帧与数据集参考框的几何重合程度。 |
| FrameGuard 规则 | 两组首段跟踪结果各 61 帧均无告警；规则不验证目标边界贴合，**无告警不等于标注准确**。 |
| 高度收缩候选规则 | 首段三关键帧设置提示 **53/58** 个可检查帧；固定规则后在第二段提示 **52/58**。提示过多，暂不建议作为默认规则。 |
| 单边候选 | 针对反馈分别尝试左边扩展和上边收缩。使用者在第三帧两个上边候选中认为一个相对更合适；前两帧新候选尚未逐张确认。第二段压力检查未支持自动推广。 |

IoU 是框交集面积除以并集面积；**53/58 等是提示比例，不是误报率或召回率**。参考框未经过本项目独立双人复核，也没有完整逐帧真值。第三帧候选按单人反馈选出，不能代表其他场景。

#### v1 证据与本地复现

- [真实跟踪实验：设置、结果和局限](tracking-case/TRACKING_EXPERIMENT.md)
- [6 帧复核表、候选规则和不利结果](tracking-case/REVIEW_AND_EXPERIMENT.md)
- [单边候选及使用者反馈](tracking-case/EDGE_REFINEMENT_REPORT.md)
- [第二段公开序列检查](tracking-case/SECOND_SEQUENCE_REPORT.md)
- [FrameGuard：规则检查与覆盖边界](frameguard-case/PUBLIC_SAMPLE_REPORT.md)

Python 3.10+，仅用标准库。以下命令从公开数据包按需获取参考文件、验证哈希并复现**独立线性插值计算**（不会下载原图，完整定制工作器/SAM 权重/原 FrameGuard 引擎未随仓库分发）：

```bash
cd tracking-case
python fetch_public_reference.py
python public_study.py --annotation local/usc_groundtruth_rect.txt --out reports/public_comparison.csv
python -m unittest discover -s tests -v
```

另可在 `frameguard-case/` 运行 `python -m unittest discover -s tests -v`。

---

## 全仓库测试、数据声明、分工与许可

- **测试**：在各模块目录（或仓库根目录对 `v2`–`v12` 指定 `<module>/tests`）运行 `python -m unittest discover -s tests`。
- **数据边界**：只用公开数据（COCO 2017 val、DUT Anti-UAV、USC MCL Drone、PanoUAV 公开测试评估边界），原图、数据集、模型权重与运行目录不进仓库，不含任何公司数据。
- **局限**：v2–v7 的云端/客户端作答方不等同于可部署本地模型；除 `v11` 外大多数缺陷为合成缺陷，上述指标不能直接等同于真实业务人工耗时节省。
- **分工**：使用者提出研究问题、保密约束、真实复核与方向决策；代码实现、实验运行与文档整理由 AI 编码助手协助完成。详细贡献按实际情况说明，不将 AI 辅助代码表述为全部独立研发。
- **许可**：自写代码和文档采用 [MIT](LICENSE)；USC 图像及衍生图遵循 [USC 数据许可](tracking-case/THIRD_PARTY_LICENSES.md)，不由本仓库重新授权；上游软件与模型权重未随仓库分发。[公开前检查记录](PUBLICATION_CHECKLIST.md)。
