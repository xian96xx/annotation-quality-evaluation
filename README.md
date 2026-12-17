<div align="center">

# Annotation Quality Evaluation

**面向目标检测标注的质量评测、全本地自动精修与下游 mAP 闭环**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](v5_prod_pipeline/requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)
[![Local GPU](https://img.shields.io/badge/Local%20GPU-RTX%205060%20Ti%2016GB-76B900?logo=nvidia&logoColor=white)](#核心结论与实测总览)
[![v12 Gap Recovery](https://img.shields.io/badge/v12%20Gap%20Recovery-92.9%25-10B981)](v12_downstream_eval/REPORT.md)
[![Benchmark](https://img.shields.io/badge/Protocol-Pre--registered-6366F1)](#完整演进矩阵v1v12)

[核心结论](#核心结论与实测总览) · [系统架构](#生产系统架构v5_prod_pipeline) · [快速上手](#30-秒快速上手) · [v1–v12 演进](#完整演进矩阵v1v12) · [边界与许可](#数据边界分工与许可)

</div>

---

## 核心结论与实测总览

本项目从“长序列跟踪框边界不贴合、规则无告警不等于准确”（`v1`）出发，经过 12 轮严格**先写预注册（`PREREG*.md`）再在未见数据上验证**的迭代，跑通了零云端 API、可全部运行在单张消费级显卡（RTX 5060 Ti 16GB）上的**双引擎标注精修与质检方案**：

> [!IMPORTANT]
> **四条直接结论（全部基于公开数据集实测，含成功与失败边界）**
> 1. **本地 35B 多模态模型精修已显著超越云端标尺基线**：去掉左右拼图与图上标尺，改用单张 `512×512` 1.6× 裁切图 + 原生 `0–1000` 坐标（Basalt `Qwen4-35B-A3B`，关思考）并配合 `T=0.80` 保好框护栏，在 `v8` 98 题上均值 IoU 达到 **`0.8794`**，比历史 Claude R1 高 `+0.0234`（95% CI `[+0.0025, +0.0457]`，`1.12 s/框`）；无人机零框定位 8/8 全部命中（均值 IoU **`0.8814`**）。
> 2. **清洗脏标能直接兑现为下游检测器 mAP 大幅回升**：在 `v12` 中用 `v5 --protocol qwen_native` 自动清洗 1,000 张含 70% 合成缺陷的 DUT Anti-UAV 训练集（标签均值 IoU `0.6836 → 0.8326`），下游 `YOLO11s` 在 400 张人工真值测试集上的 `mAP50-95` 从 **`0.5218 → 0.6875`**（人工真值上限 `0.7001`，**追回 `92.9%` 差距**），`mAP75` 从 `0.5381 → 0.7867`，配对 bootstrap 差值 `+0.1703`（95% CI `[+0.1430, +0.1930]`），两条预注册判定双 **`PASS`**。
> 3. **极端领域用轻量专训检测器补位，80 FPS 零误报**：真实 360° 夜间全景下通用开放词分割模型 `SAM 3` 失效（`96.9%` 送人工）；改用零泄漏 PanoUAV 序列专训 `448×448 YOLO11m`，在未见过的 `bench40` 上达到 **`87.5%`** 准确率、**`80.0%`** 缺陷召回、**`0.0%` (0/12)** 误报与 **`12.44 ms/帧`**。
> 4. **坦诚的失败边界——拥挤同类场景仍应人工复核**：经过 `v10` 两轮、带框交叉核对（D3）与无框独立核对（D3b）四轮验证，在常规单目标集 `fresh1` 上已将自动放行坏框率压到 **`4.4%`**（送人工 `25.4%`），但在 84% 拥挤场景的 `fresh2` 上仍为 **`9.1%`**（整体判 **`FAIL`**）。现阶段拥挤同类目标不应强行自动放行。

<div align="center">

![全本地双引擎核心实测结果总览](docs/results_overview.png)

*图表由 [`docs/render_results_overview.py`](docs/render_results_overview.py) 从仓库已归档结果直接绘制，全部基于公开数据（COCO 2017 val / DUT Anti-UAV / PanoUAV 公开评估集），不含私有数据。*

</div>

| 核心引擎 | 适用场景 | 基准数据集 | 关键实测指标 | 速度 / 成本 | 证据 |
|---|---|---|---|---|---|
| **通用语义精修 & 零框**<br>`v5` `--protocol qwen_native` | 常规多类别粗框修边、冷启动零框定位、批量数据集清洗 | `v8` 98 题（COCO + DUT）<br>`v8` 无人机零框 8 题 | 精修 IoU `0.6345 →` **`0.8794`**（超 Claude R1）<br>零框 `8/8` ≥ 0.75，均值 **`0.8814`** | `1.12 s/框`<br>零 API 费用 | [`track_d_exploration_report.md`](v8_local_vlm/results/track_d_exploration_report.md)<br>[`track_d2_zerobox.md`](v8_local_vlm/results/track_d2_zerobox.md) |
| **特定领域高速初筛**<br>`v5` `--geometry yolo` | 夜间暗光、全景局部微弱尾灯、高吞吐初筛 | `v11` `bench40` 真实夜间全景（`n_eval=32`，零泄漏） | 准确率 **`87.5%`** · 召回 **`80.0%`**<br>误报 **`0.0%` (0/12)** · `F1 = 0.889` | **`12.44 ms/帧`**<br>（~80 FPS） | [`track_b_yolo11m_report.md`](v11_panouav_qa/results/track_b_yolo11m_report.md) |
| **下游模型收益闭环**<br>`v12` Track A 清洗对比 | 验证自动修框是否真正提升下游训练检测器精度 | DUT Anti-UAV（1000 train / 200 val / 400 test） | `mAP50-95`: `0.5218 →` **`0.6875`**（上限 `0.7001`）<br>**Gap Recovery `92.9%`** · H1/H2 **PASS** | 全本地跑完<br>（清洗 + 训练） | [`v12_downstream_eval/REPORT.md`](v12_downstream_eval/REPORT.md) |

---

## 生产系统架构（`v5_prod_pipeline`）

整套能力已集成在 [`v5_prod_pipeline`](v5_prod_pipeline/README.md) 中：核心调度**仅依赖 Pillow** 即可运行，支持原图只读保护、`run.sqlite` 内容寻址断点续跑、X-AnyLabeling 进出口及本地审核台；重型视觉引擎（Basalt / Ollama / YOLO11 / SAM 2.1 / SAM 3）全部松耦合或子进程隔离，按显存互斥设计。

```mermaid
flowchart LR
  IN["图片目录 / 视频 / tasks.csv<br/>（含 X-AnyLabeling JSON，原件只读）"] --> L1["L1 确定性几何规则<br/>无效几何→P0 · 越界裁剪 · 超小/跳变标记"]
  L1 -->|通用语义精修 / 零框| VLM["Qwen4 原生 0–1000（--protocol qwen_native）<br/>单图 512×512 · 关思考 · T=0.80 保好框护栏"]
  L1 -->|高速专域初筛| GEO["专用检测器 / 分割（--geometry yolo / sam3）<br/>子进程隔离环境 · v10 规则路由"]
  L1 -->|传统双栏标尺| RULER["0–100 标尺 + 可选 SAM 2.1 贴边<br/>（local_client / Ollama / 云 API）"]
  VLM & GEO & RULER --> TRIAGE["GT-free 风险分流（含 15% 抽检）<br/>超小目标 · 拥挤跳变 · 低一致度"]
  TRIAGE -->|自动通过| EXP["导出 X-AnyLabeling JSON<br/>（写入独立 export/ 目录）"]
  TRIAGE -->|待人工复核| WB["本地审核台 :8768<br/>1/Space 采纳 · 2 微调 · 3 保留原框"] --> EXP
```

---

## 30 秒快速上手

```powershell
pip install -r v5_prod_pipeline/requirements.txt

# 1）本地 Basalt Qwen4 自动精修 / 零框（推荐：单图原生 0–1000 + T=0.80 护栏，自动绕过桌面代理）
$env:OPENAI_BASE_URL = "http://127.0.0.1:8080/v1"; $env:OPENAI_API_KEY = "not-needed"
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job_qwen --provider openai --model qwen4-35b-a3b --protocol qwen_native --workers 1

# 2）零 API 本地客户端模式（导出匿名队列 -> 任意看图客户端作答 -> 导入继续）
python v5_prod_pipeline/aqe.py run    --input D:\data\frames --workdir runs\job_lc
python v5_prod_pipeline/aqe.py import --workdir runs\job_lc --answers runs\job_lc\queue\round_001\answers.json

# 3）专域轻量 YOLO 初筛模式（仅初筛与候选生成；Basalt 与 YOLO 请勿同时占显存）
python v5_prod_pipeline/aqe.py run --input D:\data\frames --workdir runs\job_yolo --geometry yolo --yolo-env D:\GPU-Workspace\Tools\uav_yolo_env --yolo-weights D:\GPU-Workspace\Models\panouav_yolo_track_b\runs\yolo11m_pano448\weights\best.pt

# 打开仅列出待人工框的本地审核台（http://127.0.0.1:8768），验收后重新导出
python v5_prod_pipeline/aqe.py review --workdir runs\job_qwen
python v5_prod_pipeline/aqe.py export --workdir runs\job_qwen
```

> [!NOTE]
> 更多参数细节（视频抽帧、`--sequence` 时序跳变、SAM 2.1 贴边与人工关键帧校准、分流信号定义与冒烟实测）请参阅 [`v5_prod_pipeline/README.md`](v5_prod_pipeline/README.md)。

---

## 完整演进矩阵（v1–v12）

每一阶段均位于独立目录，保留完整脚本、配置与冻结的原始结论（`REPORT.md` 不随新探索篡改）：

| 阶段 | 研究问题 | 核心结果 | 状态 | 入口 |
|---|---|---|---|---|
| **v1** | 长序列跟踪框边界误差与规则质检边界 | 证明 FrameGuard 无告警 ≠ 边界贴边；揭示关键帧留出帧偏差 | 冻结 | [tracking-case](tracking-case/TRACKING_EXPERIMENT.md) · [frameguard-case](frameguard-case/PUBLIC_SAMPLE_REPORT.md) |
| **v2** | VLM 能否判断框的质量 | 局部裁剪召回 56%（14/25，0 误报），整图仅 24% | 冻结 | [`v2_vlm_judge`](v2_vlm_judge/README.md) |
| **v3–v4** | 0–100 标尺修框与 5 数据集跨领域评测 | 均值 IoU `0.636 → 0.820`，但会误伤部分原本好框（`1.0 → 0.919`） | 冻结 | [`v4_multi_dataset_bench`](v4_multi_dataset_bench/README.md) |
| **v5** | 端到端规则 + VLM/几何 + 分流 + 审核台 | 已集成 `--protocol qwen_native`（COCO 演示 `0.6391 → 0.8274`）与 `--geometry yolo`（400 帧 DUT `10.9 s` 跑通） | **主工具** | [`v5_prod_pipeline`](v5_prod_pipeline/README.md) |
| **v6** | 二次采样、校准等精度上限探索 | 多个方案未通过确认；目标清晰时上限约 `0.91` | 冻结（未过） | [`v6_precision_lab`](v6_precision_lab/REPORT.md) |
| **v7** | VLM 修框后接 SAM 2.1 边界贴边与关键帧校准 | COCO `+0.027` IoU；超小目标关键帧口径对齐 `+0.119` | 冻结（部分过） | [`v7_sam_refine`](v7_sam_refine/REPORT.md) |
| **v8** | 本地模型能否替代 Claude | 原标尺协议下 **不能**（`0.48–0.63` vs `0.856`）；**Track D1/D2 改单图原生 `0–1000` + `T=0.80` 护栏后反超达 `0.8794`** | 原报告冻结 / **D1-D2 PASS** | [`v8_local_vlm`](v8_local_vlm/REPORT.md) · [`Track D`](v8_local_vlm/results/track_d_exploration_report.md) |
| **v9** | 不用大模型，纯 SAM 3 修框 | 常规集 `0.833`，未及 `Claude + SAM 2.1`（`0.881`） | 冻结 | [`v9_sam3_geometry`](v9_sam3_geometry/REPORT.md) |
| **v10** | 无真值分流能否把自动放行坏框率压到 `< 5%` | SAM 3 基线 `7.6%`；SAM 2.1 复核、带框 Qwen4（D3）均有锚定偏置；无框 D3b 将 `fresh1` 压到 **`4.4%`**，但 `fresh2` 仍 `9.1%` | **FAIL**（拥挤未破） | [`v10_triage`](v10_triage/REPORT.md) · [`D3b`](v10_triage/results/track_d3b_boxless_crosscheck.md) |
| **v11** | 真实 360° 夜间全景无人机质检（`bench40`） | 历史三条预注册全 **FAIL**（SAM 3 96.9% 送人工）；**Track B 专训 YOLO11m 达 `87.5%` 准确率 / `0%` 误报 / `12.4 ms`** | 原报告冻结 / **Track B 突破** | [`v11_panouav_qa`](v11_panouav_qa/REPORT.md) · [`Track B`](v11_panouav_qa/results/track_b_yolo11m_report.md) |
| **v12** | 自动清洗脏标对下游检测器 mAP 的真实收益 | DUT 1,000 张脏标清洗后，下游 `YOLO11s` 测试集 `mAP50-95` `0.5218 → 0.6875`，**Gap Recovery `92.9%`** | **H1 / H2 PASS** | [`v12_downstream_eval`](v12_downstream_eval/REPORT.md) |

---

## 历史背景与本地验证明细

<details>
<summary>展开查看：v1 起源实验（tracking-case / frameguard-case 示例图、发现与本地复现命令）</summary>

用公开无人机视频分析自动跟踪框的边界问题，并检查 FrameGuard 规则质检的覆盖范围。项目关注**测试设计、人工复核与问题分析**；实验不代表生产准确率。

![公开样本：绿色是数据集参考框，红色是定制跟踪器结果](tracking-case/reports/usc_worker_comparison.jpg)

*图像：USC MCL Drone Dataset，© 2019 University of Southern California；为裁剪叠框衍生图，[来源及许可](tracking-case/THIRD_PARTY_LICENSES.md)。仓库不含公司图片、视频、标注或私有配置。*

```mermaid
flowchart LR
 A[公开连续帧] --> B[关键帧跟踪]
 B --> C[留出帧对照]
 B --> D[FrameGuard 规则检查]
 C --> E[人工复核与改进尝试]
 D --> E
```

| 观察 | 结果及解释 |
|---|---|
| 两个留出帧的跟踪结果 | 两关键帧 IoU 为 **0.7528 / 0.7729**；三关键帧为 **0.7564 / 0.7812**。只说明这两个帧与数据集参考框的几何重合程度。 |
| FrameGuard 规则 | 两组首段跟踪结果各 61 帧均无告警；规则不验证目标边界贴合，**无告警不等于标注准确**。 |
| 高度收缩候选规则 | 首段三关键帧设置提示 **53/58** 个可检查帧；固定规则后在第二段提示 **52/58**。提示过多，暂不建议作为默认规则。 |
| 单边候选 | 针对反馈分别尝试左边扩展和上边收缩。使用者在第三帧两个上边候选中认为一个相对更合适；前两帧新候选尚未逐张确认。第二段压力检查未支持自动推广。 |

- [真实跟踪实验：设置、结果和局限](tracking-case/TRACKING_EXPERIMENT.md)
- [6 帧复核表、候选规则和不利结果](tracking-case/REVIEW_AND_EXPERIMENT.md)
- [单边候选及使用者反馈](tracking-case/EDGE_REFINEMENT_REPORT.md)
- [第二段公开序列检查](tracking-case/SECOND_SEQUENCE_REPORT.md)
- [FrameGuard：规则检查与覆盖边界](frameguard-case/PUBLIC_SAMPLE_REPORT.md)

**v1 独立线性插值复现**（Python 3.10+ 仅用标准库；完整定制跟踪工作器、SAM 权重与原 FrameGuard 引擎未随仓库分发）：

```bash
cd tracking-case
python fetch_public_reference.py
python public_study.py --annotation local/usc_groundtruth_rect.txt --out reports/public_comparison.csv
python -m unittest discover -s tests -v
```

另可在 `frameguard-case/` 运行 `python -m unittest discover -s tests -v`。

</details>

<details>
<summary>展开查看：全仓库单元测试运行命令</summary>

```powershell
# 各模块单元测试均独立运行，不依赖网络与私有数据
python -m unittest discover -s v5_prod_pipeline/tests -v
python -m unittest discover -s v8_local_vlm/tests -v
python -m unittest discover -s v10_triage/tests -v
python -m unittest discover -s v11_panouav_qa/tests -v
python -m unittest discover -s v12_downstream_eval/tests -v
```

</details>

---

## 数据边界、分工与许可

- **公开数据边界**：全仓库仅使用公开数据集（COCO 2017 val、DUT Anti-UAV、USC MCL Drone、PanoUAV 公开评估集）与公开评测结果文本；原图、数据集、模型权重与本地运行缓存不进仓库，**不含任何公司数据**。
- **研究局限**：v2–v7 的客户端/云端作答结果不等同于可部署本地模型；除 `v11` 外多数坏框由规则合成，上述指标不能直接等同于真实产线人工耗时节省。
- **分工说明**：使用者提出研究问题、保密与评测约束、人工复核及关键方向决策；代码实现、实验运行与报告整理由 AI 编码助手协助完成（详情见各阶段报告）。
- **开源与第三方许可**：自写代码与文档采用 [MIT](LICENSE)；USC 图像及衍生图遵循 [USC 数据许可](tracking-case/THIRD_PARTY_LICENSES.md)，不由本仓库重新授权；上游工具与模型权重各自遵循其原协议。[公开前检查记录](PUBLICATION_CHECKLIST.md)。
