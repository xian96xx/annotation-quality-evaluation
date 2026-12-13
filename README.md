# 长序列标注质量评测

用公开无人机视频分析自动跟踪框的边界问题，并检查 FrameGuard 规则质检的覆盖范围。项目关注**测试设计、人工复核与问题分析**；实验不代表生产准确率。

![公开样本：绿色是数据集参考框，红色是定制跟踪器结果](tracking-case/reports/usc_worker_comparison.jpg)

*图像：USC MCL Drone Dataset，© 2019 University of Southern California；为裁剪叠框衍生图，[来源及许可](tracking-case/THIRD_PARTY_LICENSES.md)。仓库不含公司图片、视频、标注或私有配置。*

> v1 之后的 v2–v10 实验（大模型辅助修框、SAM 贴边、本地模型评测、SAM 3 与分流规则）见文末 [后续实验](#后续实验)。

## 问题和方法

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

## 发现与改进结果

| 观察 | 结果及解释 |
|---|---|
| 两个留出帧的跟踪结果 | 两关键帧 IoU 为 **0.7528 / 0.7729**；三关键帧为 **0.7564 / 0.7812**。只说明这两个帧与数据集参考框的几何重合程度。 |
| FrameGuard 规则 | 两组首段跟踪结果各 61 帧均无告警；规则不验证目标边界贴合，**无告警不等于标注准确**。 |
| 高度收缩候选规则 | 首段三关键帧设置提示 **53/58** 个可检查帧；固定规则后在第二段提示 **52/58**。提示过多，暂不建议作为默认规则。 |
| 单边候选 | 针对反馈分别尝试左边扩展和上边收缩。使用者在第三帧两个上边候选中认为一个相对更合适；前两帧新候选尚未逐张确认。第二段压力检查未支持自动推广。 |

IoU 是框交集面积除以并集面积；**53/58 等是提示比例，不是误报率或召回率**。参考框未经过本项目独立双人复核，也没有完整逐帧真值。第三帧候选按单人反馈选出，不能代表其他场景。

## 查看证据

- [真实跟踪实验：设置、结果和局限](tracking-case/TRACKING_EXPERIMENT.md)
- [6 帧复核表、候选规则和不利结果](tracking-case/REVIEW_AND_EXPERIMENT.md)
- [单边候选及使用者反馈](tracking-case/EDGE_REFINEMENT_REPORT.md)
- [第二段公开序列检查](tracking-case/SECOND_SEQUENCE_REPORT.md)
- [FrameGuard：规则检查与覆盖边界](frameguard-case/PUBLIC_SAMPLE_REPORT.md)

## 本地运行与复现边界

Python 3.10+，仅用标准库。以下命令从公开数据包按需获取一个参考文件，验证哈希，并复现**独立线性插值计算**：

```bash
cd tracking-case
python fetch_public_reference.py
python public_study.py --annotation local/usc_groundtruth_rect.txt --out reports/public_comparison.csv
python -m unittest discover -s tests -v
```

文件写入被忽略的 `local/`，不会下载原图；远端不支持 HTTP Range 或数据版本变化时会停止。另可在 `frameguard-case/` 运行 `python -m unittest discover -s tests -v`。

**仓库不包含定制跟踪工作器、SAM 权重或原 FrameGuard 引擎，不能仅凭仓库复跑完整真实跟踪实验。** 实验使用本机定制版工作器，不代表 X-AnyLabeling 官方原版，也没有 GUI 端到端验收。两段来自同一数据集，不能推断真实业务效果、整体准确率或人工耗时节省。

## 分工与许可

使用者提出评测与保密要求，复核了 3 张公开样本并反馈边界问题；Codex 协助代码实现、实验运行、结果整理和文档。详细贡献应按实际情况说明，不应把 AI 辅助代码表述成全部独立研发。

自写代码和文档采用 [MIT](LICENSE)；USC 图像及衍生图遵循 [USC 数据许可](tracking-case/THIRD_PARTY_LICENSES.md)，不由本仓库重新授权。上游软件、原项目和模型未随仓库分发。[公开前检查记录](PUBLICATION_CHECKLIST.md)。

## 后续实验

v1 之后，研究问题变成：能不能用多模态大模型和视觉模型代替人工拉框，并让人工只审少数框。每一版是一个独立目录，不改动前面的模块；结论以各模块的报告为准。

| 模块 | 回答的问题 | 主要结论 |
|---|---|---|
| [v2_vlm_judge](v2_vlm_judge/README.md) | 大模型能不能判断框好不好 | 看局部裁剪图时召回 56%（14/25），0 误报；只看整图时 24% |
| [v3_auto_refine](v3_auto_refine/README.md) | 0–100 标尺精修和零框找目标 | 见模块说明 |
| [v4_multi_dataset_bench](v4_multi_dataset_bench/README.md) | 在 5 个公开数据集的合成缺陷上，大模型修框效果如何 | 平均 IoU 0.636 → 0.820；会改坏部分好框（好框从 1.0 降到 0.919） |
| [v5_prod_pipeline](v5_prod_pipeline/README.md) | 端到端流水线：规则筛查、精修、零框、分流、审核 | 作答方可以是本机客户端、Ollama 本地模型，或可选的云端 API；已接入 `--protocol qwen_native`（Basalt Qwen4，19 张 COCO 演示图精修 IoU `0.6391 → 0.8274`，零框 4/4 命中 `0.8637`）与 `--geometry yolo`（已接真实权重跑通 400 张 DUT 零框冒烟，10.9 s） |
| [v6_precision_lab](v6_precision_lab/REPORT.md) | 能不能把精度再往上提 | 没有一个方案被确认有效；目标清晰时上限约 0.91 |
| [v7_sam_refine](v7_sam_refine/REPORT.md) | 大模型修框之后再接 SAM 2.1 贴边 | COCO 留出集上提升 0.027（95% CI [+0.011, +0.044]），无人机上不显著；另有关键帧校准的结果，见报告 |
| [v8_local_vlm](v8_local_vlm/REPORT.md) | 本地模型能不能替代 Claude 作答 | 不能。Gemma 4、Qwen 的平均 IoU 是 0.48–0.63，Claude 是 0.856；本地模型读不准画在图上的标尺坐标 |
| [v9_sam3_geometry](v9_sam3_geometry/REPORT.md) | 不用大模型，只用 SAM 3 修框 | 0.833，和 Claude 单独修框（0.856）统计上分不出高下，但没达到 Claude + SAM（0.881）的线 |
| [v10_triage](v10_triage/REPORT.md) | 不用真值，决定哪些框送人工 | 在新题上，人工只审 13%，大错抓到 11/13；自动通过的框里坏框 7.6%，没达到预注册的 5% |
| [v11_panouav_qa](v11_panouav_qa/REPORT.md) | 真实全景无人机漂移上，SAM 3 + 本地 Gemma 4 + PVR/CTM/GTS 能否闭环质检 | 40 帧（28 条 PanoUAV 序列，全量人工真值）三条预注册判定全 `FAIL`：SAM 3 文本提示 `"drone"` 在真实全景下 `96.9%` 送人工；本地 `gemma4:12b` 干净双栏单帧准确率 `75.0%`，但在 5 区复合图上误报率升至 `83.3%`；强模型用 `pvr_ctm_gts` 将误报从 `25.0%` 降至 `8.3%`（高仰角/接缝 `6/6`），但召回仅 `55.0%` |
| [v12_downstream_eval](v12_downstream_eval/REPORT.md) | 用 v5 清洗脏标签后，下游 YOLO11s 的 mAP 会不会变好（DUT，dirty / 清洗 / 真值三组） | 1000 张 train（70% 合成缺陷）清洗 IoU `0.6836 → 0.8326`；400 张 test 上 `mAP50-95` 从 `0.5218 → 0.6875`（Oracle `0.7001`），**Gap Recovery 92.9%**，AP50-95 配对差 `+0.1703`（CI `[+0.1430, +0.1930]`），H1/H2 双 **PASS** |

**本轮本地双引擎进展（Track D / B，2026-12-12；只新增结果文件，上表历史结论和各 `REPORT.md` 不改）**
- **v8 Track D**：本地 Qwen4-35B-A3B（Basalt）改用单图 + 原生 0–1000 坐标并关闭思考后，98 道精修题均值 IoU 0.8692。加 T=0.80 保好框护栏后为 0.8794，比 Claude 标尺 R1 高 +0.0234（95% CI [+0.0025, +0.0457]）。无人机零框 8 题为 0.8814。上表 v8「本地模型不能替代」的结论只适用于标尺协议。见 [`track_d_exploration_report.md`](v8_local_vlm/results/track_d_exploration_report.md)。
- **v10 Track D3 / D3b**：D3 给 Qwen4 看画着 SAM 3 红框的图复核，有锚定效应，坏框率仅从 7.6% 降到 7.2–7.3%；**Track D3b**（不画框、独立定位，见 [`track_d3b_boxless_crosscheck.md`](v10_triage/results/track_d3b_boxless_crosscheck.md)）将 fresh1 自动放行坏框率压到 **4.4% (6/135)**（送人工 25.4%），但以拥挤场景为主的 fresh2（44 题）仍为 **9.1% (2/22)**（送人工 50.0%），按预注册条件整体判 **FAIL**。
- **v11 Track D4 / B**：在 bench40 上，Qwen4 用原生坐标独立定位的准确率是 75.0%。专用 YOLO11m（PanoUAV 裁剪图，与 bench40 零泄漏）在网格里最好的一档（IoU ≥ 0.70）准确率 87.5%、误报 0/12，速度 12.44 ms/帧。但用 v10 同形分流规则时，自动通过的框里坏框达 42.9%，所以还不能用于自动放行。见 [`track_b_yolo11m_report.md`](v11_panouav_qa/results/track_b_yolo11m_report.md)。

**方法**：从 v7 开始，大部分实验先写预注册（`PREREG*.md`），再在没见过的新题上确认，结果不论好坏都按预注册写。

**局限**
- 缺陷是合成的。IoU 是与公开数据集真值的一致度，不是人工验收的准确率。
- v2–v7 的作答方是 Gemini 客户端或 Claude，不是可部署的本地模型。
- 这些结果不能推断真实业务效果，也不能推断人工耗时能省多少。

**数据**：只用公开数据（COCO 2017 val、DUT Anti-UAV、USC MCL Drone）。数据和运行目录不进仓库，不含任何公司数据。

**测试**：在各模块目录下运行 `python -m unittest discover -s tests`。

**分工**：使用者提出研究问题和约束，并做方向决策；代码实现、实验运行和文档由 AI 编码助手协助完成。
