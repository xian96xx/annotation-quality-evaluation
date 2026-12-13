# v11 报告：PanoUAV-AntiUAV-V1 真实漂移基准评测（SAM 3 + 本地 Gemma 4 + PVR/CTM/GTS）

> [!NOTE]
> **数据和作答来源**
> 1. 预注册：[PREREG.md](PREREG.md) 在构建 `bench40` 及运行任何模型/人工标注前冻结；逐帧明细见 [results/bench40_eval.csv](results/bench40_eval.csv)。
> 2. **人工真值**：由项目使用者通过严格盲审复核台（`07_human_gt_workbench.py`，隐藏分组/SAM 3/Gemma 4 结果）完成全部 **40/40** 帧独立定性。其中 `8` 帧在夜间极端模糊/暗光下人眼也无法确认（`unrecognizable`），对照精度分母 `n_eval = 32`（`bad_box: 17, missed_target: 3` 共 20 缺陷帧；`good_box: 10, true_empty: 2` 共 12 有效帧）。
> 3. **硬件与推理来源**：SAM 3（`facebook/sam3`，`bfloat16`，CUDA）与 Ollama `gemma4:12b-it-q4_K_M`（`think=false`）均在本机 RTX 5060 Ti 上运行；`local_client`（`antigravity_client`）以匿名队列看图盲审，盲测靠流程隔离而非物理隔离。

- 总样本：**40 帧**，覆盖 **28 条**不同实拍全景序列
- 分层构成：{'review_segment': 15, 'seam_or_high_elev': 7, 'manual_clean': 10, 'empty_frame': 8}
- 人工真值完成度：**40 / 40**

## 核心结论

1. **所有三条预注册判定均为 `FAIL`（不建议按现有形式将 SAM 3 或 `pvr_ctm_gts` 直接接回 `v5_prod_pipeline` 主流程）**：
   - **`v5 --geometry sam3` 在真实夜间/全景无人机上失效**：文本提示 `"drone"` 在 `full_erp`（`1920×960`）下 37/40 帧未检出匹配目标（`sam3_not_found: 31, zero_box_not_found: 6`），送审率高达 **96.9%（31/32）**，仅放行 1 帧；即便使用去畸变 `local_crop`（`448×448`），送审率仍达 **78.1%（25/32）**，且自动放行的 7 帧里仍有 **28.6%（2/7）** 是坏框。`v10` 在静态 COCO 上 13.3% 的低送审率不能迁移到真实全景无人机视频。
   - **本地 `gemma4:12b` 在干净双栏单帧上可用（75.0%），但 5 区复合图引发严重过拒（误报 83.3%）**：去掉标尺坐标回归后，`gemma4:12b` 在双栏 `baseline` 上取得 **75.0% 准确率**（`75.0%` 缺陷召回、`25.0%` 误报率、`manual_clean` 8/10）；但在 5 区 `pvr_ctm_gts` 复合图 + 四步思维链下，小模型趋于把绝大多数样本判为无效（误报率 `25.0% → 83.3%`），准确率反降至 **65.6%**。
   - **强模型客户端 `pvr_ctm_gts` 的真实收益在于“降误报 + 稳住高仰角/接缝帧”，而非“拉高召回”**：强模型准确率从 `62.5%` 升至 `68.8%`，误报率从 `25.0% (3/12)` 压低到 **`8.3% (1/12)`**（主要靠 PVR 救回仅见绿色尾灯的夜间好框），跨接缝/高仰角透视重投影组实现 **100.0%（6/6）**；但整体缺陷召回停在 `55.0% (11/20)`（漏掉本地窗口外目标的空帧与部分夜间微弱糊影偏移框，McNemar `p=0.5000`）。

## 1. 人工盲审真值分布

- 分布：{'unrecognizable': 8, 'good_box': 10, 'missed_target': 3, 'bad_box': 17, 'true_empty': 2}

## 2. VLM 质检对比（对照人工真值，正类 = 检出缺陷）

| provider | model | variant | n_eval | accuracy | defect_recall | false_alarm | F1 |
|---|---|---|---:|---:|---:|---:|---:|
| `local_client` | `antigravity_client` | `baseline` | 32 | 62.5% | 55.0% (11/20) | 25.0% (3/12) | 0.647 |
| `local_client` | `antigravity_client` | `pvr_ctm_gts` | 32 | 68.8% | 55.0% (11/20) | 8.3% (1/12) | 0.688 |
| `ollama` | `gemma4:12b-it-q4_K_M` | `baseline` | 32 | 75.0% | 75.0% (15/20) | 25.0% (3/12) | 0.789 |
| `ollama` | `gemma4:12b-it-q4_K_M` | `pvr_ctm_gts` | 32 | 65.6% | 95.0% (19/20) | 83.3% (10/12) | 0.775 |

### 配对 McNemar 检验
- `local_client/antigravity_client` (`baseline` vs `pvr_ctm_gts`): pvr_better=2, baseline_better=0, exact McNemar p=0.5000
- `ollama/gemma4:12b-it-q4_K_M` (`baseline` vs `pvr_ctm_gts`): pvr_better=4, baseline_better=7, exact McNemar p=0.5488

### 按样本分层拆分（accuracy）

| provider/model | variant | empty_frame | manual_clean | review_segment | seam_or_high_elev |
|---|---|---:|---:|---:|---:|
| `local_client/antigravity_client` | `baseline` | 40.0% (2/5) | 50.0% (5/10) | 63.6% (7/11) | 100.0% (6/6) |
| `local_client/antigravity_client` | `pvr_ctm_gts` | 40.0% (2/5) | 70.0% (7/10) | 63.6% (7/11) | 100.0% (6/6) |
| `ollama/gemma4:12b-it-q4_K_M` | `baseline` | 40.0% (2/5) | 80.0% (8/10) | 72.7% (8/11) | 100.0% (6/6) |
| `ollama/gemma4:12b-it-q4_K_M` | `pvr_ctm_gts` | 40.0% (2/5) | 40.0% (4/10) | 100.0% (11/11) | 66.7% (4/6) |

## 3. SAM 3 (`v5 --geometry sam3`) 与级联分流结果

### 模式：`full_erp`
- 单跑 `v5 --geometry sam3`：送人工 **96.9%** (31/32)，自动通过里坏框 **0.0%** (0/1)，缺陷抓到率 **20/20**
- 级联 `SAM 3 → local_client/antigravity_client (PVR+CTM+GTS)`：总送人工 **96.9%** (31/32)，自动通过里坏框 **0.0%** (0/1)，缺陷抓到率 **20/20**
- 级联 `SAM 3 → ollama/gemma4:12b-it-q4_K_M (PVR+CTM+GTS)`：总送人工 **96.9%** (31/32)，自动通过里坏框 **0.0%** (0/1)，缺陷抓到率 **20/20**

### 模式：`local_crop`
- 单跑 `v5 --geometry sam3`：送人工 **78.1%** (25/32)，自动通过里坏框 **28.6%** (2/7)，缺陷抓到率 **18/20**
- 级联 `SAM 3 → local_client/antigravity_client (PVR+CTM+GTS)`：总送人工 **84.4%** (27/32)，自动通过里坏框 **20.0%** (1/5)，缺陷抓到率 **19/20**
- 级联 `SAM 3 → ollama/gemma4:12b-it-q4_K_M (PVR+CTM+GTS)`：总送人工 **93.8%** (30/32)，自动通过里坏框 **0.0%** (0/2)，缺陷抓到率 **20/20**

## 4. 预注册判定核对（对照 `PREREG.md`）

- **判定 1（`local_client/antigravity_client`：`pvr_ctm_gts` vs `baseline`）**：缺陷召回 `55.0% → 55.0%`，误报率 `8.3%`（要求 ≤ 15%） → **FAIL**
- **判定 1（`ollama/gemma4:12b-it-q4_K_M`：`pvr_ctm_gts` vs `baseline`）**：缺陷召回 `75.0% → 95.0%`，误报率 `83.3%`（要求 ≤ 15%） → **FAIL**
- **判定 2（本地 `gemma4:12b-it-q4_K_M` 可用性）**：准确率 `75.0% → 65.6%`（要求 ≥ 75% 且高于 baseline） → **FAIL**
- **判定 3（级联 `SAM 3 full_erp → local_client/antigravity_client`）**：自动通过坏框率 `0.0% → 0.0%`（总送审 `96.9%`） → **FAIL**
- **判定 3（级联 `SAM 3 full_erp → ollama/gemma4:12b-it-q4_K_M`）**：自动通过坏框率 `0.0% → 0.0%`（总送审 `96.9%`） → **FAIL**

## 5. 分歧与失效案例解剖

| sample_id | category | human_gt | SAM3_full | Gemma4 (base/pvr) | Client (base/pvr) | human_note |
|---|---|---|---|---|---|---|
| `VID_20260706_152835_292_f000051` | `manual_clean` | `good_box` | `REVIEW` | False / False | True / True | - |
| `VID_20260713_161652_484_f000051` | `manual_clean` | `good_box` | `REVIEW` | True / False | False / False | - |
| `VID_20260714_120505_507_f000551` | `empty_frame` | `missed_target` | `REVIEW` | True / True | True / True | - |
| `VID_20260714_120505_507_f000553` | `empty_frame` | `missed_target` | `REVIEW` | True / False | True / True | - |
| `VID_20260723_192626_011_f000326` | `seam_or_high_elev` | `good_box` | `REVIEW` | True / False | True / True | - |
| `VID_20260723_193826_534_f000501` | `empty_frame` | `true_empty` | `REVIEW` | False / False | True / True | - |
| `VID_20260723_193826_534_f000503` | `empty_frame` | `missed_target` | `REVIEW` | False / False | True / True | - |
| `VID_20260723_194044_536_f001903` | `empty_frame` | `true_empty` | `REVIEW` | True / False | True / True | - |
| `VID_20260729_211000_712_f000025` | `seam_or_high_elev` | `good_box` | `REVIEW` | True / False | True / True | - |
| `VID_20260730_115856_734-1_f000051` | `manual_clean` | `bad_box` | `REVIEW` | False / False | True / True | - |
| `VID_20260730_203901_259_f000051` | `manual_clean` | `bad_box` | `REVIEW` | False / False | True / True | - |
| `VID_20260803_192745_923_f000051` | `manual_clean` | `good_box` | `REVIEW` | False / False | True / True | - |
| `VID_20260804_202419_312_f000132` | `review_segment` | `bad_box` | `REVIEW` | False / False | True / True | - |
| `VID_20260804_202419_312_f000146` | `review_segment` | `bad_box` | `REVIEW` | False / False | True / True | - |
| `VID_20260804_205039_334_f000051` | `manual_clean` | `good_box` | `REVIEW` | True / False | True / True | - |
| `VID_20260805_201945_001_f000082` | `review_segment` | `bad_box` | `REVIEW` | False / False | True / True | - |
| `VID_20260805_201945_001_f000096` | `review_segment` | `bad_box` | `REVIEW` | True / False | True / True | - |
| `VID_20260805_202251_004_f000051` | `manual_clean` | `good_box` | `REVIEW` | True / False | False / True | - |
| `VID_20260805_203752_017_f000051` | `manual_clean` | `good_box` | `REVIEW` | True / False | False / True | - |

