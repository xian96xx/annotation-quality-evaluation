# v2_vlm_judge：多模态大模型（VLM-as-a-Judge）标注质检评测模块

本模块位于独立目录 `v2_vlm_judge/` 下，**不修改、不覆盖任何 v1 文件**。目标是验证多模态大模型（VLM）在公开无人机视频标注质检中的真实能力与失效边界，并与 v1 纯规则质检（`frameguard-case/demo.py` 几何/跳变规则 + `tracking-case/review_candidates.py` 高度收缩候选规则）做实证对照。

## 1. 环境安装

需 Python 3.10+。本模块采用最小化依赖设计（HTTP API、SQLite 与本地复审台均基于 Python 标准库，仅图像处理依赖 `Pillow`）：

```bash
pip install -r v2_vlm_judge/requirements.txt
```

## 2. 数据说明与素材来源

- **默认公开数据源（与 v1 一致）**：复用 v1 `tracking-case/fetch_public_reference.py` 的官方来源 [USC MCL Drone Dataset](https://huggingface.co/datasets/uscmcl/MCL_drone_dataset/tree/main)（`usc drone-001.zip`），通过 HTTP Range **按需仅拉取本次抽样所需的真实帧图片与 `groundtruth_rect.txt`** 到被 `.gitignore` 忽略的 `v2_vlm_judge/dataset/raw_usc/`，不会下载完整 3.95 GB 压缩包，也不会将第三方原始图像提交进仓库。
  - 默认抽样序列：`Drone_frames`、`Drone_garden`、`Drone_test`（均已目视核验为 1920×1080、左上角 `(x, y, w, h)` 坐标格式）。
  - **支持平滑增量扩样**：扩充 `--limit`（如从 5 → 30 → 60）时自动保留已有 VLM 推理或人工终审记录的帧，不会覆盖已有复审数据。
  - 第三方数据版权与许可遵循 USC 原始条款，详见 `tracking-case/THIRD_PARTY_LICENSES.md`。
- **使用本地自定义素材（`--data-dir`）**：
  - 支持直接指向包含 `groundtruth_rect.txt` + `0001.jpg` 等帧图的本地目录（单序列或多序列父目录）。
  - 也支持 v1 `tracking-case/review_candidates.py` 的本地 JSON 格式（包含 `width`、`height`、`anchors`、`frames` 字段），搭配同目录下的视频帧图片。

## 3. 三步执行流程

所有命令请在仓库根目录 `annotation-quality-evaluation/` 下执行：

### 第一步：抽样并生成两套视觉输入图（初始化 / 扩充 CSV 与 SQLite）

```bash
# 例如先准备 30 帧（或 60 帧），均衡覆盖 v1 规则有告警 / 无告警帧
python v2_vlm_judge/scripts/01_prepare_inputs.py --limit 30

# 如需指定本地外部素材目录：
python v2_vlm_judge/scripts/01_prepare_inputs.py --data-dir /path/to/your_frames --limit 60
```

产出：
- `v2_vlm_judge/dataset/visual_inputs/full_frame/`（对照组 A：原图叠框 + `box_id`）
- `v2_vlm_judge/dataset/visual_inputs/crop_context/`（实验组 B：目标框外扩 2.5 倍局部裁剪放大 + 带红框定位的原图缩略图左右拼接）
- `v2_vlm_judge/dataset/selected_frames.csv`（新增帧人工复审列留空，已有复审记录自动保留）
- `v2_vlm_judge/results/review_log.sqlite`

### 第二步：执行 VLM 质检（推荐免 API 客户端盲审，也支持海外 API）

#### 方式 A（默认主流）：本家多模态客户端零 API 盲审（`--provider local_client`）

无需配置外部 API Key，直接通过 Antigravity 等本地多模态客户端按隔离队列看图盲审，脚本负责严格隔离导出队列与 JSON Schema 校验入库：

```bash
# 1. 导出严格隔离的待盲审队列（仅含 frame_id 与图片路径，不含 v1 告警与真值）
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider local_client --mode full_frame
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider local_client --mode crop_context

# 2. 让客户端先独立看完 full_frame 队列并保存结果 JSON，再用同一校验器入库（再独立看 crop_context）
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider local_client --mode full_frame --import-results v2_vlm_judge/results/blind_results_full.json
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider local_client --mode crop_context --import-results v2_vlm_judge/results/blind_results_crop.json
```

#### 方式 B（可选）：海外多模态 API 批量调用（Gemini / OpenAI 兼容）

支持通过环境变量或 `v2_vlm_judge/.env`（已 `.gitignore`）配置 Key：

```powershell
# Gemini API
$env:GEMINI_API_KEY = "你的_GEMINI_API_KEY"
$env:VLM_MODEL = "gemini-2.5-flash"
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider gemini --mode full_frame
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider gemini --mode crop_context

# 或 OpenAI 兼容 API
$env:OPENAI_API_KEY = "你的_OPENAI_API_KEY"
$env:OPENAI_BASE_URL = "https://api.openai.com/v1"
$env:VLM_MODEL = "gpt-4o"
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider openai --mode full_frame
python v2_vlm_judge/scripts/02_run_vlm_judge.py --provider openai --mode crop_context
```

> 两种方式均支持断点续跑（同 `frame_id + mode + model` 已入库自动跳过；加 `--force` 覆盖重跑）。

### 第三步：启动本地人工复审台完成终审与归因

```bash
python v2_vlm_judge/scripts/03_review_workbench.py
```

浏览器打开 `http://127.0.0.1:8765`：
- **自动联动与防冲突校验**：选择 `human_verdict` 时自动计算 `vlm_full_error` / `vlm_crop_error`（一致 / 漏报FN / 误报FP / 解析失败 / 未运行）；支持点击 `↻ 自动对齐` 一键修正冲突；顶部支持 `仅分歧帧`（Full≠Crop 或 v1≠VLM 优先筛查）与 `仅存在冲突` 筛选。
- **高效复审快捷键**：`1`~`5` 一键预填常见终审草稿、`📋 参考 Crop 预填`（仅草稿，不自动保存）、`Ctrl+Enter` 保存并跳下一帧、`Ctrl+S` 保存、`←` / `→` 切帧；支持点击放大、实时纯计数汇总、导出 `selected_frames.csv` 与导出客观 Markdown 统计快照。

### 第四步（随时可跑）：生成纯计数客观统计快照

```bash
python v2_vlm_judge/scripts/04_export_summary.py
```

输出至 `v2_vlm_judge/results/summary_snapshot.md`（也可直接在复审台顶部点击「导出报告 (.md)」下载），自动汇总样本构成、Full vs Crop 分歧表、v1 vs VLM 分歧表与已复审子集的纯计数明细。

## 4. 复审后沉淀文档

人工终审完成后，基于真实 SQLite / CSV 统计结果填写以下两份核心文档模板：
- [VLM 质检失效模式分类模板](failure_taxonomy.md)
- [规则 + VLM + 人工三级质检分流策略模板](tiered_qa_strategy.md)
