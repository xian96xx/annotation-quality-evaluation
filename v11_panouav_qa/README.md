# v11_panouav_qa：面向 360° 全景无人机的 PVR + CTM + GTS VLM 标注质检模块

本模块严格隔离在 `v11_panouav_qa/` 下，**不修改、不覆盖任何 `v1`–`v10` 代码与基线数据**。针对 [PanoUAV-AntiUAV-V1](https://huggingface.co/datasets/kkk2026/PanoUAV-AntiUAV-V1) 等距柱状投影（ERP, `1920×960`）实拍全景无人机序列中的天然“人工关键帧 + 算法传播噪声 + 复查风险片段 + 空帧”结构，将论文 *Towards 360° Embodied UAV Tracking Without Turning* ([arXiv:2611.33934](https://arxiv.org/abs/2611.33934), [代码库](https://github.com/LiBingyu01/360UAV-ETrack_360UAV-TVLA)) 的三个核心机制转化为 VLM 质检上下文拼装与推理协议。

## 1. 公开数据集复用矩阵

| 数据集 / 资源 | 协议与规模 | 在本项目中的用途 | 下载策略 |
|---|---|---|---|
| **[kkk2026/PanoUAV-AntiUAV-V1](https://huggingface.co/datasets/kkk2026/PanoUAV-AntiUAV-V1)** | Apache 2.0；604 序列、765,010 帧（15,494 人工关键帧 + OSTrack-384 + Kalman RTS 传播，含 1,738 条 `review_segments.csv` 与 450 空帧） | **主力标注质检基准**：天然包含人工锚点、高风险漂移片段（`next_anchor_iou` 指标）及空标注帧 `shapes: []` | 按单序列 `.zip`（如 36.5 MB 的 `VID_20260729_211000_712.zip`）或 HTTP Range 按帧精准拉取 |
| **[kkk2026/PanoUAV-AntiUAV-RAW](https://huggingface.co/datasets/kkk2026/PanoUAV-AntiUAV-RAW)** | 711 条 30fps 原始无标注全景序列（`.tar.zst`） | 可选扩展：用自有检测/跟踪器从零生成预测框后再跑质检 | 按需单独下载单条序列 |
| **[kkk2026/360UAV-ETrack](https://huggingface.co/datasets/kkk2026/360UAV-ETrack)** | 2,652 仿真序列、173 万帧（13 种天气，1920×960 ERP + 960×540 透视，零噪声 GT） | 后续控制变量消融：在零噪声仿真 GT 上注入受控偏移/天候退化 | 后续按需抽样 |
| **跳过资源**：`kkk2026/360UAV-TVLA`、遥感/水下模型（`RSOM_Qwen30B`、`RSKT-Seg`、`OVRSIS95K`） | 具身三维速度控制策略权重 / 非无人机检测领域 | 与 2D 标注框质检任务不对口 | **不下载** |

## 2. 技术迁移设计（PVR + CTM + GTS + 全景畸变处理）

1. **PVR（持久视觉指代）→ 人工关键帧纯净锚点**：
   - 在合成图左上角固定附带该序列最早非空人工关键帧（如 `frame_000001.json`）的无框目标特写，将 VLM 任务从“盲猜微弱像素是否为无人机”转化为**跨帧视觉比对**（`is_same_as_anchor`）。
2. **CTM（压缩时序记忆）→ 固定窗口 `2×2` 低清运动轨迹网格**：
   - 在合成图右上角将 `[t-8, t-6, t-4, t-2]` 四帧以**与当前待检帧 `t` 完全对齐的固定视野窗口**裁剪并拼成 `320×320`（四块 `160×160`）低清网格，保持背景静止、突出目标位移矢量；仅当前待检帧 `t` 提供 `448×448` 高分辨率无框 Clean 图与 `1px` 红虚线框 + `4×4` 网格图。
3. **GTS（几何对齐轨迹监督）→ 环绕连续性运动学与四步思维链**：
   - `panouav_qa/motion.py` 使用圆周水平位移 `circular_dx` 计算跨 `±180°` 接缝的无跳变运动学指标（速率、方向余弦、面积比、与锚点距离），并严格隔离在盲审队列之外。
   - Prompt（`prompts/pano_qa_pvr_ctm_gts.md`）要求 VLM 先核对 PVR 外观，再追踪 `t-8 → t` 位移连续性以过滤静止树梢/建筑或飞鸟干扰，再独立定位并审查四边贴合度或空帧是否漏标。
4. **ERP 接缝环绕与高仰角局部透视重投影**：
   - `panouav_qa/erp_geometry.py` 解析并合并 LabelMe 中 `bbox_wraparound: true` 的跨接缝分裂框；裁剪时自动对左右边缘（`±180°`）做循环拼接。
   - 当目标中心仰角 `|elevation| >= 30°`（或指定 `--projection perspective`）时，用纯 NumPy 双线性重投影将局部 ERP 球面区域展开到无畸变切平面透视图，并同步映射候选框与历史窗口。

## 3. 快速开始（Python 3.10+，仅依赖 `Pillow` 与 `numpy`）

所有命令在仓库根目录 `annotation-quality-evaluation/` 下执行：

```powershell
pip install -r v11_panouav_qa/requirements.txt

# 1. 拉取轻量完整序列（36.5 MB）+ HTTP Range 抽样 1 条低 IoU review_segments 片段
python v11_panouav_qa/scripts/01_fetch_and_inspect.py --sequence CAM_001_1960/VID_20260729_211000_712.zip --fetch-review-samples 1

# 2. 生成分层样本、渲染 baseline 与 pvr_ctm_gts 双组视图，并导出严格隔离的盲审队列
python v11_panouav_qa/scripts/02_build_qa_inputs.py --limit 12

# 3. 盲审后导入结果并生成客观报告（支持 local_client 结果 JSON）
python v11_panouav_qa/scripts/03_evaluate_and_report.py --import-results v11_panouav_qa/results/raw_pvr_ctm_gts.json --variant pvr_ctm_gts --provider local_client --model manual_client
python v11_panouav_qa/scripts/03_evaluate_and_report.py --report

# 4. 运行自动化单元测试（全离线合成数据）
python -m unittest discover -s v11_panouav_qa/tests -v
```

> 数据集缓存（`v11_panouav_qa/dataset/`）、视图图片（`v11_panouav_qa/results/views/`）与 SQLite 已配置 `.gitignore`，不会提交入库。预注册消融方案见 [PREREG.md](PREREG.md)。

## 4. `bench40` 真实漂移实证结论（40 帧，28 条实拍序列，40/40 人工盲审真值）

完整统计表、预注册核对与案例解剖见 **[REPORT.md](REPORT.md)** 与 [results/bench40_eval.csv](results/bench40_eval.csv)：

- **SAM 3（`v5 --geometry sam3`）在真实全景无人机上几乎失效**：`full_erp` 送审率 **96.9%（31/32）**（`sam3_not_found: 31`），`local_crop` 仍高达 **78.1%（25/32）** 且自动通过里坏框 **28.6%（2/7）**，说明 `v10` 在静态 COCO 上验证的文本提示几何分流无法直接迁移到夜间/微弱全景无人机。
- **本地 `gemma4:12b` 双栏单帧可用（75.0% 准确率），但 5 区复合图会过拒**：双栏 `baseline` 取得 **75.0%** 准确率（缺陷召回 `75.0%`、误报 `25.0%`）；换成 5 区 `pvr_ctm_gts` 后缺陷召回升至 `95.0%` 但误报率飙升至 `83.3%`，准确率反降至 **65.6%**。
- **强模型 `pvr_ctm_gts` 主要降低误报（`25.0% → 8.3%`）并保障高仰角/接缝帧（`100.0%` 6/6）**：但整体缺陷召回停在 `55.0%`，三条预注册判定均为 `FAIL`，暂不建议直接改入 `v5_prod_pipeline`。
