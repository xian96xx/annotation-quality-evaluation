# v4_multi_dataset_bench — 跨 4 大公开数据集 60+20 帧多类别自动标框/精修评测基准

本模块与 `v1`、`v2_vlm_judge/`、`v3_auto_refine/` 完全隔离，旨在更大样本规模（**60 帧赛道 A 粗框精修 + 20 帧赛道 B 零框起手**）与跨领域真实公开数据集上，客观量化「1.6× 局部放大 + 0～100 坐标标尺 + 两轮闭环自检」方案的真实精度边界与泛化能力。

## 数据集覆盖（60 帧 Track A + 20 帧 Track B）
1. **USC MCL Drone 扩帧（15 帧）**：与 v3 Track A 零重叠的真实无人机原始框（无合成 GT，测真实分布修框）。
2. **DUT Anti-UAV（15 帧）**：多场景复杂背景无人机检测公开集（真实人工 GT）。
3. **VisDrone2019-DET val（15 帧）**：航拍密集街景小目标（`car / van / truck / bus / pedestrian / motor / bicycle`，HTTP Range 按需抽取，真实人工 GT）。
4. **COCO 2017 val（8 帧）+ BDD100K val（7 帧）**：通用多类别（动物/人/交通工具/航空）与自动驾驶昼夜/阴雨/遮挡道路场景（真实人工 GT）。

## 快速命令
```powershell
# 1. 拉取并准备 60 帧 Track A + 20 帧 Track B 乱序盲测视图与 SQLite
python v4_multi_dataset_bench/scripts/01_prepare_multidataset.py

# 2. 应用盲跑结果、几何护栏校验、计算对真实 GT 的客观 ΔIoU 并渲染验收图
python v4_multi_dataset_bench/scripts/02_apply_and_score.py --stage trackA_r1 --import-json v4_multi_dataset_bench/results/raw_trackA_r1.json
python v4_multi_dataset_bench/scripts/02_apply_and_score.py --stage trackA_r2 --import-json v4_multi_dataset_bench/results/raw_trackA_r2.json
python v4_multi_dataset_bench/scripts/02_apply_and_score.py --stage trackB_s1 --import-json v4_multi_dataset_bench/results/raw_trackB_s1.json
python v4_multi_dataset_bench/scripts/02_apply_and_score.py --stage trackB_r1 --import-json v4_multi_dataset_bench/results/raw_trackB_r1.json
python v4_multi_dataset_bench/scripts/02_apply_and_score.py --stage trackB_r2 --import-json v4_multi_dataset_bench/results/raw_trackB_r2.json

# 3. 启动智能高分歧抽查验收台（默认 8767 端口，与 v2/v3 隔离）
python v4_multi_dataset_bench/scripts/03_triage_workbench.py --host 127.0.0.1 --port 8767

# 4. 运行自动化单测
python -m unittest discover -s v4_multi_dataset_bench/tests -v
```
