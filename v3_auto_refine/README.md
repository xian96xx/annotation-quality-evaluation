# v3_auto_refine：多模态大模型高精度自动精修框 & 零框标框模块

本模块严格隔离在 `v3_auto_refine/` 下，**不修改、不覆盖任何 `v1` 与 `v2_vlm_judge/` 文件及基线数据**。核心目标是验证多模态大模型能否通过**「1.6× 标尺特写 + 0~100 数字坐标网格 + 两轮叠框自检闭环」**直接输出可代替人工拉框的高精度边界框，并同步验证纯零框起手全自动标框的真实边界。

## 1. 环境与依赖

沿用仓库最小依赖（Python 3.10+ 标准库 + `Pillow`）：

```bash
pip install -r v2_vlm_judge/requirements.txt
```

## 2. 双赛道实验设计

- **赛道 A（已有粗框自动精修，15 帧）**：涵盖 5 帧极小目标框过宽（`<80px`）、4 帧旋翼/起落架切边漏包、2 帧复杂背景/遮挡漂移、4 帧原本合格正常对照帧（防把好框修坏）。
  - Round 1：看 `1.6× 无框特写 + 0~100 标尺网格 + 1px 红虚线原框`，输出精修坐标 `refined_box_100`（原框已贴合则 `keep`）。
  - Round 2：把 Round 1 绿框叠画回标尺图，模型独立自检并做最多 1 轮残差微调，输出 `final_box_100`。
- **赛道 B（纯零框起手全自动标框，5 帧）**：覆盖常规到极小尺寸（`257px`→`42px`），先在无框整图 `0~100` 标尺上粗定位，再自动触发 `1.6×` 标尺精修两轮闭环。

## 3. 执行流程（默认零 API 本家客户端，也支持海外 API）

所有命令在仓库根目录 `annotation-quality-evaluation/` 下执行：

```bash
# 1. 准备双赛道标尺图与独立打乱的匿名盲跑集（只读读取 v2 SQLite）
python v3_auto_refine/scripts/01_prepare_refine_set.py

# 2. 导入本家客户端盲跑结果并渲染 Round 2 自检图 / 最终红绿对比图（也支持 --provider gemini/openai）
python v3_auto_refine/scripts/02_apply_and_render.py --stage trackA_r1 --import-json v3_auto_refine/results/raw_trackA_r1.json
python v3_auto_refine/scripts/02_apply_and_render.py --stage trackA_r2 --import-json v3_auto_refine/results/raw_trackA_r2.json
python v3_auto_refine/scripts/02_apply_and_render.py --stage trackB_s1 --import-json v3_auto_refine/results/raw_trackB_s1.json
python v3_auto_refine/scripts/02_apply_and_render.py --stage trackB_r1 --import-json v3_auto_refine/results/raw_trackB_r1.json
python v3_auto_refine/scripts/02_apply_and_render.py --stage trackB_r2 --import-json v3_auto_refine/results/raw_trackB_r2.json

# 3. 启动红绿框一键验收台（默认 http://127.0.0.1:8766，不与 v2 的 8765 冲突）
python v3_auto_refine/scripts/03_accept_workbench.py

# 4. 运行自动化单元测试
python -m unittest discover -s v3_auto_refine/tests -v
```

## 4. 一键验收与报告

- 浏览器打开 `http://127.0.0.1:8766`：左侧并排查看纯净无框特写、红（原框）vs 绿（AI 精修框）叠图与原图定位，右侧按 `Space`/`1` 采纳绿框、`2` 需微调、`3` 不采纳回退，一键导出 `accepted_boxes.json`（只读新文件，不改原标注）与 `accept_summary.csv`。
- 实测报告模板见 [auto_refine_report.md](auto_refine_report.md)。
