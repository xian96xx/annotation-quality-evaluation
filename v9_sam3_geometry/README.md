# v9：几何交给视觉模型（SAM 3 文字提示 + 规则选择）

v8 发现本地多模态模型不会读坐标。v9 换一种分工：框的几何完全交给 SAM 3，用类别名作文字提示，在整张图里找实例，再用一条固定规则挑出和粗框最重叠的那个，全程不用大模型。卷子和 v8 相同，按预注册的判定线和 Claude 比较。

- 预注册：[`PREREG.md`](PREREG.md)；结果：[`REPORT.md`](REPORT.md)。
- **结论**（98 道非超小题）：SAM 3 平均 IoU 0.833。它比原始粗框（0.635）明显更好，和 Claude R1（0.856）统计上分不出高下，但没有达到 Claude E1（0.881）的不劣效线。差距的三分之一来自「好框不动」这个判断。笔记本 RTX 4060 上每张 0.42 s，不需要 API。

## 复现

前提：
- Python 3.12 的环境里装好 torch 2.11 cu128、transformers ≥ 5.27。
- 在 Hugging Face 申请 `facebook/sam3` 的访问权限，并在本机执行 `hf auth login` 登录。
- 设置 `HF_HUB_CACHE`，让 3.4 GB 的权重放在空间够的盘上。
- 题目和真值来自 v6/v7 本地的 `data/` 和 `runs/`，不在仓库里。

```powershell
# 1) 用 SAM 3 环境的 python 跑一遍卷子（不读真值），得到 results/sam3_outputs.json
<sam3-env>\Scripts\python.exe v9_sam3_geometry/scripts/01_run_sam3.py
# 2) 打分（只在这一步读真值）
python -I v9_sam3_geometry/scripts/02_eval.py
```

## 文件

| 文件 | 作用 |
|---|---|
| `scripts/01_run_sam3.py` | 对卷子上每道题，用类别名作文字提示运行 SAM 3，保存所有分数 ≥ 0.05 的候选框 |
| `scripts/v9_select.py` | 预注册的选择规则：保留分数 ≥ 0.5 的候选；refine 题取和粗框 IoU 最大的，没有重叠就保留粗框；zero-box 题取分数最高的 |
| `scripts/02_eval.py` | 按预注册打分，并给出分组、上限、零框题、速度和阈值敏感性 |
| `scripts/03_label_quality.py` | 不训练的快速分析：把框的误差拆成系统偏差和随机抖动，并按检测 mAP 的口径给出各 IoU 阈值的通过率 |
| `tests/` | 5 个单元测试，只用合成数据 |
