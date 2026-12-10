# v10：分流规则（哪些框自动通过、哪些送人工）

v9 用 SAM 3 修框，不用大模型，但仍有少数大错，而且会把本来就对的框也改掉。v10 加了一条不用真值的分流规则：
- SAM 3 和原框高度一致时，保留原框；
- 找不到对应候选、和原框差得太远，或者有歧义时，送人工；
- 其余情况换成 SAM 3 的框。

规则先在旧卷上设计、冻结，写进预注册，再在新生成的 181 道题上确认。

- 预注册：[`PREREG.md`](PREREG.md)；结果：[`REPORT.md`](REPORT.md)。
- **结论**：
  - 人工只审 13%，SAM 3 的大错 13 个里抓到 11 个（判定二通过）。
  - 自动通过的框里坏框 7.6%，超过了预注册的 5%（判定一不达标）。
  - 剩下的主要是「框住了一部分」这类中等错误，现有的几何信号分不开，需要第二个模型交叉核对或语义判断。

## 复现

```powershell
python -I v10_triage/scripts/00_dev_explore.py          # 在旧卷上看信号和规则网格（开发）
python -I v10_triage/scripts/01_build_fresh.py          # 造新题（下载约 180 张 COCO 图到 data/，不进仓库）
<sam3-env>\Scripts\python.exe v9_sam3_geometry/scripts/01_run_sam3.py --input-dir v10_triage/data/fresh1/input/images --set-name fresh1 --out v10_triage/results/sam3_outputs_fresh1.json
python -I v10_triage/scripts/02_confirm.py              # 用冻结的规则打分（只在这一步读真值）
```

## 文件

| 文件 | 作用 |
|---|---|
| `scripts/triage_rule.py` | 分流规则和冻结的阈值（`FROZEN`），不用真值 |
| `scripts/00_dev_explore.py` | 开发：旧卷上的信号和规则网格 |
| `scripts/01_build_fresh.py` | 造新题：沿用 v6 的条件，排除用过的图，注入合成缺陷 |
| `scripts/02_confirm.py` | 确认：按预注册的两条判定打分，单侧二项检验 |
| `tests/` | 7 个单元测试，只用合成数据 |
