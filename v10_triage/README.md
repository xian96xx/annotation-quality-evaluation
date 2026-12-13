# v10：分流规则（哪些框自动通过、哪些送人工）

v9 用 SAM 3 修框，不用大模型，但仍有少数大错，而且会把本来就对的框也改掉。v10 加了一条不用真值的分流规则：
- SAM 3 和原框高度一致时，保留原框；
- 找不到对应候选、和原框差得太远，或者有歧义时，送人工；
- 其余情况换成 SAM 3 的框。

规则先在旧卷上设计、冻结，写进预注册，再在新生成的 181 道题上确认。

- 预注册：[`PREREG.md`](PREREG.md)（第一轮），[`PREREG_R2.md`](PREREG_R2.md)（第二轮）；结果：[`REPORT.md`](REPORT.md)。
- **第一轮结论**（fresh1，181 题）：
  - 人工只审 13%，SAM 3 的大错 13 个里抓到 11 个（判定二通过）。
  - 自动通过的框里坏框 7.6%，超过了预注册的 5%（判定一不达标）。
- **第二轮结论**（加 SAM 2.1 交叉核对，fresh2，44 题，样本小、拥挤场景占 84%）：
  - 两条判定都没通过；交叉核对多送了题去人工，坏框却没减少。
  - 两批新题一致显示，剩下的错误集中在拥挤的同类场景。几何模型之间互相核对解决不了，需要语义判断，或者干脆把这类场景送人工。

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
| `scripts/03_sam2_crosscheck.py` | 第二轮：用 SAM 3 的框（原样、放大 25%、中心点）提示 SAM 2.1，得到第二个几何意见（checkpoint 来自 `--checkpoint` 或 `SAM2_CHECKPOINT`） |
| `scripts/04_dev_crosscheck.py` | 第二轮开发：三种提示、不同阈值的规则网格 |
| `scripts/05_confirm_r2.py` | 第二轮确认：在 fresh2 上打分，并给出第一轮规则的对照 |
| `scripts/06_qwen4_crosscheck.py` | Track D3：Qwen4 看画着 SAM 3 红框的图做复核（负发现：有锚定效应），结果见 `results/track_d3_sam3_qwen4_crosscheck.md` |
| `scripts/07_qwen4_boxless_crosscheck.py` | Track D3b：不画框，Qwen4 独立定位后与建议框算一致度；预注册见 [`PREREG_track_d3b.md`](PREREG_track_d3b.md)，结果见 [`results/track_d3b_boxless_crosscheck.md`](results/track_d3b_boxless_crosscheck.md)（fresh1 坏框率压到 4.4%，fresh2 9.1%，按两集均 <5% 判定 **FAIL**） |
| `tests/` | 单元测试，只用合成数据和已提交的 SAM 3 输出 |
