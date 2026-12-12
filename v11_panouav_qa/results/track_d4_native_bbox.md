# Track D4：v11 bench40 纯净 448×448 原生 0–1000 几何定位评分（reasoning=none）

不给候选框、不做 Yes/No 主观打分，直接让 Qwen4 在 `448×448` 无框图上独立找无人机并输出 `0–1000` 坐标，再与候选框算客观 IoU 判分。

| 判定规则（IoU ≥ T 判有效；空帧按 not found 判有效） | n_eval | accuracy | defect_recall | false_alarm | F1 |
|---|---:|---:|---:|---:|---:|
| `IoU ≥ 0.30` | 32 | 59.4% | 50.0% (10/20) | 25.0% (3/12) | 0.606 |
| `IoU ≥ 0.40` | 32 | 65.6% | 60.0% (12/20) | 25.0% (3/12) | 0.686 |
| `IoU ≥ 0.50` | 32 | 68.8% | 65.0% (13/20) | 25.0% (3/12) | 0.722 |
| `IoU ≥ 0.60` | 32 | 75.0% | 75.0% (15/20) | 25.0% (3/12) | 0.789 |
| `IoU ≥ 0.70` | 32 | 75.0% | 80.0% (16/20) | 33.3% (4/12) | 0.800 |

### 对照既有 Yes/No 方案与 T=0.50 分层准确率
- `ollama/gemma4:12b` baseline: accuracy `75.0%`（召回 75.0% / 误报 25.0%）
- `local_client/antigravity_client` pvr_ctm_gts: accuracy `68.8%`（召回 55.0% / 误报 8.3%）
- `basalt/qwen4-35b-a3b` Yes/No baseline: accuracy `59.4%`（召回 55.0% / 误报 33.3%）

| category | accuracy (T=0.50) |
|---|---:|
| `empty_frame` | 40.0% (2/5) |
| `manual_clean` | 60.0% (6/10) |
| `review_segment` | 81.8% (9/11) |
| `seam_or_high_elev` | 83.3% (5/6) |
