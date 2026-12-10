# v5 端到端流水线实测报告（`v5_prod_pipeline`）

> [!NOTE]
> **本报告的数字从哪里来**
> 1. 本模块与 v1–v4 隔离，没有修改它们的任何文件；单测只读导入 v1/v4 代码，用来比对协议。
> 2. **没有调用任何真实付费 API**。Gemini / OpenAI 兼容 / Ollama 的请求格式、重试和并发，只在本地假服务上验证过。
> 3. 端到端演示的 VLM 是 **Claude（Opus 5.5）以 `local_client` 方式看匿名队列图作答**，与 v2–v4 的「零 API 本家客户端」做法相同，所以这些数字代表的是 Claude 的看图读标尺能力，不能和 v4 的数字直接横比。
> 4. 盲测是**按流程保证的**：GT 和缺陷标签由准备脚本写进 `demo_data/coco/_eval/gt_key.json`，从未打印；三轮作答全部完成后，才由评测脚本第一次读取。由于写代码和作答的是同一个智能体，这不是物理隔离（v2–v4 的 local_client 也存在同样的限制）。
> 5. **人工验收字段全部留空**：验收台里没有替你点过采纳或不采纳。

## 1. 交付了什么

一条命令跑通「读入 → L1 规则 → S1/R1/R2 标尺推理 → 几何护栏 → 无 GT 分流 → 验收台 → X-AnyLabeling 导出」，用法见 [README.md](README.md)。代码结构如下：

| 文件 | 作用 |
|---|---|
| `aqe.py` | CLI：`run` / `import` / `status` / `review` / `export` |
| `aqe_pipeline/geometry.py`, `render.py` | 与 v4 逐像素一致的裁剪、标尺图、坐标回映和护栏 |
| `aqe_pipeline/rules.py` | v1 规则移植（无效几何、越界、中心跳变）+ v3/v4 的超小目标标签 |
| `aqe_pipeline/providers.py` | mock / local_client / gemini / openai / ollama；限速、退避重试、Key 脱敏、用量统计 |
| `aqe_pipeline/engine.py` | 内容寻址缓存的阶段状态机：线程池并发、local_client 队列、`--warm-cache` |
| `aqe_pipeline/triage.py` | 无 GT 分流信号（超小目标、实例跳变、低置信、两轮不一致、时序跳变、P0、随机抽检） |
| `aqe_pipeline/exporter.py`, `workbench.py`, `report.py` | 四点框导出（拒绝写入输入目录）、验收台（:8768）、运行摘要 |

## 2. 自动化测试（Windows 11 · Python 3.12.5 · Pillow 11.3.0 · OpenCV 4.11）

| 模块 | 单测数 | 结果 |
|---|---:|---|
| frameguard-case + tracking-case（v1） | 5 + 16 | 全部通过 |
| v2_vlm_judge / v3_auto_refine / v4_multi_dataset_bench | 7 / 6 / 6 | 全部通过 |
| **v5_prod_pipeline（新增）** | **20** | 全部通过 |
| 合计 | **60** | 全部通过 |

v5 的关键断言：

- 标尺图与 v4 `render_ruler_pair` / `render_fullframe_ruler` **逐像素相同**；裁剪、回映、IoU、护栏、JSON 解析在 300 组随机框上与 v4 结果一致；3 份提示词与 v4 的 SHA-256 相同；v1 FrameGuard 示例序列的告警逐项一致。
- 并发：8 个框共 16 次调用，假服务每次延迟 0.25 s，4 个线程时**峰值同时在途请求 ≥3**，总耗时低于串行耗时的 60%；用缓存重跑时**新增调用为 0**。
- 重试：429 两次后第 3 次成功；400 不重试；错误信息里的 Key 已替换为 `[REDACTED]`；Gemini 的 Key 走请求头，不出现在 URL 里。

## 3. 端到端演示：COCO val2017 公开小样本

**数据**：取自 HF `LibreYOLO/coco-val2017-mini500`（数据集卡片标注许可为 CC BY 4.0；图片遵循 Flickr 条款，不入库），共 19 张图、23 个框任务。`results/` 里只有图片文件名和由 COCO 标注算出的 IoU，标注署名为 © COCO Consortium（CC BY 4.0）。

- 14 个**粗框精修**（按 v4 `inject_defect` 注入缺陷）：常规 10（loose 3 / clipped 3 / drift 2 / clean 2）、超小目标 2（<35 px：loose / clean）、拥挤同类 2（clipped / drift，同类邻框作为受保护框一并写入 JSON）；
- 4 个**零框**（类别在该图中唯一）、1 个 **P0**（宽度为 0 的无效框）、4 个受保护邻框（原样保留）。

**过程**：`local_client` 共 3 轮队列（18 → 18 → 4 个请求），VLM 调用共 **40 次**（S1 4 / R1 18 / R2 18），平均每个 VLM 框 2.2 次；几何护栏回退 0 次；导入时答案格式校验 0 次被拒。

### 3.1 对 GT 的精度

| 指标 | 修前 | 修后 |
|---|---:|---:|
| 粗框精修 14 框均值 IoU | 0.6391 | **0.8581** |
| 其中注入缺陷 11 框均值 IoU | 0.5407 | **0.8194** |
| IoU ≥ 0.75 | 4/14 | **11/14** |
| IoU ≥ 0.85 | 3/14 | **10/14** |
| 零框命中 / 均值 IoU（S1 粗框 → 终框） | 4/4 · 0.6343 | **0.8362** |

| 分组 | n | 修前 | 修后 | ΔIoU > 0 |
|---|---:|---:|---:|---:|
| loose_box | 4 | 0.5015 | 0.7559 | 4/4 |
| clipped_edge | 4 | 0.6223 | 0.8094 | 3/4 |
| offset_drift | 3 | 0.4840 | 0.9173 | 3/3 |
| clean_gt（防退化对照） | 3 | 1.0000 | 1.0000 | 3 个都原样 keep |
| 超小目标 <35 px | 2 | 0.7109 | 0.9012 | 1/2 |
| 拥挤同类 | 2 | 0.6285 | 0.9117 | 2/2 |

逐框明细见 [results/coco_demo_eval.md](results/coco_demo_eval.md) 和 [results/coco_demo_eval.csv](results/coco_demo_eval.csv)。

### 3.2 无 GT 分流对不对（流水线运行时没见过 GT；bad 指修后 IoU < 0.75）

| 18 个 VLM 框 | 修后 good | 修后 bad |
|---|---:|---:|
| 信号分流进人工 | 3 | 3 |
| 随机抽检进人工 | 2 | 1 |
| **自动通过** | **9** | **0** |

- 自动通过的 9 个框修后 IoU 全部 ≥ 0.75（最低 0.8601），本样本中**没有坏框混进自动通过池**。
- 4 个 bad 框里，3 个被信号拦下：手提包（两轮不一致）、夜景行人（超小目标 + 低置信，原框保持不变）、椅子（低置信，IoU 0.7344）。**第 4 个是零框背包（IoU 0.6232，中置信），是随机抽检碰巧抽到的**。这说明零框结果没有参考框，可用的一致性信号更少；需要更稳妥时可以加 `--review-confidence medium`。这一点只看到 1 例，阈值没有在这个样本上调过。
- 信号分流的命中率是 3/6：被拦下的 6 个框里有 3 个其实合格（超小交通灯 0.80、牛 0.86、干净的超小行人框 1.00）。
- P0 无效框 1/1 直接进人工，没有调用 VLM。人工队列合计 10/19（含 3 个抽检）。这个比例高，是因为演示集刻意选了难例（夜景、超小、拥挤），**不能当作真实业务的人工占比**。

### 3.3 R2 自检在本样本里没有带来收益

18 个 VLM 框中只有 1 个被 R2 改动，而且改差了：手提包的 R1 框包含红白肩带（对 GT 的 IoU 0.8387），R2 复看时判断肩带属于孩子背的另一个背包，把框收回到包体（IoU 0.5408）。按 R1 结果算，18 框均值 IoU 是 0.8698；R2 之后是 0.8532。这次改动的变化幅度触发了 `r2_large_change`，已经进了人工队列。R2 占全部调用的 45%（18/40）。样本只有 1 例改动，不足以得出「去掉 R2」的结论，建议在更大的 GT 集上做 R1-only 和 R1+R2 的对比。

### 3.4 演示中发现并修复的缺陷

第一次运行时，引擎把同一目录下互不相关的 COCO 图片当成了一条视频序列，于是不同图片里的 4 个 person 被串成一条「轨迹」，误报了 2 个 `temporal_jump`（L1 也误报了 1 个 `large_jump`）。修复如下：图片目录默认按独立图片处理，只有显式 `--sequence` 或视频输入才启用时序规则，并新增对应单测。修复后用 `--warm-cache` 复用第一次运行的 40 个答案，在新目录 `runs/coco_demo_final` 重跑，**新增 VLM 调用为 0**。本报告的所有数字都来自修复后的这次运行。

### 3.5 验收台与导出的实际检查

- 在内置浏览器中打开 `http://127.0.0.1:8768`：顶栏显示「框 23 · VLM完成 18 · 自动通过 9 · 待人工 10」，待人工队列的第一项是手提包，三联对比图（无框 / 红原框 / 绿 AI 框）和全图定位都能正常渲染。验收按钮只在单测里用临时库测过，没有在演示库上点击。
- 导出 19 个 JSON：形状全部是四点轴对齐矩形，`imagePath` 都能解析到原图；结果标签为自动通过 9、待复核 6、抽检 3、P0 1，另有受保护框 4 个原样保留。输入目录文件数不变（34 个），`review_queue.csv` 共 10 行。

## 4. 复现

```powershell
python v5_prod_pipeline/scripts/01_prepare_coco_demo.py
python v5_prod_pipeline/aqe.py run --input v5_prod_pipeline/demo_data/coco/input/images --tasks v5_prod_pipeline/demo_data/coco/input/tasks.csv --workdir v5_prod_pipeline/runs/coco_demo --provider local_client
#   按 queue/round_xxx/manifest.json 作答 → aqe.py import → aqe.py run，循环到退出码 0
python v5_prod_pipeline/scripts/02_eval_demo_vs_gt.py --workdir v5_prod_pipeline/runs/coco_demo
```

本次作答文件（`runs/coco_demo/queue/round_00{1,2,3}/answers.json`）和运行库都在本地被 gitignore 的 `runs/` 下，没有入库。换一个 VLM（例如 `--provider gemini`）跑同一份输入时，缓存键里的 provider 不同，不会复用这些答案。

## 5. 局限与下一步

1. **接一次真实 API**：用你自己的 Key 在同一份演示输入上跑 `--provider gemini --workers 8`，记录真实延迟、限流、token 和费用，并与本次 Claude 作答逐框对比。
2. **扩大 GT 样本**：可以复用 v4 的 4 个数据源。主要回答三个问题：R2 是否值得保留、分流阈值怎么定、自动通过池里的坏框比例是多少。目前每个结论都只有个位数样本支撑。
3. **零框中置信策略**：本次的背包案例只是 1 例，需要更多样本再决定默认值。
4. **人工验收**：在验收台过一遍 10 个待人工项，把 `human_verdict` 补齐。
5. 零框目前只支持「每图每类一个主实例」；多实例自动标框需要结合检测器（方向 C）。
