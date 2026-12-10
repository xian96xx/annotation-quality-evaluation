# v7 实验报告：大模型认实例 + SAM 2.1 贴像素边界（零 API，笔记本 GPU 可跑）

> [!NOTE]
> **数据和作答来源**
> 1. 全程零 API。VLM 作答是 Claude（Opus 5.5）以 `local_client` 方式看匿名队列图完成的；SAM 2.1 在本机运行（CPU / RTX 4060 Laptop）。
> 2. 方案、参数和判定规则都**先写进 [PLAN.md](PLAN.md) 再跑**。第一轮没过线以后，我在同一份 40 框数据上提出了规则 E1，随后**新生成留出集 3 做确认**。生成留出集 3 之前，确认判定已写入 PLAN。
> 3. GT 只由 `scripts/02_eval.py` 读取，SAM 运行脚本只读提示框和原图。写代码和作答的是同一个智能体，盲测靠流程保证，不是物理隔离。留出集 3 作答时，我已经知道 E1 规则，这是一个潜在偏差；R1 协议本身完全没有改动。
> 4. 数据：COCO val2017（HF `LibreYOLO/coco-val2017-mini500`，标注 © COCO Consortium，CC BY 4.0），图片不入库。三个留出集与 v5 演示集互不重叠。

## 1. 结论

**找到一个经确认有效、而且更省调用的提精度办法（规则 E1）：**大模型做 R1，判断框要不要改、改成什么样；凡是 R1 改过的框（refine），交给 SAM 2.1 按像素贴边（守卫：IoU ≥ 0.70 才采纳）；R1 判为不用改（keep）的框保持不动；R2 不再需要。

| 证据 | 结果 |
|---|---|
| **留出集 3 确认（30 框，全新数据，方法冻结）** | E1 均值 IoU **0.8086 → 0.8359**，差值 **+0.0272，95% CI [+0.0107, +0.0443]**，满足预注册判定；16 框变好、2 框变差、12 框不变；IoU≥0.90 从 7/30 增加到 **13/30** |
| 接入 v5 后的端到端（演示集，VLM 答案复用，GPU） | 14 个粗框精修 0.8581 → **0.8917**；零框 0.836 → **0.875**；VLM 调用 40 → **22** 次（−45%） |
| 只用 SAM、不用大模型 | 留出集 3 上 0.610，比输入粗框（0.624）还差。**SAM 替代不了大模型认实例和纠偏。** |
| 无 GT 一致度信号 A = IoU(SAM, VLM) ≥ 0.85 | 留出集 3：自动通过 20/30，**0 个坏框**；坏框全部落在 A < 0.85 的 10 框里。主集：自动通过 23/40，1 个坏框 |

> [!IMPORTANT]
> **无人机外部验证（第三轮，DUT Anti-UAV，30 个精修框 + 6 个零框，见第 7 节）：E1 在无人机上的提升没有得到确认。**
> 点估计 +0.023（0.837 → 0.860，IoU≥0.90 从 9/30 增加到 16/30）和 COCO 方向一致，但 CI 为 [−0.002, +0.045]，下界略低于 0，没过线；非劣判定通过，即 E1 不伤害无人机框。
> 主要失败模式已经目视确认：**SAM 会漏掉细而淡的桨叶、护圈和桨盘模糊**，而 DUT 的 GT 把它们框在内。一致度信号在无人机上不可靠，自动通过池里有 4 个坏框。因此 E1 在 v5 中继续保持可选、默认关闭；用在无人机数据上时，必须配合 v5 的完整分流。
>
> **第四轮（业务确认：框要包含桨盘，见第 8 节）**：在第三轮数据上比较了 4 种「不让 SAM 丢桨盘」的规则，选出 X4（把 R1 框放大 10% 再给 SAM）。在 DUT **test 划分**的全新 30 框上，X4 − R1 = +0.021，CI [−0.001, +0.045]，**同样差一点没过线**；X4 与 E1 几乎相同（+0.002）。因此**不接入 v5**。
> 两个无人机集合并描述（60 框，非预注册）：E1 − R1 = **+0.021，CI [+0.005, +0.038]**，提升小但方向稳定。在全新的无人机集上，v5 现有 E1 路径加完整分流**自动通过 13/35 框，其中只有 1 个是 IoU 0.74 的边缘框**；其余坏框都进了人工。

> [!IMPORTANT]
> **第五轮（超小无人机 + 视频前后帧，见第 9 节）**：把局部放大后再给 SAM、取前后帧尺寸中位数，都没有效果。在有人工关键帧的视频里，**用前后人工关键帧校准 SAM 框（规则 A1）**在 8 段全新视频的 30 帧上得到确认：相对 E1 **+0.119 IoU，CI [+0.069, +0.168]**，按视频整群 CI 同样排除 0。增益主要来自**对齐标注员的框口径**（DUT tracking 的标注偏宽松），不是像素级更准。A1 已作为 `--sam-keyframe-calib` 接入 v5，默认关闭。

同时也有否定的结果：第一轮预注册的主方法 S0（所有框都交给 SAM）**没有通过**（+0.0134，CI [−0.017, +0.041]）。原因是 SAM 会改坏 VLM 已判为准确的框：干净框均值 0.966 → 0.826，例如网球拍 1.00 → 0.71、时钟 1.00 → 0.74。SAM 的掩码口径和 COCO 标注口径不一致，比如拍柄和手、表盘和外框。这与 v6 中 P2 重读 keep 框变差是同一个规律：**大模型判为不用改的框，就不要再动。**

## 2. 第一轮：主集 40 框（v6 留出集 1+2，已有 R1/P2 作答，CPU）

| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |
|---|---:|---:|---:|
| 输入缺陷粗框 | 0.6471 | 6/40 | 15/40 |
| M0 R1 | 0.8531 | 13/40 | 34/40 |
| H（v6 规则，2 次 VLM） | 0.8790 | 21/40 | 34/40 |
| **S0 SAM(R1) 守卫（预注册主方法）** | 0.8665 | 20/40 | 34/40 |
| SI SAM(输入框)，不用 VLM | 0.6274 | 4/40 | 9/40 |
| E1（探索性，看过数据后提出） | 0.8867 | 23/40 | – |

- S0 − M0 = +0.0134 [−0.0173, +0.0412]，**未通过**。守卫只回退了 2/40 框，加不加守卫结果几乎一样（+0.0003）。
- 分缺陷：松框 0.835 → 0.902，漂移 0.813 → 0.860，切边 0.844 → 0.861，**干净框 0.966 → 0.826**。
- 无 GT 信号：一致度 A 与 IoU 的 Spearman ρ = 0.45，SAM 自报分数 ρ = 0.54。
- SAM 框相对 GT 没有系统偏移：各边中位偏差都在 1 px 以内，不需要校准。

## 3. 第二轮：E1 确认（留出集 3，30 框）

| 方案 | 均值 IoU | IoU≥0.90 | IoU≥0.75 |
|---|---:|---:|---:|
| 输入缺陷粗框 | 0.6235 | 4/30 | 8/30 |
| M0 R1 | 0.8086 | 7/30 | 23/30 |
| S0 SAM(R1) 守卫（全部框） | 0.8298 | 10/30 | 23/30 |
| **E1** | **0.8359** | **13/30** | **25/30** |
| SI 不用 VLM | 0.6103 | 0/30 | 5/30 |

R1 判 refine 21 框、keep 9 框。E1−M0 = +0.0272 [+0.0107, +0.0443]，**通过**。S0−M0 = +0.0211 [−0.0082, +0.0493]，再次没有过线。E1 两处变差：背包 0.811 → 0.749（SAM 收进了背带口径之外），盆栽 0.943 → 0.855。keep 的 9 框里有 5 个是我看不清、如实保持原框的（香蕉堆、西兰花、遮挡的雪板、拥挤人群、模糊的鸟）。这些框在 E1 下不变，由一致度信号和低置信信号送人工。

## 4. 笔记本 GPU（RTX 4060 Laptop）实测

| 设备 | 环境 | 58 张图 / 196 个提示框 | 每图编码 | 每框解码 |
|---|---|---:|---:|---:|
| CPU | torch 2.15.0+cpu | 93.9 s | 1431 ms | 48 ms |
| **GPU RTX 4060 Laptop** | torch 2.11.0+cu128 | **7.9 s** | **77 ms** | **13 ms** |

整体快约 12 倍。CPU 与 GPU 输出一致性：主集 196 个框中 190 个完全相同，最大差 1 px，最低 IoU 0.987；留出集 3 的 60 个框全部相同。照此计算，1 万帧在笔记本 GPU 上约 15 分钟（每帧 1 个框）。

## 5. 接入 v5（可选，默认关闭）

`python v5_prod_pipeline/aqe.py run ... --sam-env ..\_envs\sam2-cu128 --sam-device cuda`

- 开启后，流程按确认过的 E1 执行：S1（零框时）→ R1 → SAM，**跳过 R2**。只有 R1 判 refine 的框采用守卫后的 SAM 框；所有框都计算一致度 A，A < 0.85 时触发 `sam_disagree`，送人工。
- SAM 在独立环境里以子进程方式运行，v5 主环境仍然只依赖 Pillow；原 VLM 框保留在 `vlm_bbox_json` 中便于审计。旧的 run 数据库会自动补列。
- 单测：与 v7 后处理逐值一致、E1 路由（用假 worker 走真实子进程协议）、数据库迁移。

## 6. 环境与许可证

- 环境都在仓库外的同级目录 `..\_envs`（本机位于 E 盘，不占 C 盘），由 `env/setup_sam_env.py` 创建：`..\_envs\sam2-cpu`（CPU，1.1 GB）和 `...\sam2-cu128`（GPU，4.6 GB）。pip 使用 `--no-cache-dir`，GPU 环境下载时的临时文件放在 E 盘。PyPI 包经本机配置的清华镜像下载，torch 来自 download.pytorch.org。
- sam2 固定在官方提交 `2b90b9f5ceec907a1c18123530e92e794ad901a4`，权重 `sam2.1_hiera_tiny.pt` 的 SHA-256 为 `7402e0d8…be69`（156,008,466 字节），安装脚本会校验。
- 许可证：torch/torchvision 为 BSD-3-Clause；SAM 2 代码和 SAM 2.1 权重为 Apache-2.0（依据是安装包自带的 LICENSE 和 README「License」一节）；opencv-python-headless 为 Apache-2.0。

## 7. 第三轮：无人机外部验证（DUT Anti-UAV）

**数据**：HF `aegean-ai/dut-anti-uav` 验证集（卡片许可 Apache-2.0，人工标注 GT），扫描第 400–2599 行，避开 v4 用过的行，图片不入库。数据生成前因候选不足做过两次修订，均在作答之前、写入 PLAN：先扩大扫描范围，再把尺寸上限放宽到 0.8，最终分层为超小 10 / 小 8 / 中 8 / 大 4。另有 6 个单机零框任务。R1/S1 由 Claude 以 local_client 盲答，共 42 次 VLM 调用；GT 只在评测脚本读取。

| 方案（30 个精修框） | 均值 IoU | IoU≥0.90 | IoU≥0.75 |
|---|---:|---:|---:|
| 输入缺陷粗框 | 0.6323 | 6/30 | 8/30 |
| M0 R1 | 0.8365 | 9/30 | 23/30 |
| **E1** | **0.8596** | **16/30** | 24/30 |
| S0 所有框交给 SAM | 0.8568 | 16/30 | 24/30 |
| SI 只用 SAM、不用大模型 | 0.6434 | 5/30 | 11/30 |

- **预注册主判定**：E1 − M0 = +0.0230，95% CI [−0.0016, +0.0451] → **未满足**。18 框变好、7 框变差、5 框不变。
- **非劣判定**：CI 下界 −0.0016 > −0.02 → **满足**，E1 不伤害无人机框。
- 分尺寸（M0 → E1）：超小 0.771 → 0.793，小 0.889 → 0.910，中 0.847 → 0.877，大 0.874 → 0.889，各层方向一致，但每层只有 4–10 框。
- 零框 6 个（仅描述）：S1 粗框 0.375 → R1 0.852 → E1 0.834。6 个零框全部命中，SAM 在其中 3 个上变差，都是丢了桨叶。
- **v5 完整分流对照 GT**（集成运行，抽检关闭）：自动通过 12/36（均值 0.919），其中坏框 1 个；进人工 24/36，含 6 个坏框。
- **一致度信号 A ≥ 0.85 单独使用不可靠**：自动通过 23/36，其中 4 个坏框（COCO 留出集 3 上为 0 个）。
- **运行**：CPU 57 s、GPU 5.6 s（36 张图），CPU、GPU 与 v5 集成运行三者给出的框逐框完全一致。

**失败案例目视复核**（叠加图在本地 `runs/drone_audit/`，不入库）：

| 案例 | M0 → E1 | 原因 |
|---|---|---|
| DUT_01338 | 0.886 → 0.718 | SAM 丢了左侧淡色护圈；GT 和 R1 都包含（A = 0.71，已进人工） |
| DUT_00578（零框） | 0.908 → 0.746 | SAM 丢了在白墙背景上很淡的左侧桨叶 |
| DUT_01502（零框） | 0.838 → 0.750 | SAM 只保留机体和脚架，丢了两侧桨盘模糊 |
| DUT_01374 | 0.575 → 0.577 | GT 包含左右很淡的桨盘模糊，R1 和 SAM 都只框了机体和灯；两者一致（A = 0.93），**被自动通过的唯一坏框** |
| DUT_02037（成功） | 0.832 → 0.951 | 树丛里的伪装机体，SAM 准确贴出了暗色机体轮廓 |

**结论**：无人机上剩下的误差主要来自**桨叶和桨盘模糊算不算目标**这一口径问题，SAM 的分割口径（实体像素）与 DUT 的标注口径（含旋转桨盘）不一致。这不是靠调 SAM 阈值就能解决的。要在无人机上推进，需要先和业务方确认桨盘口径，再针对性尝试：大尺寸 SAM、按桨尖加点提示、或「SAM 只允许外扩、不允许收缩」之类的规则，每一种都需要新的确认集。

## 8. 第四轮：桨盘口径（业务确认要包含桨盘）

**4a 探索**（第三轮的 30 个无人机精修框，不新增 VLM 调用，CPU）：候选规则和选择标准先写进 PLAN，然后才运行。

| 规则 | 无人机 30 框 | COCO 留出集 3（描述） |
|---|---:|---:|
| R1 | 0.8365 | 0.8086 |
| E1 SAM 单掩码 | 0.8596 | **0.8359** |
| X1 外扩合并（R1 ∪ SAM） | 0.8516 | 0.8167 |
| **X4 提示框放大 10%** | **0.8695** | 0.8303 |
| X2 多掩码取最大 | 0.8544 | 0.8137 |
| X3 多掩码最大 + 外扩合并 | 0.8408 | 0.8005 |

「只外扩」的规则（X1、X3）都**不如** E1：它们虽然避免了丢桨盘，但也丢掉了 SAM 收紧松框的收益。X4 胜出并冻结。

**4b 确认**（DUT Anti-UAV **test 划分**，此前从未查看；30 个精修框 + 6 个零框；R1/S1 由 Claude 以 local_client 盲答，共 41 次调用）：

| 方案（30 个精修框） | 均值 IoU | IoU≥0.90 | IoU≥0.75 |
|---|---:|---:|---:|
| 输入缺陷粗框 | 0.6528 | 6/30 | 11/30 |
| R1 | 0.8586 | 16/30 | 23/30 |
| E1 | 0.8778 | 17/30 | 25/30 |
| **X4（冻结）** | **0.8798** | **18/30** | **26/30** |
| 只用 SAM、不用大模型 | 0.6292 | 2/30 | 9/30 |

- **预注册主判定**：X4 − R1 = +0.0212，95% CI [−0.0014, +0.0450] → **未满足**；非劣判定满足。X4 − E1 = +0.0020，CI [−0.0098, +0.0140]。按规则 **X4 不接入 v5**；为测分流而写的 `--sam-policy x4` 实验代码已撤回。
- 零框：5 个命中（S1 0.438 → R1 0.830 → E1 0.842 → X4 0.866），1 个超小目标拒答。
- 超小目标仍是最难的一层：R1 0.752 → X4 0.792；剩下的坏框大多是超小无人机。

**两个无人机集合并描述**（60 框，非预注册；E1 在两个无人机集评分之前就已固定，没有选择偏差）：

| 对比 | 均值差 | 95% CI |
|---|---:|---|
| E1 − R1 | **+0.0211** | **[+0.0052, +0.0384]** |
| X4 − R1 | +0.0270 | [+0.0119, +0.0439]（X4 含选择偏差，仅作参考） |
| X4 − E1 | +0.0059 | [−0.0031, +0.0153] |

**v5 完整分流在全新无人机集上的表现**（集成运行，GPU，抽检关闭，事后描述）：

| 策略 | 自动通过 | 其中坏框（IoU<0.75） | 进人工 | 其中坏框 |
|---|---:|---:|---:|---:|
| **E1（v5 现有路径）** | 13/35（均值 0.934） | 1 个（DUT_01195，0.74） | 22/35 | 5 |
| X4（实验分支，未合入） | 16/35（均值 0.932） | 0 | 19/35 | 5 |

**结论**：在「包含桨盘」的口径下，没有找到比 E1 更好、且经过确认的 SAM 后处理规则。E1 在无人机上的提升约 +0.02 IoU：每个 30 框的集都不显著，合并 60 框时下界大于 0。更有实际价值的是分流：v5 的 E1 路径加完整分流，在全新无人机数据上自动通过约 37% 的框，坏框几乎都进了人工。下一步要提升无人机精度，应该针对**超小目标**（例如利用视频前后帧），而不是继续调 SAM 后处理。

## 9. 第五轮：超小无人机 + 视频前后帧

**诊断**（第三、四轮已有的 20 个超小精修框，全部为 1920×1080 图，CPU；`scripts/09_diag_tiny.py`）：

| 方案 | 均值 IoU |
|---|---:|
| R1 | 0.761 |
| E1 | 0.791 |
| SAM 用 GT 框提示（诊断用上限，原图） | 0.844 |
| 同上，放大局部 3 / 5 / 8 / 16 倍 | 0.853 / 0.839 / 0.842 / 0.841 |
| SAM 用 R1 框提示，放大局部 | 0.754–0.780 |

SAM 的分辨率不是瓶颈，放大局部的方案放弃。剩余误差有三个来源：R1 在松框上失败；SAM 相对 GT 系统性偏小（右边、下边中位约 −1 px）；GT 本身逐帧抖动约 ±1 px。

**数据**：DUT Anti-UAV `tracking` 配置的 test 划分（20 段视频，24,804 帧，每帧有 GT；同一数据集卡片，许可 Apache-2.0；图片不入库）。12 段合格视频只按元数据、用种子分成探索组 4 段和确认组 8 段。中心帧都是超小目标；t±16 帧的 GT 作为模拟的人工关键帧，相当于每 32 帧有一个人工关键帧。R1 由 Claude 以 local_client 盲答：探索 12 次、确认 30 次，作答时看不到关键帧和前后帧。

**候选规则**（只作用于短边 < 35 px 的框）：B1 不需要关键帧，取前后 ±2、±4 帧 SAM 框宽高的中位数；A1 在前后关键帧上测量 SAM 框相对人工框的各边偏差，用它校正 t 帧的 SAM 框；A2 在 A1 基础上让 R1 判 keep 的框也用 SAM。探索集 12 帧上 E1 0.595、B1 0.603、A1 0.645、A2 0.623，按预注册规则冻结 A1 和 B1，检验顺序为 A1 → B1。

**确认**（8 段全新视频，30 帧，CPU；`results/track_confirm.md`）：

| 方案 | 均值 IoU | IoU≥0.75 | 中心误差（/GT 短边） |
|---|---:|---:|---:|
| 输入缺陷粗框 | 0.651 | 12/30 | 0.139 |
| R1 | 0.627 | 7/30 | 0.084 |
| E1（v5 现有） | 0.639 | 7/30 | 0.076 |
| B1 前后帧尺寸中位数 | 0.639 | 7/30 | 0.076 |
| **A1 关键帧校准** | **0.758** | **18/30** | 0.079 |
| INTERP 两个关键帧线性插值（参照） | 0.390 | 4/30 | – |

- **预注册主判定**：A1 − E1 = **+0.119，按帧 CI [+0.069, +0.168] → 确认**；按视频整群 CI [+0.038, +0.197] 同样排除 0。23 帧变好、5 帧变差。按固定顺序再检验 B1：+0.001，CI [−0.010, +0.013] → 未通过。
- **口径**：DUT tracking 的标注比 detection 宽松得多，而且各段视频不一样。在探索帧的叠加图上，video19 的 GT 高度约为无人机可见高度的 2 倍；video08 则较贴边。R1 和 SAM 都按「紧贴外缘」出框，所以对这套 GT 的 IoU 普遍偏低，R1 甚至低于输入粗框。但它们的定位是准的：中心误差约为 GT 短边的 0.08，30 帧全部在 0.25 以内。A1 的增益几乎全部来自**从人工关键帧学到标注口径**：GT 贴边的视频（video02/05/07/14）上 A1 与 E1 相当或略差，GT 宽松的视频（video13/17/18/20）上大幅提升。
- **风险**：关键帧与本帧的人工口径不一致时，A1 会把这种不一致带进来。最明显的是 video14_00198：0.916 → 0.665，前后关键帧的人工框比本帧 GT 高很多。INTERP 只有 0.39，说明 32 帧内无人机或相机的运动很大，关键帧的位置不能直接搬用，能迁移的只有框口径。
- **接入 v5**：`--sam-keyframe-calib`，默认关闭。在确认集上用 v5 复跑（复用 R1 答案，CPU），与本模块的 A1 逐框最大相差 0.048 px。集成检查中发现，校准会把个别框的短边放大到 35 px 以上，使它绕过超小目标复核；A1 只确认了精度，没有确认分流，所以已改为按校准前的框判断超小目标。修正后，30 个框全部进入人工复核。

**本轮对「超小目标能不能更准」的回答**：没有人工关键帧时，本轮没有找到能通过确认的改进。有人工关键帧时，A1 能让自动框明显更接近标注员自己的口径，这对视频标注流程直接有用；但它是**口径对齐**，不是像素更准。在贴边口径的数据上，A1 的效果没有单独验证，因为 DUT detection 没有序列。

## 10. 局限与下一步

1. 规则 E1 的预注册确认只在 COCO 上通过（共 70 个粗框精修框），所用 GT 是由多边形掩码外接得到的，这种口径对 SAM 有利。在无人机数据上，两轮各 30 框都没有单独过线，合并 60 框的描述性 CI 才排除 0（第 7、8 节）。真实业务的标注规范（影子、配件、遮挡部分）仍需在业务数据上抽样复核；桨盘口径已确认为「包含」。
2. 零框流程（S1 → R1 → SAM）：v5 演示集 4 个零框从 0.836 到 0.875，第三轮 6 个零框从 0.852 到 0.834，第四轮 5 个零框从 0.830 到 0.842，方向不一致，样本都不足以下结论。
3. VLM 判为 keep 但其实看不清的框，E1 不会改动，需要靠人工。下一步可以把「看不清」从 keep 中单独拆出来作为一类，直接送人工。
4. 一致度信号 A 在 COCO 上有效，在无人机上会漏掉「VLM 和 SAM 同时漏了桨盘」的情况。无人机数据不应单独依赖 A，需要配合 v5 的完整分流：第三轮完整分流拦下了 7 个坏框中的 6 个，第四轮（E1 路径）拦下了 6 个中的 5 个，漏掉的是一个 IoU 0.74 的边缘框。
5. 无人机上剩下的大误差集中在**超小目标**（短边 < 35 px，两集合并后 R1 0.761 → E1 0.791）。第五轮（第 9 节）确认了需要人工关键帧的 A1；没有关键帧时仍没有有效办法，放大局部和前后帧尺寸中位数都已否定。A1 下一步要在业务序列上验证：用真实人工关键帧，并先检查关键帧与中间帧的标注口径是否一致。
6. 下一轮最有价值的是在真实业务帧上跑 E1 并做人工抽检，在验收台中回填 `human_verdict`。

## 11. 复现

```powershell
python v7_sam_refine/env/setup_sam_env.py                                   # CPU 环境（约 1 GB 下载）
python v7_sam_refine/env/setup_sam_env.py --env-dir ..\_envs\sam2-cu128 --torch-index cu128 --tmp-dir ..\_envs\_tmp --reuse-checkpoint ..\_envs\sam2-cpu\checkpoints\sam2.1_hiera_tiny.pt
..\_envs\sam2-cpu\Scripts\python.exe v7_sam_refine/scripts/01_run_sam.py --device cpu
..\_envs\sam2-cpu\Scripts\python.exe v7_sam_refine/scripts/01_run_sam.py --device cpu --sets heldout3 --tag heldout3
python v7_sam_refine/scripts/02_eval.py                                     # → results/sam_eval.md
# 无人机外部验证
python v7_sam_refine/scripts/03_prepare_drone_set.py                        # DUT Anti-UAV，约 36 张图，gitignored
python v5_prod_pipeline/aqe.py run --input v7_sam_refine/data/drone/input/images --tasks v7_sam_refine/data/drone/input/tasks.csv --workdir v7_sam_refine/runs/drone_r1 --audit-rate 0
#   作答 S1/R1 队列 → aqe.py import → aqe.py run（直到零框的 R1 也已应用）
..\_envs\sam2-cpu\Scripts\python.exe v7_sam_refine/scripts/01_run_sam.py --device cpu --sets drone --tag drone
python v7_sam_refine/scripts/04_eval_drone.py                               # → results/drone_eval.md
# 第四轮：桨盘口径
..\_envs\sam2-cpu\Scripts\python.exe v7_sam_refine/scripts/01_run_sam.py --device cpu --sets drone,heldout3 --tag r4explore --multimask --expand-prompt 0.10
python v7_sam_refine/scripts/05_explore_rules.py                            # → results/drone_rules_explore.md, frozen_rule.json
python v7_sam_refine/scripts/03_prepare_drone_set.py --name drone2          # DUT test 划分确认集
python v5_prod_pipeline/aqe.py run --input v7_sam_refine/data/drone2/input/images --tasks v7_sam_refine/data/drone2/input/tasks.csv --workdir v7_sam_refine/runs/drone2_r1 --audit-rate 0
#   作答 S1/R1 队列 → aqe.py import → aqe.py run（直到零框的 R1 也已应用）
..\_envs\sam2-cpu\Scripts\python.exe v7_sam_refine/scripts/01_run_sam.py --device cpu --sets drone2 --tag drone2 --multimask --expand-prompt 0.10
python v7_sam_refine/scripts/06_confirm_rule.py                             # → results/drone2_confirm.md
python v7_sam_refine/scripts/07_pooled_drone.py                             # → results/drone_pooled.md（合并描述）
# 第五轮：超小无人机 + 视频前后帧
..\_envs\sam2-cpu\Scripts\python.exe v7_sam_refine/scripts/09_diag_tiny.py --device cpu   # 诊断 → results/r5_diag_tiny_cpu.json
python v7_sam_refine/scripts/08_scan_dut_tracking.py                        # tracking 元数据（不下载图片）
python v7_sam_refine/scripts/10_prepare_track_set.py --name track_explore --context 2,4
python v5_prod_pipeline/aqe.py run --input v7_sam_refine/data/track_explore/input/images --workdir v7_sam_refine/runs/track_explore_r1 --audit-rate 0
#   作答 R1 队列 → aqe.py import → aqe.py run（R1 已应用即可，R2 不作答）
..\_envs\sam2-cpu\Scripts\python.exe v7_sam_refine/scripts/11_run_track_sam.py --set track_explore --device cpu
python v7_sam_refine/scripts/12_eval_track.py --set track_explore           # → results/track_explore.md, frozen_rule_r5.json
python v7_sam_refine/scripts/10_prepare_track_set.py --name track_confirm --context 2,4
#   同上：R1（runs/track_confirm_r1）→ 11_run_track_sam.py --set track_confirm
python v7_sam_refine/scripts/12_eval_track.py --set track_confirm           # → results/track_confirm.md
python v7_sam_refine/scripts/13_v5_a1_check.py --build                      # v5 集成复跑（命令见脚本说明）后 --compare
```

逐框数据：[results/sam_eval.md](results/sam_eval.md)、[results/sam_eval.csv](results/sam_eval.csv)、[results/sam_confirm_heldout3.csv](results/sam_confirm_heldout3.csv)、[results/drone_eval.md](results/drone_eval.md)、[results/drone_eval.csv](results/drone_eval.csv)、[results/drone_rules_explore.md](results/drone_rules_explore.md)、[results/drone2_confirm.md](results/drone2_confirm.md)、[results/drone2_confirm.csv](results/drone2_confirm.csv)、[results/drone_pooled.md](results/drone_pooled.md)、[results/track_explore.md](results/track_explore.md)、[results/track_confirm.md](results/track_confirm.md)（及同名 CSV）。原始 SAM 输出（只含框坐标，不含图片）：`results/sam_outputs_*.json`。
