# v8：本地模型能否替代 Claude 作答（同一张卷）

v5–v7 的流水线里，S1（零框找目标）和 R1（粗框精修）都是 Claude 作答的：效果有了，但部署不了，也不能用在不能外传的数据上。v8 让一个能在自己机器上部署的开源多模态模型去答**同一张卷**，按预注册的判定线和 Claude 逐题比较。

- 预注册：[`PREREG.md`](PREREG.md)，修订：[`PREREG_AMEND1.md`](PREREG_AMEND1.md)（改在 GPU 上跑，补开思考运行）。
- 结果：[`REPORT.md`](REPORT.md)；逐题明细在 `results/*_vs_claude.csv`。

**结论**（98 道非超小题，两条预注册判定）

三个本地模型、四种配置，全部不能替代 Claude，也没有一个比原始粗框（0.635）好：

| 作答 | R1 平均 IoU |
|---|---:|
| Claude | 0.856 |
| Gemma 4 12B（关思考 / 开思考） | 0.594 / 0.632 |
| qwen3.5:9b | 0.597 |
| qwen3-vl:8b-instruct | 0.479 |

- 原因不是认不出目标，而是不会读我们画的 0–100 标尺。本地模型的坐标基本不随目标位置变化：中心坐标的回归斜率只有 0.24–0.74，Claude 是 0.96。
- 速度不是问题：GPU 上每题 2.8–5 s。

## 同一张卷是怎么保证的

**题目**
- 5 个集：v6 heldout、heldout2、heldout3（COCO）和 v7 drone、drone2（DUT Anti-UAV）。
- 只评真值短边 ≥ 35 px 的目标。

**Claude 基线**
- 用 v5 的 `--warm-cache` 复用 Claude 当时存下的答案，不写任何新答案。
- 缓存只命中逐字节相同的请求（阶段、提示词、渲染图都要相同），所以复跑全部命中就说明卷子没变。
- 这一点已实测：5 个集共 142 题全部命中；R1 框和请求图都和原运行一致。

**本地模型作答**
- 走 v5 的生产入口 `aqe.py run --provider ollama`，和部署时同一条路径。
- 打分脚本会逐题核对：本地模型看到的请求图要和 Claude 当时看到的 SHA-256 相同。

**SAM 和分流**
- 两边都接 v7 确认的规则 E1：R1 之后接守卫 SAM，跳过 R2。
- 两边都走同样的 v5 分流设置。

## 复现

前提：
- 主机 Ollama 经 SSH 隧道接在 `127.0.0.1:11435`，并且已经拉取模型。
- 用 v7 的 `env/setup_sam_env.py` 建好 SAM 环境（下文以 `<sam-env>` 代指）。

```powershell
# 1) Claude 基线：复用已存答案，接 SAM（不调用任何模型）
python v8_local_vlm/scripts/01_run_sets.py --answerer claude-cache --sam-env <sam-env>
# 2) 本地模型：关思考（主判定）和开思考（次要）
python v8_local_vlm/scripts/01_run_sets.py --answerer ollama --model gemma4:12b-it-q4_K_M --think off --sam-env <sam-env>
python v8_local_vlm/scripts/01_run_sets.py --answerer ollama --model gemma4:12b-it-q4_K_M --think on --sam-env <sam-env>
# 3) 打分（只在这一步读真值），以及失败案例拼图（只存本机）
python -I v8_local_vlm/scripts/02_eval.py --model-tag gemma4-12b-it-q4_K_M_think-off_e1
python -I v8_local_vlm/scripts/03_overlay.py --model-tag gemma4-12b-it-q4_K_M_think-off_e1
```

v5 的 Ollama 接口新增了环境变量 `OLLAMA_THINK=on/off`，用来开关思考模型的思考。不设置这个变量时，行为和缓存键都与以前完全一样。

## 文件

| 文件 | 作用 |
|---|---|
| `scripts/01_run_sets.py` | 按 Claude 原运行存下的配置，在每个集上跑 v5 生产入口；工作目录在 `runs/<集>__<标签>`，含日志和回执 |
| `scripts/02_eval.py` | 同卷核对 + 按预注册打分，输出 `results/<标签>_vs_claude.md/.csv` |
| `scripts/03_overlay.py` | 本地模型落后 Claude 最多的题的叠加图（`results/*.jpg`，gitignore，不进仓库） |
| `scripts/04_coord_bias.py` | 失败原因分析（描述性）：把框和真值换算到 0–100 标尺坐标后做回归，看作答者读标尺准不准 |
| `scripts/lvlm_common.py` | 共用的统计函数和判定线（IoU、bootstrap 与 v6 相同） |
| `tests/` | 8 个单元测试，只用合成数据 |

`runs/` 不进仓库，里面有图片、渲染图、SAM 输出和数据库。
