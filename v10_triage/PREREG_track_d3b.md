# Track D3b 预注册：无框独立定位交叉核对（Qwen4，fresh1 / fresh2）

- 日期：2026-12-12。写于运行 `scripts/07_qwen4_boxless_crosscheck.py` 之前；规则、阈值和提示词在下面冻结，跑完后不再修改。
- 只新增文件：`REPORT.md`、`PREREG*.md`、`scripts/06_qwen4_crosscheck.py` 不改。

## 背景

Track D3（`results/track_d3_sam3_qwen4_crosscheck.md`）让 Qwen4 看画着 SAM 3 红框的裁剪图。结果 Qwen4 基本照着红框复述，自动通过的框里坏框率只从 7.6% 降到 7.3%，没压到预注册的 5% 以下。D3b 不画任何框，看 Qwen4 自己能否找出同一个目标。

## 做法

- **对象**：v10 第一轮冻结规则（`triage_rule.FROZEN`）判为 `KEEP` / `REPLACE` 的自动通过项。fresh1 共 157 个，fresh2 共 34 个；fresh2 也按第一轮规则取。
- **看的图**：以 SAM 3 建议框（KEEP 时是原框，REPLACE 时是 SAM 3 框）为中心，用 v4 的 1.6× 正方形裁剪（`compute_square_crop`），缩放到 512×512。**图上不画任何框**。
- **提问**：找出离图像中心 `(500, 500)` 最近的那个 `{label}`，回答 `found`、`bbox_2d`（0–1000）和 `crowded`（裁剪图里是否有其它同类目标）。提示词见脚本里的 `build_boxless_prompt`，有单元测试锁定。
- **模型**：Basalt `qwen4-35b-a3b`，`reasoning_effort="none"`，temperature 0.1，`max_tokens` 1024。
- **一致度**：`agree = IoU(Qwen4 框, 建议框)`。没找到或答案无效时记为 0。

## 规则（不读真值）

自动通过项满足下列任一条件就改送人工：

1. Qwen4 没找到目标，或者答案无法解析（agree = 0）；
2. `agree < t`；
3. （带 `+crowded` 的变体）Qwen4 回答 `crowded = true`，并且 `agree < 0.85`。

`t` 取 0.65 / 0.70 / 0.75 / 0.80 / 0.85，全部报告。

**主配置（事先冻结）**：`t = 0.75 + crowded`。

## 指标与判定

指标沿用 v10 和 D3：
- 送人工比例，分母是全部题，含第一轮本来就送审的；
- 自动通过框中的坏框率，坏框指终框与真值 IoU < 0.75；
- 大错数（IoU < 0.5）；
- 拥挤场景的坏框数；
- 自动通过框的平均 IoU。

**判定**：主配置在 fresh1 和 fresh2 上，自动通过坏框率都 **< 5%**，并且 fresh1 送人工比例 **≤ 30%**，才算通过。

## 探索性消融（不参与判定）

一致度达标、自动通过时，把终框换成 Qwen4 框，或者换成两框的坐标均值，看坏框率和平均 IoU 的变化。

## 局限

- fresh1 和 fresh2 在 v10 第一、二轮和 D3 中都用过，算不上从未见过的新题。本轮只冻结了 D3b 自己的规则，结果不能当作独立确认。
- fresh2 只有 44 题，其中 84% 是拥挤场景，判定的统计力很弱。
