"""Render the portfolio hero overview chart (docs/results_overview.png) from verified repo results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def configure_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#E2E8F0",
        "axes.linewidth": 1.0,
        "savefig.facecolor": "#FFFFFF",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.grid(axis="x", linestyle=":", linewidth=0.8, color="#CBD5E1", alpha=0.8, zorder=0)


def draw_panel_v8(ax: plt.Axes) -> None:
    style_axes(ax)
    labels = [
        "Qwen4 原标尺 0–100",
        "INPUT 合成脏框",
        "Claude R1 标尺基线",
        "Qwen4 原生 0–1000",
        "Qwen4 原生 + T=0.80",
    ]
    vals = [0.4551, 0.6345, 0.8560, 0.8692, 0.8794]
    colors = ["#F87171", "#94A3B8", "#6366F1", "#0EA5E9", "#10B981"]
    notes = ["X轴右偏", "", "基线", "1.12s", "+0.0234*"]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.56, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0.8560, color="#6366F1", linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)

    for i, (bar, v, note) in enumerate(zip(bars, vals, notes)):
        is_best = i == len(vals) - 1
        txt = f"{v:.4f}" + (f"  ({note})" if note else "")
        ax.text(
            v + 0.015,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=8.8 if not is_best else 9.2,
            fontweight="bold" if is_best else "normal",
            color="#065F46" if is_best else "#1E293B",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, color="#1E293B")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0.0, 1.26)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("均值 IoU（越高越好）", fontsize=9.5, color="#475569", labelpad=6)
    ax.set_title("v8 本地精修 IoU（n = 98）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10, loc="left")


def draw_panel_v11(ax: plt.Axes) -> None:
    style_axes(ax)
    labels = [
        "Qwen4 Yes/No",
        "强模型 PVR/CTM/GTS",
        "Qwen4 原生定位 (D4)",
        "专训 YOLO11m (Track B)",
    ]
    vals = [59.4, 68.8, 75.0, 87.5]
    colors = ["#94A3B8", "#64748B", "#0EA5E9", "#10B981"]
    notes = ["FA 33.3%", "FA 8.3%", "FA 25.0% · 840ms", "FA 0.0% · 12.4ms"]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.52, color=colors, edgecolor="none", zorder=3)

    for i, (bar, v, note) in enumerate(zip(bars, vals, notes)):
        is_best = i == len(vals) - 1
        ax.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if is_best else "normal",
            color="#065F46" if is_best else "#1E293B",
        )
        ax.text(
            2.2,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=8.2,
            color="#FFFFFF",
            fontweight="bold" if is_best else "normal",
            zorder=4,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, color="#1E293B")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0, 108)
    ax.set_ylim(-0.82, len(labels) - 0.35)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("质检准确率（n_eval = 32）", fontsize=9.5, color="#475569", labelpad=6)
    ax.set_title("v11 夜间全景质检（bench40）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10, loc="left")
    ax.text(
        1.0, -0.64,
        "注：对照 SAM 3 文本提示在真实夜间全景下 96.9% 送人工；FA = 误报率",
        fontsize=8.0, color="#64748B",
    )


def draw_panel_v12(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.grid(axis="y", linestyle=":", linewidth=0.8, color="#CBD5E1", alpha=0.8, zorder=0)

    groups = ["Dirty\n(70% 脏标)", "Qwen4\n自动清洗", "Clean Oracle\n(真值上限)"]
    map50_95 = [0.5218, 0.6875, 0.7001]
    map75 = [0.5381, 0.7867, 0.8302]

    x = np.arange(len(groups))
    w = 0.34
    c1 = ["#94A3B8", "#10B981", "#334155"]
    c2 = ["#CBD5E1", "#6EE7B7", "#64748B"]

    b1 = ax.bar(x - w / 2, map50_95, width=w, color=c1, zorder=3, label="mAP50-95")
    b2 = ax.bar(x + w / 2, map75, width=w, color=c2, zorder=3, label="mAP75")

    for i, (r1, r2) in enumerate(zip(b1, b2)):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.015, f"{map50_95[i]:.3f}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold" if i == 1 else "normal",
                color="#065F46" if i == 1 else "#1E293B")
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.015, f"{map75[i]:.3f}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold" if i == 1 else "normal",
                color="#047857" if i == 1 else "#475569")

    # Legend patches cleanly tucked top-left without touching badge
    leg1 = patches.Patch(color="#475569", label="mAP50-95")
    leg2 = patches.Patch(color="#94A3B8", label="mAP75")
    ax.legend(handles=[leg1, leg2], loc="upper left", ncol=1, frameon=True, facecolor="#FFFFFF",
              edgecolor="#E2E8F0", fontsize=8.3)

    # Gap Recovery badge positioned cleanly top-right/center above Qwen4 + Oracle gap
    ax.annotate(
        "Gap Recovery 92.9%\n+0.1657 mAP50-95 (PASS)",
        xy=(1 - w / 2, 0.745),
        xytext=(1.38, 0.99),
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.1),
        arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.2, connectionstyle="arc3,rad=0.2"),
        zorder=5,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.2, color="#1E293B")
    ax.get_xticklabels()[1].set_fontweight("bold")
    ax.set_ylim(0.0, 1.14)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("测试集指标（n = 400）", fontsize=9.5, color="#475569")
    ax.set_title("v12 下游 YOLO11s 端到端收益（DUT）", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10, loc="left")


def main() -> None:
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), gridspec_kw={"width_ratios": [1.15, 1.1, 1.0]})

    draw_panel_v8(axes[0])
    draw_panel_v11(axes[1])
    draw_panel_v12(axes[2])

    fig.suptitle(
        "Annotation Quality Evaluation — 全本地双引擎核心实测结果",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        x=0.025,
        y=0.97,
        ha="left",
    )
    fig.text(
        0.025,
        0.905,
        "RTX 5060 Ti 16GB · 零云端 API · 全部基于公开数据集与预注册实验  |  * 表示配对 bootstrap 95% CI 显著超越 Claude R1 [+0.0025, +0.0457]",
        fontsize=9.3,
        color="#475569",
        ha="left",
    )

    fig.tight_layout(rect=[0.01, 0.02, 0.995, 0.875], w_pad=2.4)
    out = Path(__file__).resolve().parent / "results_overview.png"
    fig.savefig(out, dpi=220)
    print(f"Saved {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
