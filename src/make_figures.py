#!/usr/bin/env python3
"""生成作业 notebook 用的全部图表（静态 PNG，浅色主题）。

配色取自 dataviz skill 的验证过的默认调色板：
  categorical  #2a78d6 blue / #eb6834 orange —— validate_palette.js light + dark 全部 PASS
  status       #0ca30c good / #d03b3b critical —— 始终配 KEEP / DROP 文字标签
  surface #fcfcfb · ink #0b0b0b · secondary #52514e · muted #898781 · grid #e1e0d9

标签一律英文（本机无中文字体，matplotlib 会画方块）；notebook 的说明文字用中文。
单一坐标轴、>=2 系列带图例、细线、选择性直接标注、hairline 实线网格。

运行：python3 src/make_figures.py
"""
from __future__ import annotations

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from filters import load_config  # noqa: E402

OUT = ROOT / "outputs"
FIG = OUT / "figures"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": SECONDARY,
    "ytick.color": SECONDARY,
    "axes.edgecolor": GRID,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "font.size": 10,
    "font.family": "DejaVu Sans",
})


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return 0.0


def style(ax, y_grid=True):
    ax.set_axisbelow(True)
    if y_grid:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=SECONDARY, length=0)


def save(fig, name: str):
    path = FIG / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", path)


def threshold_line(ax, t: float, text: str):
    ax.axvline(t, color=INK, linewidth=1.4)
    y = ax.get_ylim()[1]
    ax.text(t, y * 0.94, "  " + text, color=INK, fontsize=9, va="top", ha="left")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    rows = read_csv(OUT / "evidence.csv")
    stats = read_csv(OUT / "filter_stats.csv")
    speed = read_csv(OUT / "speedup.csv")
    rng = random.Random(20261123)

    keep_expected = [r for r in rows if r["expect"] == "keep"]
    drop_expected = [r for r in rows if r["expect"] == "drop"]

    # 1) 美学：按标准答案分两组画 clarity 分布 + 阈值线（2 系列 → 图例）
    sig = str(cfg["aesthetic_signal"])
    t_aes = float(cfg["aesthetic_max"])
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.hist([[num(r, sig) for r in keep_expected], [num(r, sig) for r in drop_expected]],
            bins=30, color=[BLUE, ORANGE], alpha=0.85, rwidth=0.94,
            label=["Expected keep", "Expected drop"])
    threshold_line(ax, t_aes, f"threshold {t_aes:.2f} (drop if >)")
    ax.set_xlabel(f"{sig} (edge energy)")
    ax.set_ylabel("Samples")
    ax.set_title("Aesthetic filter: score distribution and threshold")
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    save(fig, "dist_aesthetic.png")

    # 2) 对齐：align 只有 0.15 / 1.0 两个取值，单系列柱状 + 阈值线
    counts = Counter(round(num(r, "align"), 2) for r in rows)
    xs = sorted(counts)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    bars = ax.bar(xs, [counts[x] for x in xs], width=0.12, color=BLUE)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8,
                str(int(b.get_height())), ha="center", color=INK, fontsize=9)
    threshold_line(ax, 0.5, "threshold 0.50 (drop if <)")
    ax.set_xticks(xs)
    ax.set_xlabel("alignment score")
    ax.set_ylabel("Samples")
    ax.set_title("Alignment filter: score distribution and threshold")
    ax.set_xlim(0, 1.15)
    style(ax)
    save(fig, "dist_alignment.png")

    # 3) 安全/水印：两个信号分面（各自一个 y 轴，不是双轴）
    specs = [
        ("bottom_band_dark", float(cfg.get("safety_bottom_band_dark_gt", 0.7333)),
         f"threshold {float(cfg.get('safety_bottom_band_dark_gt', 0.7333)):.3f} (drop if >)"),
        ("top_stddev", float(cfg.get("safety_top_stddev_lt", 21.368)),
         f"threshold {float(cfg.get('safety_top_stddev_lt', 21.368)):.1f} (drop if <)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    for ax, (key, t, label) in zip(axes, specs):
        ax.hist([[num(r, key) for r in keep_expected], [num(r, key) for r in drop_expected]],
                bins=25, color=[BLUE, ORANGE], alpha=0.85, rwidth=0.94,
                label=["Expected keep", "Expected drop"])
        threshold_line(ax, t, label)
        ax.set_xlabel(key)
        ax.set_title("Watermark band" if key == "bottom_band_dark" else "Ad banner")
        style(ax)
    axes[0].set_ylabel("Samples")
    fig.legend(handles=[Patch(color=BLUE, label="Expected keep"),
                        Patch(color=ORANGE, label="Expected drop")],
               frameon=False, loc="upper center", ncol=2)
    fig.suptitle("Safety / watermark filter: two signals, calibrated separately", y=1.02)
    fig.tight_layout()
    save(fig, "dist_safety.png")

    # 4) 从 1000 到 219 的淘汰构成（单轴水平条；保留用状态色 + KEPT 文字）
    stages = [(r["环节"], int(r["新增淘汰"])) for r in stats
              if r["环节"] != "合计" and r["新增淘汰"]]
    kept = sum(1 for r in rows if r["decision"] == "keep")
    labels = [name for name, _ in stages] + ["KEPT"]
    values = [v for _, v in stages] + [kept]
    colors = [BLUE] * len(stages) + [GOOD]
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    bars = ax.barh(range(len(labels)), values, color=colors, height=0.6)
    for b in bars:
        ax.text(b.get_width() + 8, b.get_y() + b.get_height() / 2,
                str(int(b.get_width())), va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Samples")
    ax.set_title("From 1000 samples to %d kept" % kept)
    ax.set_xlim(0, max(values) * 1.18)
    ax.legend(handles=[Patch(color=BLUE, label="Newly dropped at this stage"),
                       Patch(color=GOOD, label="KEPT (status: good)")],
              frameon=False, loc="lower right")
    style(ax, y_grid=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    total_indep = sum(int(r["独立命中数"]) for r in stats if r["环节"] != "合计")
    cumulative = sum(v for _, v in stages)
    fig.text(0.01, -0.03,
             f"Independent hits {total_indep} > cumulative drops {cumulative}: "
             f"{total_indep - cumulative} multi-label overlaps",
             color=SECONDARY, fontsize=9)
    save(fig, "washout.png")

    # 5) 分布式证据：两个子图，各自单轴（禁止双轴）
    xs = [int(r["num_cpus"]) for r in speed]
    secs = [float(r["seconds"]) for r in speed]
    spd = [float(r["speedup_vs_1"]) for r in speed]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    bars = axes[0].bar(xs, secs, color=BLUE, width=0.5)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
                     f"{b.get_height():.1f}s", ha="center", color=INK, fontsize=9)
    axes[0].set_title("Wall time (seconds)")
    axes[0].set_xlabel("Ray workers (num_cpus)")
    axes[0].set_xticks(xs)
    axes[0].set_ylim(0, max(secs) * 1.2)
    style(axes[0])
    axes[1].plot(xs, spd, color=BLUE, linewidth=2, marker="o", markersize=8,
                 markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=2)
    axes[1].text(xs[-1], spd[-1], f" x{spd[-1]:.2f}", color=INK, fontsize=9, va="bottom")
    axes[1].set_title("Speedup vs 1 worker")
    axes[1].set_xlabel("Ray workers (num_cpus)")
    axes[1].set_xticks(xs)
    axes[1].set_ylim(0, max(spd) * 1.25)
    style(axes[1])
    fig.tight_layout()
    save(fig, "speedup.png")

    # 6) 保留 vs 淘汰样例网格（状态色 + KEEP/DROP 文字标签）
    kept_rows = [r for r in rows if r["decision"] == "keep"]
    drop_rows = [r for r in rows if r["decision"] == "drop"]
    by_tag = defaultdict(list)
    for r in drop_rows:
        by_tag[r["tags"].split(";")[0] if r["tags"] else "?"].append(r)
    picks = []
    for tag in sorted(by_tag):
        picks.append(rng.choice(by_tag[tag]))
    picks += rng.sample([r for r in drop_rows if r not in picks], max(0, 8 - len(picks)))
    picks = picks[:8]
    examples = rng.sample(kept_rows, 8) + picks
    rng.shuffle(examples)
    draw_grid(examples, "sample_grid.png", "Kept vs dropped examples (score + reason under each image)")

    # 7) 误差分析：误判 / 漏判各 8 条，优先 hard 边界样本
    fp = [r for r in rows if r["decision"] == "drop" and r["expect"] == "keep"]
    fn = [r for r in rows if r["decision"] == "keep" and r["expect"] == "drop"]
    fp.sort(key=lambda r: 0 if r["difficulty"] == "hard" else 1)
    fn.sort(key=lambda r: 0 if r["difficulty"] == "hard" else 1)
    errors = fp[:8] + fn[:8]
    draw_grid(errors, "error_grid.png", "Error cases: false positives (left) and misses (right)")


def short_label(r: dict) -> str:
    tag = r["tags"].split(";")[0] if r["tags"] else "?"
    if r["decision"] == "keep":
        return f"KEEP | {r['id'][:20]}\nclarity {r['clarity']} | align {r['align']}"
    return f"DROP | {tag}\nclarity {r['clarity']} | {r['difficulty']}"


def error_label(r: dict) -> str:
    kind = "FALSE POSITIVE" if r["expect"] == "keep" else "MISS"
    tag = r["tags"].split(";")[0] if r["tags"] else "?"
    return f"{kind} | expected {r['expect'].upper()}\ntag {tag} | {r['difficulty']} | clarity {r['clarity']}"


def draw_grid(items: list[dict], name: str, title: str):
    fig, axes = plt.subplots(4, 4, figsize=(12, 11))
    for ax, r in zip(axes.ravel(), items):
        try:
            ax.imshow(Image.open(r["image"]).convert("RGB"))
        except (OSError, FileNotFoundError):
            ax.text(0.5, 0.5, "image missing", ha="center", va="center", color=MUTED)
        ax.set_xticks([])
        ax.set_yticks([])
        label = error_label(r) if name == "error_grid.png" else short_label(r)
        ax.set_title(label, fontsize=7.5, color=INK, pad=4)
        status = GOOD if r["decision"] == "keep" else CRITICAL
        for spine in ax.spines.values():
            spine.set_color(status)
            spine.set_linewidth(2)
    for ax in axes.ravel()[len(items):]:
        ax.axis("off")
    fig.suptitle(title, color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, name)


if __name__ == "__main__":
    main()
