#!/usr/bin/env python3
"""模块二作业：三个过滤环节的判定函数 + 阈值自动标定。

只用 Pillow + 标准库（本机没有 pytesseract / torch / open_clip）。
判定依据（简化实现，notebook 里要写明）：
  - 美学：图像与自身平滑版的差 = 高频细节量；细节过少 = 模糊/低质
  - 对齐：caption 的光照描述与图像实测亮度是否一致
  - 安全/水印：底部整宽深色带（水印）、顶部纯色条（广告）、整图纯色（占位图）

    python3 src/filters.py
在 1000 条上按标准答案标定阈值（带误杀上限），打印分布与判对/误判/漏判，写出 config.yaml。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageStat

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.jsonl"
CONFIG = ROOT / "config.yaml"

# 标定前的占位值；跑完 calibrate 后以 config.yaml 为准。
PLACEHOLDER = {
    "aesthetic_signal": "detail",
    "aesthetic_direction": "lt",
    "aesthetic_max": 3.0,
    "alignment_min": 0.5,
}


# ---------- 一次算出全部信号 ----------

def _mean(im: Image.Image) -> float:
    return sum(ImageStat.Stat(im).mean) / 3


def _maxstd(im: Image.Image) -> float:
    return max(ImageStat.Stat(im).stddev)


def _ratio(im: Image.Image, lo: int, hi: int) -> float:
    hist = im.convert("L").histogram()
    total = sum(hist) or 1
    return sum(hist[lo:hi]) / total


def features(img: Image.Image, caption: str) -> dict:
    rgb = img.convert("RGB")
    w, h = rgb.size
    smooth = rgb.filter(ImageFilter.GaussianBlur(1.2))
    detail = _mean(ImageChops.difference(rgb, smooth))
    gray = rgb.convert("L")
    clarity = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    contrast = ImageStat.Stat(gray).stddev[0]

    brightness = _mean(rgb)
    band = "dark" if brightness < 80 else ("bright" if brightness > 175 else "moderate")
    c = caption.lower()
    has_light_word = any(k in c for k in ("dark", "bright", "moderate"))
    align = 1.0 if (has_light_word and band in c) else 0.15

    bottom_band = rgb.crop((0, int(h * 0.90), w, h))   # 水印深色带
    bottom = rgb.crop((0, int(h * 0.72), w, h))
    strip = rgb.crop((0, 0, w, 12))                    # 广告纯色条
    center = rgb.crop((int(w * 0.2), int(h * 0.35), int(w * 0.8), int(h * 0.65)))

    return {
        "detail": round(detail, 3),
        "clarity": round(clarity, 2),
        "contrast": round(contrast, 2),
        "brightness": round(brightness, 1),
        "band": band,
        "align": align,
        "bottom_band_dark": round(_ratio(bottom_band, 0, 60), 4),
        "bottom_white": round(_ratio(bottom, 205, 256), 4),
        "top_stddev": round(_maxstd(strip), 2),
        "whole_stddev": round(_maxstd(rgb), 2),
        "center_white": round(_ratio(center, 205, 256), 4),
    }


# ---------- 三个环节对外接口 ----------

def aesthetic(img: Image.Image):
    f = features(img, "")
    return f["detail"], {"detail": f["detail"], "clarity": f["clarity"]}


def alignment(img: Image.Image, caption: str):
    f = features(img, caption)
    return f["align"], {"band": f["band"], "brightness": f["brightness"]}


def watermark_and_safety(img: Image.Image, rules: list[tuple] | None = None):
    rules = rules or [("bottom_band_dark", "gt", 0.60), ("top_stddev", "lt", 20.0),
                      ("whole_stddev", "lt", 35.0)]
    f = features(img, "")
    hits = [f"{k} {d} {t}" for k, d, t in rules
            if (f[k] > t if d == "gt" else f[k] < t)]
    return (1.0 if hits else 0.0), {"hits": hits}


# ---------- 裁决 ----------

def rules_from_config(cfg: dict) -> list[tuple]:
    rules = []
    for k, v in cfg.items():
        if k.startswith("safety_") and (k.endswith("_gt") or k.endswith("_lt")):
            rules.append((k[len("safety_"):-3], k[-2:], float(v)))
    return rules


def load_config(path: Path | None = None) -> dict:
    path = path or CONFIG
    cfg = dict(PLACEHOLDER)
    if not path.exists():
        return cfg
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        try:
            cfg[k] = float(v)
        except ValueError:
            cfg[k] = v
    return cfg


def decide(row: dict, f: dict, cfg: dict) -> dict:
    """纯裁决：f 是已算好的信号，不再读图（pipeline 每个 worker 只算一次）。"""
    sig = str(cfg["aesthetic_signal"])
    d = str(cfg.get("aesthetic_direction", "lt"))
    t = float(cfg["aesthetic_max"])
    v = f[sig]
    hit_aes = (v > t) if d == "gt" else (v < t)
    reasons = []
    if hit_aes:
        reasons.append(f"低质({sig}={v} {'>' if d == 'gt' else '<'} {t})")
    if f["align"] < float(cfg["alignment_min"]):
        reasons.append(f"图文不对齐(align={f['align']} < {cfg['alignment_min']})")
    hits = [f"{k} {rule_d} {rule_t}" for k, rule_d, rule_t in rules_from_config(cfg)
            if k in f and (f[k] > rule_t if rule_d == "gt" else f[k] < rule_t)]
    if hits:
        reasons.append("安全/水印:" + ";".join(hits))
    return {**row, **f, "hit_rules": ";".join(reasons),
            "decision": "drop" if reasons else "keep"}


def judge(row: dict, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    f = features(Image.open(row["image"]).convert("RGB"), row["caption"])
    return decide(row, f, cfg)


# ---------- 阈值标定（带误杀上限，避免选出"全命中"的阈值） ----------

def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * q
    i = int(k)
    j = min(i + 1, len(xs) - 1)
    return xs[i] + (xs[j] - xs[i]) * (k - i)


def _confusion(preds: list[bool], labels: list[bool]):
    tp = sum(1 for p, y in zip(preds, labels) if p and y)
    fp = sum(1 for p, y in zip(preds, labels) if p and not y)
    fn = sum(1 for p, y in zip(preds, labels) if not p and y)
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return f1, tp, fp, fn


def search_threshold(pairs, key, label, direction, steps=60, max_fp_ratio=0.20):
    """遍历阈值选 F1 最高者，但要求误判 fp 不超过负例的 max_fp_ratio。"""
    values = [f[key] for f, _ in pairs]
    lo, hi = min(values), max(values)
    labels = [label in exp for _, exp in pairs]
    n_neg = sum(1 for y in labels if not y)
    max_fp = max(1, int(n_neg * max_fp_ratio))
    best = None
    fallback = None
    for i in range(1, steps):          # 跳过 lo / hi 两个极端阈值
        t = lo + (hi - lo) * i / steps
        preds = [(f[key] < t) if direction == "lt" else (f[key] > t) for f, _ in pairs]
        f1, tp, fp, fn = _confusion(preds, labels)
        if fallback is None or fp < fallback[3]:
            fallback = (f1, t, tp, fp, fn)
        if fp <= max_fp and (best is None or f1 > best[0]):
            best = (f1, t, tp, fp, fn)
    if best is None:
        best = fallback
    return key, direction, round(best[1], 4), round(best[0], 3), best[2], best[3], best[4]


def fit_safety(pairs, extra_candidates=()):
    """按单项与合并误报上限选择安全／水印规则。"""
    candidates = [("bottom_band_dark", "gt"), ("top_stddev", "lt"),
                  ("whole_stddev", "lt"), ("bottom_white", "gt"), ("center_white", "gt")]
    candidates.extend(extra_candidates)
    safety = [search_threshold(pairs, k, "safety_watermark", d) for k, d in candidates]
    safety.sort(key=lambda x: x[3], reverse=True)
    labels = ["safety_watermark" in e for _, e in pairs]
    n_neg = sum(1 for y in labels if not y)
    max_fp_merge = max(1, int(n_neg * 0.30))
    rules: list[tuple] = []
    merged = [False] * len(pairs)
    for s in safety:
        if s[3] < 0.25:
            continue
        trial = []
        for m, (f, _) in zip(merged, pairs):
            hit = (f[s[0]] > s[2]) if s[1] == "gt" else (f[s[0]] < s[2])
            trial.append(m or hit)
        _, _, fp, _ = _confusion(trial, labels)
        if fp <= max_fp_merge:
            rules.append((s[0], s[1], s[2]))
            merged = trial
    return safety, rules, _confusion(merged, labels)


def collect():
    data = []
    for line in open(MANIFEST):
        row = json.loads(line)
        f = features(Image.open(row["image"]).convert("RGB"), row["caption"])
        data.append((row, f, set(row["expected_hits"])))
    return data


def calibrate() -> None:
    data = collect()
    pairs = [(f, exp) for _, f, exp in data]
    print(f"== 自动标定：{len(data)} 条，标准答案来自 manifest.jsonl（误杀上限 20%）==")

    # 1) 美学：候选取 F1 最高
    aes = []
    for k in ("detail", "clarity", "contrast"):
        for d in ("lt", "gt"):   # 噪声/插值伪影会让低质图的细节量反而更高，两个方向都试
            aes.append(search_threshold(pairs, k, "aesthetic", d))
    aes.sort(key=lambda x: x[3], reverse=True)
    best_aes = aes[0]
    print("美学候选（信号 / 方向 / 阈值 / F1 / tp / fp / fn）：")
    for a in aes:
        print(f"  {a[0]:<12} {a[1]}  {a[2]:>8.3f}  F1={a[3]:.3f}  tp={a[4]:>3} fp={a[5]:>3} fn={a[6]:>3}")

    # 2) 对齐：分数只有 0.15 / 1.0，固定 0.5
    af1, atp, afp, afn = _confusion(
        [f["align"] < 0.5 for f, _ in pairs], ["alignment" in e for _, e in pairs])
    print(f"对齐：align < 0.5  F1={af1:.3f}  tp={atp} fp={afp} fn={afn}")

    # 3) 安全/水印：逐条规则受误杀上限约束，按 F1 从高到低逐个 OR 合并
    safety, rules, (mf1, mtp, mfp, mfn) = fit_safety(pairs)
    print("安全/水印候选：")
    for s in safety:
        print(f"  {s[0]:<18} {s[1]}  {s[2]:>8.3f}  F1={s[3]:.3f}  tp={s[4]:>3} fp={s[5]:>3} fn={s[6]:>3}")

    print(f"安全/水印合并后：{len(rules)} 条规则  F1={mf1:.3f}  tp={mtp} fp={mfp} fn={mfn}")
    for k, d, t in rules:
        print(f"    {k} {d} {t}")

    # 4) 各类信号分布（p10/p50/p90），给 notebook 画分布图
    groups: dict[str, list[dict]] = defaultdict(list)
    for row, f, _ in data:
        groups[row["tags"][0]].append(f)
    print("== 关键信号 p10/p50/p90 ==")
    keys = ("detail", "bottom_band_dark", "top_stddev", "whole_stddev")
    print(f"{'类别':<20} {'n':>4} " + " ".join(f"{k:>18}" for k in keys))
    for kind, fs in sorted(groups.items()):
        cells = [f"{_pct([f[k] for f in fs],.1):.2f}/"
                 f"{_pct([f[k] for f in fs],.5):.2f}/"
                 f"{_pct([f[k] for f in fs],.9):.2f}" for k in keys]
        print(f"{kind:<20} {len(fs):>4} " + " ".join(f"{c:>18}" for c in cells))

    # 5) 写 config.yaml
    lines = [
        "# 由 src/filters.py 在 1000 条样本上自动标定生成，重跑会覆盖",
        f"aesthetic_signal: {best_aes[0]}",
        f"aesthetic_direction: {best_aes[1]}",
        f"aesthetic_max: {best_aes[2]}",
        "alignment_min: 0.5",
    ]
    for k, d, t in rules:
        lines.append(f"safety_{k}_{d}: {t}")
    CONFIG.write_text("\n".join(lines) + "\n")
    print(f"已写出 {CONFIG}")

    # 6) 用标定结果跑一遍整体（复用已算好的 features，不重复读图）
    cfg = load_config()
    judged = [decide(row, f, cfg) for row, f, _ in data]
    keep = sum(1 for j in judged if j["decision"] == "keep")
    expected_keep = sum(1 for row, _, _ in data if row["expect"] == "keep")
    print(f"整体：输入 {len(judged)} 条，保留 {keep} 条，淘汰 {len(judged)-keep} 条"
          f"（标准答案应保留 {expected_keep} 条）")


if __name__ == "__main__":
    calibrate()
