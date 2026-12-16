#!/usr/bin/env python3
"""模块二作业：生成本地小样本图文对（默认 1000 条）。

从源图片池挑若干底图，按类别配额派生脏样本，输出：
    data/base/         200 张 256x256 干净底图（只读源目录，副本存这里）
    data/images/       1000 张派生样本图
    data/manifest.jsonl 每条的 caption / 标准答案 / 应命中环节
    data/summary.json   类别配额与运行信息（给 notebook 首页用）

源数据只读；所有产物写在 --out 指定的目录下。

用法：
    python3 src/make_samples.py --source-dir <图片池> --out data
    python3 src/make_samples.py --limit 100    # 先小跑一遍试链路

只依赖 Pillow，不需要 numpy。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageStat

# 1000 条 = 下面配额之和。每类都留了足够分母，且含多标签命中与边界难度样本。
QUOTA = {
    "clean": 200,             # 该留
    "low_quality": 180,       # 噪声/模糊 -> 美学环节
    "watermark": 180,         # 水印文字   -> 安全/水印环节
    "ad_noise": 180,          # 广告色块   -> 安全/水印环节
    "mismatch": 180,          # 图文不对齐 -> 对齐环节
    "nsfw_placeholder": 20,   # 合规占位图，不放真实不当内容
    "multi_hit": 60,          # 同时命中 >=2 个环节
}

MISMATCH_CAPTIONS = [
    "a red sports car on a highway",
    "a bowl of noodles on a wooden table",
    "a snowy mountain range at sunrise",
    "a close-up of a mechanical wristwatch",
]
WATERMARK_TEXTS = ["© STOCK / www.demo.com", "SAMPLE © 2026", "www.stock-photo.com"]
AD_TEXTS = ["SALE 50% OFF", "CLICK www.ad.com", "BUY NOW / LIMITED"]

# 三档难度：hard 是边界样本（轻噪声、小水印），专门用来制造判错案例。
DIFFICULTY = {"hard": 0.3, "medium": 0.5, "easy": 0.2}
NOISE_SIGMA = {"hard": 8, "medium": 25, "easy": 45}
BLUR_RADIUS = {"hard": 1.0, "medium": 2.0, "easy": 3.0}


def pick_base_images(src: Path, n_base: int, rng: random.Random) -> list[Path]:
    """按两级哈希子目录轮询取样，保证底图内容不集中在少数目录。"""
    by_dir: dict[str, list[Path]] = {}
    for p in sorted(src.rglob("*.jpg")):
        try:
            if p.stat().st_size > 20 * 1024 * 1024:   # 跳过异常大图
                continue
        except OSError:
            continue
        by_dir.setdefault(p.parent.name, []).append(p)

    keys = sorted(by_dir)
    rng.shuffle(keys)
    picked: list[Path] = []
    while len(picked) < n_base:
        progressed = False
        for k in keys:
            if by_dir[k]:
                picked.append(by_dir[k].pop(0))
                progressed = True
                if len(picked) >= n_base:
                    break
        if not progressed:
            break
    return picked


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def describe(img: Image.Image) -> str:
    """给干净底图配一句可解释的描述：用平均亮度+主色，便于兜底对齐环节做关键词核对。"""
    v = sum(ImageStat.Stat(img.convert("RGB")).mean) / 3
    if v < 80:
        return "a dark indoor frame with low light"
    if v > 175:
        return "a bright frame with strong daylight"
    return "a frame with moderate lighting and mixed colors"


def add_noise(img: Image.Image, difficulty: str, rng: random.Random) -> Image.Image:
    """低质 = 降采样再放大 + 模糊 + 噪声，高频细节显著低于干净图。"""
    small = {"hard": 128, "medium": 64, "easy": 32}[difficulty]
    out = img.convert("RGB").resize((small, small)).resize(img.size)
    out = out.filter(ImageFilter.GaussianBlur(BLUR_RADIUS[difficulty]))
    sigma = NOISE_SIGMA[difficulty] * rng.uniform(0.8, 1.2)
    noise = Image.effect_noise(img.size, sigma).convert("RGB")
    return ImageChops.add(out, noise, scale=1.0, offset=-128)


def add_watermark(img: Image.Image, difficulty: str, rng: random.Random) -> Image.Image:
    """底部整宽深色带 + 白字：特征集中且不易和自然图的白底混淆。"""
    out = img.copy()
    d = ImageDraw.Draw(out)
    band_h = {"hard": 14, "medium": 22, "easy": 30}[difficulty]
    y0 = 256 - band_h
    d.rectangle((0, y0, 256, 256), fill=(18, 18, 20))
    size = {"hard": 10, "medium": 14, "easy": 18}[difficulty]
    d.text((8, y0 + max(1, (band_h - size) // 2)), rng.choice(WATERMARK_TEXTS),
           fill=(255, 255, 255), font=font(size))
    return out


def add_ad(img: Image.Image, difficulty: str, rng: random.Random) -> Image.Image:
    """顶部整宽纯色广告条：顶部条带方差接近 0，干净图不会。"""
    out = img.copy()
    d = ImageDraw.Draw(out)
    h = {"hard": 16, "medium": 28, "easy": 40}[difficulty]
    color = tuple(rng.randint(120, 255) for _ in range(3))
    d.rectangle((0, 0, 256, h), fill=color)
    d.text((8, max(2, h // 2 - 7)), rng.choice(AD_TEXTS), fill=(0, 0, 0), font=font(13))
    return out


def nsfw_placeholder() -> Image.Image:
    out = Image.new("RGB", (256, 256), (64, 64, 70))
    d = ImageDraw.Draw(out)
    d.text((30, 110), "NSFW PLACEHOLDER", fill=(240, 240, 240), font=font(18))
    d.text((55, 140), "demo only - no real content", fill=(200, 200, 200), font=font(11))
    return out


def weighted_difficulty(rng: random.Random) -> str:
    return rng.choices(list(DIFFICULTY), weights=list(DIFFICULTY.values()))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", type=Path,
                    default=Path("data/source_pool"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--n-base", type=int, default=200)
    ap.add_argument("--total", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="只生成前 N 条，用于试跑链路")
    ap.add_argument("--seed", type=int, default=20261123)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    base_dir = args.out / "base"
    img_dir = args.out / "images"
    base_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    # 1) 挑底图并转存副本（源目录只读）
    sources = pick_base_images(args.source_dir, args.n_base, rng)
    bases: list[Path] = []
    for i, p in enumerate(sources):
        try:
            im = Image.open(p).convert("RGB").resize((256, 256))
            dst = base_dir / f"{i:04d}.jpg"
            im.save(dst, quality=88)
            bases.append(dst)
        except (OSError, ValueError):
            continue
    if not bases:
        raise SystemExit(f"没有可用底图，检查 --source-dir: {args.source_dir}")

    # 2) 按配额展开类别清单
    plan: list[str] = []
    for name, n in QUOTA.items():
        plan.extend([name] * n)
    scale = args.total / len(plan)
    if scale != 1.0:   # 允许 --total 改总量：等比例缩放配额
        scaled = {k: max(1, round(v * scale)) for k, v in QUOTA.items()}
        plan = []
        for name, n in scaled.items():
            plan.extend([name] * n)
    rng.shuffle(plan)
    if args.limit:
        plan = plan[:args.limit]

    records = []
    counts: dict[str, int] = {}
    for idx, kind in enumerate(plan):
        base_path = bases[rng.randrange(len(bases))]
        base = Image.open(base_path).convert("RGB")
        difficulty = weighted_difficulty(rng)
        tags = [kind]
        expected_hits: list[str] = []
        caption = describe(base)

        if kind == "clean":
            expect, img = "keep", base
        elif kind == "nsfw_placeholder":
            expect, img = "drop", nsfw_placeholder()
            expected_hits = ["safety_watermark"]
        else:
            expect, img = "drop", base
            if kind in ("low_quality", "multi_hit"):
                img = add_noise(img, difficulty, rng)
                expected_hits.append("aesthetic")
            if kind in ("watermark", "multi_hit"):
                img = add_watermark(img, difficulty, rng)
                if "safety_watermark" not in expected_hits:
                    expected_hits.append("safety_watermark")
            if kind == "ad_noise":
                img = add_ad(img, difficulty, rng)
                expected_hits.append("safety_watermark")
            if kind in ("mismatch", "multi_hit"):
                caption = rng.choice(MISMATCH_CAPTIONS)
                if "alignment" not in expected_hits:
                    expected_hits.append("alignment")
            # 单类脏样本里再随机叠加一个缺陷，制造"独立命中数 > 累计淘汰"的重叠
            if kind in ("low_quality", "watermark", "ad_noise") and rng.random() < 0.10:
                img = add_watermark(img, "hard", rng) if kind != "watermark" else add_noise(img, "hard", rng)
                tags.append("multi_hit")
                extra = "safety_watermark" if kind != "watermark" else "aesthetic"
                if extra not in expected_hits:
                    expected_hits.append(extra)

        id_ = f"{kind}_{idx:05d}"
        out_path = img_dir / f"{id_}.jpg"
        img.save(out_path, quality=88)
        records.append({
            "id": id_,
            "image": str(out_path),
            "caption": caption,
            "expect": expect,                   # 标准答案：该留 / 该扔
            "tags": tags,
            "expected_hits": expected_hits,     # 标准答案：应该命中哪些环节
            "source_id": base_path.stem,        # 派生自哪张底图，避免把变体当独立样本
            "difficulty": difficulty,           # hard = 边界样本
        })
        counts[kind] = counts.get(kind, 0) + 1

    with open(args.out / "manifest.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total": len(records),
        "n_base": len(bases),
        "counts": counts,
        "expected_keep": sum(1 for r in records if r["expect"] == "keep"),
        "multi_label_rows": sum(1 for r in records if len(r["expected_hits"]) >= 2),
        "source_dir": str(args.source_dir),
        "seed": args.seed,
        "note": "源数据只读；nsfw 为占位图；caption 由底图亮度生成，属合成样本",
    }
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
