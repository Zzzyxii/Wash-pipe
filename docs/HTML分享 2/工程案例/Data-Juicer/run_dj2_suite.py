"""Data-Juicer 2.0 重新设计的全套多模态算子与 OP Insight Mining 实测（基于上游源码 5ac35f4）.

覆盖 4 类上游原生能力（全部基于仓库内置 tests/ops/data/ 官方测试图片）：
1. ImageShapeFilter + ImageAspectRatioFilter：物理规格与长宽比过滤（正常图保留、1x1/极端长条图剔除 vs 空图列表默认放行、可读小图误杀）。
2. ImageDeduplicator（phash）：感知哈希去重（格式转换/压缩/缩放成功去重 vs 水平翻转/旋转/局部裁剪 lena vs lena-face 漏去重；以及 consider_text=False 误杀同图多题 vs consider_text=True 救回）。
3. ImageTextMatchingFilter（本地 Salesforce/blip-itm-base-coco）：BLIP 跨模态图文匹配过滤（正常图文高分保留、错配低分剔除 vs 缺图/漏 <__dj__image> 标记静默放行、否定词/长文本敏感度）。
4. OP Insight Mining（算子前后统计分布探针）：对比 BLIP 不同阈值过滤前后的文本长度与匹配分分布变化，复现论文中“总留存率掩盖长文本分布偏移”的预警思路。
"""

import json
import os
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DJ_SRC = ROOT / "工程代码" / "Data-Juicer"
DJ_IMG = DJ_SRC / "tests" / "ops" / "data"
BLIP_LOCAL = ROOT / "工程案例" / ".venv" / "models" / "blip-itm-base-coco"

sys.path.insert(0, str(DJ_SRC))
from data_juicer.ops.deduplicator.image_deduplicator import ImageDeduplicator
from data_juicer.ops.filter.image_aspect_ratio_filter import ImageAspectRatioFilter
from data_juicer.ops.filter.image_shape_filter import ImageShapeFilter
from data_juicer.ops.filter.image_text_matching_filter import ImageTextMatchingFilter
from data_juicer.utils.constant import Fields, HashKeys, StatsKeys


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def eval_verdict(expected_keep: bool, actual_keep: bool) -> str:
    if expected_keep and actual_keep:
        return "正确保留"
    if (not expected_keep) and (not actual_keep):
        return "正确剔除"
    if expected_keep and (not actual_keep):
        return "误杀"
    return "漏筛"


def run_exp1_shape_and_aspect(out_dir: Path):
    print("\n=== Exp 1: Data-Juicer ImageShapeFilter + ImageAspectRatioFilter ===")
    exp_dir = out_dir / "exp1_shape_aspect"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    banner = exp_dir / "extreme_banner_600x20.png"
    small_ok = exp_dir / "small_blue_32x48.png"
    tiny_1 = exp_dir / "white_1x1.png"
    Image.new("RGB", (600, 20), "gray").save(banner)
    Image.new("RGB", (32, 48), "blue").save(small_ok)
    Image.new("RGB", (1, 1), "white").save(tiny_1)

    rows = [
        {"id": "good_bed", "expected_keep": True, "images": [str(DJ_IMG / "img1.png")], "text": "<__dj__image> A comfortable bed."},
        {"id": "good_cat", "expected_keep": True, "images": [str(DJ_IMG / "cat.jpg")], "text": "<__dj__image> A cat."},
        {"id": "good_drop_1x1", "expected_keep": False, "images": [str(tiny_1)], "text": "<__dj__image> A cat on a sofa."},
        {"id": "good_drop_banner_30to1", "expected_keep": False, "images": [str(banner)], "text": "<__dj__image> A website banner strip."},
        {"id": "bad_false_drop_small_32x48", "expected_keep": True, "images": [str(small_ok)], "text": "<__dj__image> What color is this? Blue."},
        {"id": "bad_leak_empty_images", "expected_keep": False, "images": [], "text": "<__dj__image> What color is this image?"},
    ]

    ds = Dataset.from_list(rows).add_column(Fields.stats, [{} for _ in rows])
    op_shape = ImageShapeFilter(min_width=64, min_height=64, any_or_all="all")
    op_ratio = ImageAspectRatioFilter(min_ratio=0.33, max_ratio=3.0, any_or_all="all")

    ds = ds.map(op_shape.compute_stats, batched=True)
    ds = ds.map(op_ratio.compute_stats, batched=True)
    kept = ds.filter(op_shape.process, batched=True).filter(op_ratio.process, batched=True)
    kept_ids = set(kept["id"])

    review = []
    counts = Counter()
    for row in ds:
        actual = row["id"] in kept_ids
        verdict = eval_verdict(row["expected_keep"], actual)
        counts[verdict] += 1
        review.append({
            "id": row["id"], "stats": row[Fields.stats],
            "expected_keep": row["expected_keep"], "actual_keep": actual, "verdict": verdict,
        })
        print(f"  {row['id']:28s} exp={str(row['expected_keep']):5s} act={str(actual):5s} -> {verdict}")

    result = {"counts": dict(counts), "review": review}
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_exp2_image_deduplicator(out_dir: Path):
    print("\n=== Exp 2: Data-Juicer ImageDeduplicator (phash: near-dups vs transforms vs consider_text) ===")
    exp_dir = out_dir / "exp2_image_dedup"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    cat_orig = DJ_IMG / "cat.jpg"
    cat_q30 = exp_dir / "cat_q30.jpg"
    cat_half = exp_dir / "cat_half.png"
    cat_flip = exp_dir / "cat_flip.jpg"
    cat_rot90 = exp_dir / "cat_rot90.jpg"
    with Image.open(cat_orig) as im:
        rgb = im.convert("RGB")
        rgb.save(cat_q30, format="JPEG", quality=30)
        rgb.resize((rgb.width // 2, rgb.height // 2)).save(cat_half, format="PNG")
        ImageOps.mirror(rgb).save(cat_flip, format="JPEG", quality=90)
        rgb.rotate(90, expand=True).save(cat_rot90, format="JPEG", quality=90)

    # Part A: 近重复与几何变换测试（官方 lena.jpg vs lena-face.jpg 局部裁剪对照）
    rows_a = [
        {"id": "cat_orig", "expected_keep": True, "images": [str(cat_orig)], "text": "<__dj__image> A photo of a cat."},
        {"id": "cat_recompressed_q30", "expected_keep": False, "images": [str(cat_q30)], "text": "<__dj__image> A photo of a cat."},
        {"id": "cat_resized_png", "expected_keep": False, "images": [str(cat_half)], "text": "<__dj__image> A photo of a cat."},
        {"id": "cat_hflip_transform", "expected_keep": False, "images": [str(cat_flip)], "text": "<__dj__image> A photo of a cat."},
        {"id": "cat_rot90_transform", "expected_keep": False, "images": [str(cat_rot90)], "text": "<__dj__image> A photo of a cat."},
        {"id": "lena_full", "expected_keep": True, "images": [str(DJ_IMG / "lena.jpg")], "text": "<__dj__image> Portrait of Lena."},
        {"id": "lena_face_crop", "expected_keep": False, "images": [str(DJ_IMG / "lena-face.jpg")], "text": "<__dj__image> Cropped face of Lena."},
    ]
    op_img_only = ImageDeduplicator(method="phash", consider_text=False)
    ds_a = Dataset.from_list(rows_a)
    ds_a_hashed = ds_a.map(op_img_only.compute_hash)
    kept_a, _ = op_img_only.process(ds_a_hashed)
    kept_a_ids = set(kept_a["id"])

    review_a = []
    counts_a = Counter()
    for row in ds_a_hashed:
        actual = row["id"] in kept_a_ids
        verdict = eval_verdict(row["expected_keep"], actual)
        counts_a[verdict] += 1
        review_a.append({
            "id": row["id"], "phash": row[HashKeys.imagehash],
            "expected_keep": row["expected_keep"], "actual_keep": actual, "verdict": verdict,
        })
        print(f"  [Transforms] {row['id']:24s} phash={row[HashKeys.imagehash]} exp={str(row['expected_keep']):5s} act={str(actual):5s} -> {verdict}")

    # Part B: VQA 同图多题测试（consider_text=False 误杀 vs consider_text=True 救回）
    rows_b = [
        {"id": "bus_q1", "expected_keep": True, "images": [str(DJ_IMG / "img2.jpg")], "text": "<__dj__image> What vehicle is in the photo? A bus."},
        {"id": "bus_q2_diff_question", "expected_keep": True, "images": [str(DJ_IMG / "img2.jpg")], "text": "<__dj__image> Is the bus outdoors? Yes."},
        {"id": "bus_q1_exact_dup", "expected_keep": False, "images": [str(DJ_IMG / "img2.jpg")], "text": "<__dj__image> What vehicle is in the photo? A bus."},
    ]
    ds_b = Dataset.from_list(rows_b)
    op_no_txt = ImageDeduplicator(method="phash", consider_text=False)
    kept_b_notxt, _ = op_no_txt.process(ds_b.map(op_no_txt.compute_hash))
    op_with_txt = ImageDeduplicator(method="phash", consider_text=True)
    kept_b_withtxt, _ = op_with_txt.process(ds_b.map(op_with_txt.compute_hash))

    vqa_compare = {
        "consider_text_false_kept": list(kept_b_notxt["id"]),
        "consider_text_true_kept": list(kept_b_withtxt["id"]),
        "note": "consider_text=False 会把同图第二道不同问题 bus_q2_diff_question 误杀；开启 consider_text=True 后精准保留两道不同题并剔除完全重复的 bus_q1_exact_dup！",
    }
    print(f"  [VQA Multi-Q] consider_text=False -> {list(kept_b_notxt['id'])} | consider_text=True -> {list(kept_b_withtxt['id'])}")

    result = {"transform_counts": dict(counts_a), "transform_review": review_a, "vqa_same_image_compare": vqa_compare}
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_exp3_and_4_blip_itm_and_insight(out_dir: Path):
    print("\n=== Exp 3 & 4: Data-Juicer ImageTextMatchingFilter (BLIP-ITM) + OP Insight Mining ===")
    exp_dir = out_dir / "exp3_blip_itm_insight"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {"id": "match_bed_short", "expected_keep": True, "images": [str(DJ_IMG / "img1.png")], "text": "<__dj__image> A comfortable bed."},
        {"id": "match_bus_short", "expected_keep": True, "images": [str(DJ_IMG / "img2.jpg")], "text": "<__dj__image> A bus."},
        {"id": "match_umbrella_short", "expected_keep": True, "images": [str(DJ_IMG / "img3.jpg")], "text": "<__dj__image> Black and white photograph of a woman holding an umbrella."},
        {"id": "match_cat_short", "expected_keep": True, "images": [str(DJ_IMG / "cat.jpg")], "text": "<__dj__image> A cute cat looking forward."},
        {
            "id": "match_umbrella_long_detailed",
            "expected_keep": True,
            "images": [str(DJ_IMG / "img3.jpg")],
            "text": (
                "<__dj__image> A detailed monochrome street-style portrait photograph capturing a woman holding an open umbrella "
                "outdoors, with soft tonal contrast, natural lighting, classic composition, and subtle background texture that "
                "highlights her posture, expression, and vintage aesthetic throughout the scene."
            ),
        },
        {
            "id": "match_bed_long_detailed",
            "expected_keep": True,
            "images": [str(DJ_IMG / "img1.png")],
            "text": (
                "<__dj__image> An indoor bedroom interior showing a neatly arranged bed with pillows, blankets, and soft bedding "
                "positioned in a calm living space, photographed clearly so that furniture contours, fabric folds, and room proportions "
                "can be inspected for fine-grained visual question answering."
            ),
        },
        {"id": "mismatch_bus_as_bed", "expected_keep": False, "images": [str(DJ_IMG / "img2.jpg")], "text": "<__dj__image> A comfortable bed in a bedroom."},
        {"id": "mismatch_cat_as_pizza", "expected_keep": False, "images": [str(DJ_IMG / "cat.jpg")], "text": "<__dj__image> A steaming cheese pizza with pepperoni slices on a wooden table."},
        {"id": "bad_negation_no_bus", "expected_keep": False, "images": [str(DJ_IMG / "img2.jpg")], "text": "<__dj__image> An empty street with no bus at all."},
        {"id": "bad_empty_images_leak", "expected_keep": False, "images": [], "text": "<__dj__image> A comfortable bed."},
        {"id": "bad_missing_token_leak", "expected_keep": False, "images": [str(DJ_IMG / "img2.jpg")], "text": "A steaming cheese pizza with pepperoni slices."},
    ]

    ds = Dataset.from_list(rows).add_column(Fields.stats, [{} for _ in rows])
    op_default = ImageTextMatchingFilter(hf_blip=str(BLIP_LOCAL), min_score=0.003, max_score=1.0, any_or_all="all")
    ds_scored = ds.map(op_default.compute_stats_single)

    # 先打印全部 11 条真实 BLIP-ITM 分数，再对比官方默认阈值 0.003 与严格阈值 0.50，做 OP Insight Mining
    threshold_reports = {}
    for th in (0.003, 0.50):
        op_th = ImageTextMatchingFilter(hf_blip=str(BLIP_LOCAL), min_score=th, max_score=1.0, any_or_all="all")
        kept = ds_scored.filter(op_th.process_single)
        kept_ids = set(list(kept["id"]))
        counts = Counter()
        review = []
        for row in ds_scored:
            actual = row["id"] in kept_ids
            verdict = eval_verdict(row["expected_keep"], actual)
            counts[verdict] += 1
            scores = row[Fields.stats].get(StatsKeys.image_text_matching_score, [])
            review.append({
                "id": row["id"],
                "itm_scores": [round(float(x), 4) for x in scores],
                "text_char_len": len(row["text"]),
                "expected_keep": row["expected_keep"],
                "actual_keep": actual,
                "verdict": verdict,
            })
        before_lens = [len(r["text"]) for r in rows]
        after_lens = [len(r["text"]) for r in kept]
        long_before = sum(1 for L in before_lens if L >= 150)
        long_after = sum(1 for L in after_lens if L >= 150)
        threshold_reports[f"min_score_{th}"] = {
            "threshold": th,
            "retained_count": len(kept),
            "total_count": len(rows),
            "counts": dict(counts),
            "insight_mining": {
                "mean_text_len_before": round(statistics.mean(before_lens), 1),
                "mean_text_len_after": round(statistics.mean(after_lens), 1) if after_lens else 0.0,
                "long_caption_count_before": long_before,
                "long_caption_count_after": long_after,
            },
            "review": review,
        }

    # 打印 0.50 逐条结果与 Insight 对比
    print("  [BLIP-ITM scores & min_score=0.5]:")
    for r in threshold_reports["min_score_0.5"]["review"]:
        print(f"    {r['id']:30s} scores={str(r['itm_scores']):10s} len={r['text_char_len']:3d} exp={str(r['expected_keep']):5s} act={str(r['actual_keep']):5s} -> {r['verdict']}")
    print("  [OP Insight Mining]:")
    for k, rep in threshold_reports.items():
        ins = rep["insight_mining"]
        print(f"    {k}: retained={rep['retained_count']}/{rep['total_count']}, counts={rep['counts']}, mean_len {ins['mean_text_len_before']}->{ins['mean_text_len_after']}, long_captions {ins['long_caption_count_before']}->{ins['long_caption_count_after']}")

    (exp_dir / "result.json").write_text(json.dumps(threshold_reports, indent=2, ensure_ascii=False), encoding="utf-8")
    return threshold_reports


def main():
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).with_name("重测结果")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "exp1_shape_aspect": run_exp1_shape_and_aspect(out_dir),
        "exp2_image_dedup": run_exp2_image_deduplicator(out_dir),
        "exp3_4_blip_itm_and_insight": run_exp3_and_4_blip_itm_and_insight(out_dir),
    }
    (out_dir / "summary_all.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nData-Juicer 2.0 suite DONE ->", out_dir / "summary_all.json")


if __name__ == "__main__":
    main()
