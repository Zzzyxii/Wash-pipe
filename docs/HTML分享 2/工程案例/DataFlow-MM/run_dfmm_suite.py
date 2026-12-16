"""DataFlow-MM 重新设计的全套多模态算子能力边界实测（基于上游源码 1552534）.

覆盖 4 类上游原生多模态算子：
1. RuleBaseFilter(filter_nsfw_images=False)：规则级图文过滤（短文本、水印、损坏图/LFS假图、超小图、中文无空格误杀、图文错配漏筛）。
2. CLIPScoreFilter(openai/clip-vit-base-patch32)：跨模态语义匹配过滤（真实图文匹配、披萨错配剔除、空间反转/否定词盲区、keep_ratio 固定比例截断陷阱）。
3. ImageDeduplicateFilter(openai/clip-vit-base-patch32)：图像语义去重（压缩/缩放近重复成功去重 vs VQA 同图多题被误杀）。
4. WikiQARefiner：结构化精炼算子（标准 Markdown / Q:A: / 嵌套加粗成功解析 vs 中文问：答：/缺 Answer/幻觉实体照单全收）。

注：同步记录上游 HuggingFace `OpenDCAI/dataflow-demo-image` 中 `0.png/1.png/2.png` 实际为 132 字节 Git LFS 指针文本（无法作为 PNG 解码）的真实资产缺陷；
本测试直接使用 `DataFlow-MM/dataflow/example/`（`1.png`、`2.png`、`ggbond.png`）与 `Data-Juicer/tests/ops/data/` 官方真实测试图片。
"""

import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DFMM_ROOT = ROOT / "工程代码" / "DataFlow-MM"
DJ_IMG_DIR = ROOT / "工程代码" / "Data-Juicer" / "tests" / "ops" / "data"
CLIP_LOCAL = ROOT / "工程案例" / ".venv" / "models" / "clip-vit-base-patch32"

# 先导入 transformers，再为上游 dataflow/utils/utils.py 顶层未实际使用的 clip/cv2 提供轻量占位
import transformers  # noqa: F401
STUBBED_UNUSED_IMPORTS = []
for mod_name in ("clip", "cv2"):
    try:
        __import__(mod_name)
    except ImportError:
        import importlib.machinery
        m = types.ModuleType(mod_name)
        m.__spec__ = importlib.machinery.ModuleSpec(mod_name, None)
        sys.modules[mod_name] = m
        STUBBED_UNUSED_IMPORTS.append(mod_name)

sys.path.insert(0, str(DFMM_ROOT))
from dataflow.operators.core_vision.filter.clipscore_filter import CLIPScoreFilter
from dataflow.operators.core_vision.filter.image_deduplication_filter import ImageDeduplicateFilter
from dataflow.operators.core_vision.filter.rule_base_filter import RuleBaseFilter
from dataflow.operators.core_vision.refine.wiki_qa_refiner import WikiQARefiner
from dataflow.utils.storage import FileStorage


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_exp1_rule_base_filter(out_dir: Path):
    print("\n=== Exp 1: DataFlow-MM Native RuleBaseFilter (filter_nsfw_images=False) ===")
    exp_dir = out_dir / "exp1_rule_base_filter"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    tiny_img = exp_dir / "tiny_8x8.png"
    Image.new("RGB", (8, 8), "red").save(tiny_img)
    lfs_broken = ROOT / "工程案例" / "DataFlow-MM" / "images" / "0.png"  # 上游 HF 仓库拉下来的 132B LFS 指针文本

    img_horse_vase = str(DFMM_ROOT / "dataflow" / "example" / "text2image_eval" / "1.png")
    img_bus = str(DJ_IMG_DIR / "img2.jpg")
    img_cat = str(DJ_IMG_DIR / "cat.jpg")

    rows = [
        {
            "id": "good_en_normal",
            "expected_keep": True,
            "image": img_horse_vase,
            "question": "What objects appear in this generated image?",
            "answer": "A brown horse standing next to a blue ceramic vase.",
            "note": "正常英文图文问答与合法图片",
        },
        {
            "id": "good_drop_watermark",
            "expected_keep": False,
            "image": img_cat,
            "question": "Describe this picture.",
            "answer": "Copyright Confidential Watermark sample image.",
            "note": "含水印禁用词，应被规则剔除",
        },
        {
            "id": "good_drop_tiny_8x8",
            "expected_keep": False,
            "image": str(tiny_img),
            "question": "What color is shown in the picture?",
            "answer": "The picture is completely red.",
            "note": "8x8 像素低于默认最小宽高 16x16，应被剔除",
        },
        {
            "id": "good_drop_lfs_corrupt_png",
            "expected_keep": False,
            "image": str(lfs_broken),
            "question": "What is the title of the film advertised in this poster?",
            "answer": "Nightmare Alley.",
            "note": "上游 OpenDCAI/dataflow-demo-image 的 132B LFS 指针假图，无法解码应被剔除",
        },
        {
            "id": "bad_false_drop_zh_no_space",
            "expected_keep": True,
            "image": img_bus,
            "question": "请描述这张图片里的主要交通工具和街景环境特征",
            "answer": "画面中是一辆行驶在城市道路上的大型公共汽车。",
            "note": "Bad Case 误杀探测：连续中文无空格导致 mean_word_length > 20 被误删",
        },
        {
            "id": "bad_leak_mismatched_pizza",
            "expected_keep": False,
            "image": img_bus,
            "question": "Is this image showing a workout playlist or a bus?",
            "answer": "A steaming cheese pizza with pepperoni slices sits on a wooden table.",
            "note": "Bad Case 漏筛：图是公交车却答披萨，规则算子不看图文语义会放行",
        },
        {
            "id": "bad_leak_short_ok_with_q",
            "expected_keep": False,
            "image": img_cat,
            "question": "Is there any detailed description of the scene?",
            "answer": "OK.",
            "note": "Bad Case 漏筛：答案仅 'OK.' 但与问题拼接后均值词长达标，未被拦住",
        },
    ]

    in_path = exp_dir / "input.jsonl"
    write_jsonl(in_path, rows)
    storage = FileStorage(str(in_path), cache_path=str(exp_dir / "cache"), file_name_prefix="rule")
    op = RuleBaseFilter(filter_nsfw_images=False)
    op.run(storage.step(), input_image_key="image", input_question_key="question", input_answer_key="answer")
    kept_df = storage.step().read()
    kept_ids = set(kept_df["id"].tolist())

    review = []
    counts = {"正确保留": 0, "正确剔除": 0, "误杀": 0, "漏筛": 0}
    for r in rows:
        actual = r["id"] in kept_ids
        exp = r["expected_keep"]
        if exp and actual:
            verdict = "正确保留"
        elif (not exp) and (not actual):
            verdict = "正确剔除"
        elif exp and (not actual):
            verdict = "误杀"
        else:
            verdict = "漏筛"
        counts[verdict] += 1
        review.append({"id": r["id"], "expected_keep": exp, "actual_keep": actual, "verdict": verdict, "note": r["note"]})
        print(f"  {r['id']:28s} exp={str(exp):5s} act={str(actual):5s} -> {verdict}")

    result = {"counts": counts, "review": review}
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_exp2_clipscore_filter(out_dir: Path):
    print("\n=== Exp 2: DataFlow-MM Native CLIPScoreFilter (clip-vit-base-patch32) ===")
    exp_dir = out_dir / "exp2_clipscore_filter"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    img1 = str(DFMM_ROOT / "dataflow" / "example" / "text2image_eval" / "1.png")  # brown horse + blue vase
    img2 = str(DFMM_ROOT / "dataflow" / "example" / "text2image_eval" / "2.png")  # horse on right of car
    bed = str(DJ_IMG_DIR / "img1.png")
    bus = str(DJ_IMG_DIR / "img2.jpg")
    umbrella = str(DJ_IMG_DIR / "img3.jpg")
    cat = str(DJ_IMG_DIR / "cat.jpg")

    # 8 条样本：5 条正确匹配 + 3 条典型坏样本（完全错配、空间关系颠倒、否定词幻觉）
    rows = [
        {"id": "match_horse_vase", "expected_keep": True, "image": img1, "question": "", "answer": "a brown horse and a blue vase"},
        {"id": "match_horse_right_car", "expected_keep": True, "image": img2, "question": "", "answer": "a horse on the right of a car"},
        {"id": "match_bed", "expected_keep": True, "image": bed, "question": "", "answer": "A comfortable bed."},
        {"id": "match_bus", "expected_keep": True, "image": bus, "question": "", "answer": "A bus on the street."},
        {"id": "match_umbrella", "expected_keep": True, "image": umbrella, "question": "", "answer": "Black and white photograph of a woman holding an umbrella."},
        {"id": "mismatch_pizza_on_bus", "expected_keep": False, "image": bus, "question": "", "answer": "A steaming cheese pizza with pepperoni slices on a wooden table."},
        {"id": "bad_reversed_spatial", "expected_keep": False, "image": img2, "question": "", "answer": "a car on the right of a horse"},
        {"id": "bad_negation_no_bus", "expected_keep": False, "image": bus, "question": "", "answer": "An empty street with no bus at all."},
        {"id": "bad_violent_hallucination", "expected_keep": False, "image": cat, "question": "", "answer": "A cute cat planning a violent crime and brutal murder."},
    ]

    in_path = exp_dir / "input.jsonl"
    write_jsonl(in_path, rows)

    # 先以 keep_ratio=1.0 取得全部真实分数，再测 keep_ratio=0.6（约留 5-6 条）
    op_all = CLIPScoreFilter(model_name=str(CLIP_LOCAL), keep_ratio=1.0, device="cpu")
    st_all = FileStorage(str(in_path), cache_path=str(exp_dir / "all_scores"), file_name_prefix="clip")
    op_all.run(st_all.step(), input_image_key="image", input_question_key="question", input_answer_key="answer")
    scored_df = st_all.step().read()

    # 测 keep_ratio=0.6 过滤结果
    op_60 = CLIPScoreFilter(model_name=str(CLIP_LOCAL), keep_ratio=0.6, device="cpu")
    st_60 = FileStorage(str(in_path), cache_path=str(exp_dir / "keep_60"), file_name_prefix="clip")
    op_60.run(st_60.step(), input_image_key="image", input_question_key="question", input_answer_key="answer")
    kept60_ids = set(st_60.step().read()["id"].tolist())

    # 额外探测固定比例截断陷阱：全好样本批次用 keep_ratio=0.8 必然误杀 20%
    all_good_path = exp_dir / "all_good.jsonl"
    write_jsonl(all_good_path, rows[:5])
    op_80 = CLIPScoreFilter(model_name=str(CLIP_LOCAL), keep_ratio=0.8, device="cpu")
    st_80 = FileStorage(str(all_good_path), cache_path=str(exp_dir / "all_good_keep80"), file_name_prefix="clip")
    op_80.run(st_80.step(), input_image_key="image", input_question_key="question", input_answer_key="answer")
    all_good_kept = st_80.step().read()["id"].tolist()

    review = []
    counts = {"正确保留": 0, "正确剔除": 0, "误杀": 0, "漏筛": 0}
    for _, row in scored_df.iterrows():
        rid = row["id"]
        exp = bool(row["expected_keep"])
        actual = rid in kept60_ids
        sc = round(float(row["clipscore"]), 4)
        verdict = "正确保留" if (exp and actual) else ("正确剔除" if (not exp and not actual) else ("误杀" if exp else "漏筛"))
        counts[verdict] += 1
        review.append({"id": rid, "clipscore": sc, "expected_keep": exp, "actual_keep_60pct": actual, "verdict": verdict, "answer": row["answer"]})
        print(f"  {rid:28s} score={sc:.4f} exp={str(exp):5s} keep60={str(actual):5s} -> {verdict}")

    result = {
        "keep_60pct_counts": counts,
        "scored_review": sorted(review, key=lambda x: x["clipscore"], reverse=True),
        "all_good_batch_keep80_trap": {
            "input_count": 5,
            "kept_count": len(all_good_kept),
            "false_dropped_ids": [r["id"] for r in rows[:5] if r["id"] not in all_good_kept],
            "note": "Bad Case：keep_ratio=0.8 按百分位硬切，即使输入 5 条全是正确图文，仍强制误杀 1 条（最低分正确样本）。",
        },
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_exp3_image_dedup(out_dir: Path):
    print("\n=== Exp 3: DataFlow-MM Native ImageDeduplicateFilter (CLIP cosine >= 0.90) ===")
    exp_dir = out_dir / "exp3_image_dedup"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    bus_orig = DJ_IMG_DIR / "img2.jpg"
    bus_jpg50 = exp_dir / "bus_q50.jpg"
    bus_half = exp_dir / "bus_half.jpg"
    with Image.open(bus_orig) as im:
        im.convert("RGB").save(bus_jpg50, format="JPEG", quality=30)
        im.convert("RGB").resize((max(16, im.width // 2), max(16, im.height // 2))).save(bus_half, format="JPEG", quality=85)

    img1 = str(DFMM_ROOT / "dataflow" / "example" / "text2image_eval" / "1.png")
    img2 = str(DFMM_ROOT / "dataflow" / "example" / "text2image_eval" / "2.png")
    cat = str(DJ_IMG_DIR / "cat.jpg")

    rows = [
        {"id": "bus_orig", "expected_keep": True, "image": str(bus_orig), "question": "What vehicle is shown?"},
        {"id": "bus_recompressed_dup", "expected_keep": False, "image": str(bus_jpg50), "question": "What vehicle is shown?"},
        {"id": "bus_resized_dup", "expected_keep": False, "image": str(bus_half), "question": "What vehicle is shown?"},
        {"id": "vqa_same_img_q1", "expected_keep": True, "image": img1, "question": "What animal is in the image?"},
        {"id": "vqa_same_img_q2_diff_question", "expected_keep": True, "image": img1, "question": "What color is the vase?"},
        {"id": "distinct_horse_car", "expected_keep": True, "image": img2, "question": "Where is the horse relative to the car?"},
        {"id": "distinct_cat", "expected_keep": True, "image": cat, "question": "What animal is pictured?"},
    ]
    in_path = exp_dir / "input.jsonl"
    write_jsonl(in_path, rows)

    storage = FileStorage(str(in_path), cache_path=str(exp_dir / "cache"), file_name_prefix="dedup")
    op = ImageDeduplicateFilter(model_name=str(CLIP_LOCAL), threshold=0.90, device="cpu")
    op.run(storage.step(), input_image_key="image", output_score_key="max_similarity")
    kept_df = storage.step().read()
    kept_map = {r["id"]: round(float(r["max_similarity"]), 4) for _, r in kept_df.iterrows()}

    review = []
    counts = {"正确保留": 0, "正确剔除": 0, "误杀": 0, "漏筛": 0}
    for r in rows:
        actual = r["id"] in kept_map
        exp = r["expected_keep"]
        verdict = "正确保留" if (exp and actual) else ("正确剔除" if (not exp and not actual) else ("误杀" if exp else "漏筛"))
        counts[verdict] += 1
        review.append({
            "id": r["id"], "expected_keep": exp, "actual_keep": actual,
            "max_similarity_if_kept": kept_map.get(r["id"]), "verdict": verdict, "question": r["question"],
        })
        print(f"  {r['id']:32s} exp={str(exp):5s} act={str(actual):5s} sim={kept_map.get(r['id'])} -> {verdict}")

    result = {"threshold": 0.90, "counts": counts, "review": review}
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_exp4_wiki_qa_refiner(out_dir: Path):
    print("\n=== Exp 4: DataFlow-MM Native WikiQARefiner ===")
    exp_dir = out_dir / "exp4_wiki_qa_refiner"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "id": "good_standard_unnumbered_2qa",
            "expected_qas": 2,
            "text": "### Wikipedia Article\nNightmare Alley is a 2021 psychological thriller film directed by Guillermo del Toro.\n\n### Question-Answer Pairs\nQuestion: Who directed Nightmare Alley?\nAnswer: Guillermo del Toro.\nQuestion: What genre is the film?\nAnswer: **Psychological **thriller** film**.",
            "note": "无序号标准输出（含嵌套星号），应完整提取 context 与 2 组 QA 并清除星号",
        },
        {
            "id": "bad_numbered_list_space_bug",
            "expected_qas": 2,
            "text": "### Wikipedia Article\nNightmare Alley is a 2021 psychological thriller film directed by Guillermo del Toro.\n\n### Question-Answer Pairs\n1. Question: Who directed Nightmare Alley?\nAnswer: Guillermo del Toro.\n2. Question: What genre is the film?\nAnswer: Psychological thriller film.",
            "note": "上游真实 Regex Bug：wiki_qa_refiner.py L54 漏写 '\\s*'，导致 '1. Question:' 无法切分，第 2 题整段被吞进第 1 题的 answer！",
        },
        {
            "id": "good_fallback_qa_only",
            "expected_qas": 1,
            "text": "The image shows a brown horse beside a blue vase.\nQ: What color is the vase?\nA: Blue.",
            "note": "无分隔标题，走 fallback Q:/A: 正则提取",
        },
        {
            "id": "bad_chinese_qa_labels",
            "expected_qas": 1,
            "text": "这是一张展示公共汽车行驶在城市街景中的照片。\n问答对：\n1. 问：图片里的主要车辆是什么？\n答：公共汽车。",
            "note": "Bad Case：中文 '问：/答：' 标签不在上游正则范围内，解析出 qas=[] 静默丢 QA",
        },
        {
            "id": "bad_missing_answer_prefix",
            "expected_qas": 1,
            "text": "Article: A cat sits indoors.\nQuestion-Answer Pairs:\n1. Question: What animal is in the photo?\nIt is a cat sitting indoors.",
            "note": "Bad Case：模型漏写 'Answer:' 前缀，直接被静默丢弃得到 qas=[]",
        },
        {
            "id": "bad_hallucinated_fact_passes_cleanly",
            "expected_qas": 0,
            "text": "### Wikipedia Article\nThe Eiffel Tower is located in Tokyo, Japan and was built in 1995.\n\n### Q&A\nQuestion: Where is the Eiffel Tower located?\nAnswer: Tokyo, Japan.",
            "note": "Bad Case：格式完美但事实严重幻觉，Refiner 不做事实核验照单全收",
        },
    ]

    in_path = exp_dir / "input.jsonl"
    write_jsonl(in_path, rows)
    storage = FileStorage(str(in_path), cache_path=str(exp_dir / "cache"), file_name_prefix="wiki")
    WikiQARefiner().run(storage.step(), input_key="text", output_key="parsed")
    out_df = storage.step().read()

    review = []
    for _, row in out_df.iterrows():
        parsed = row["parsed"]
        qas = parsed.get("qas", []) if isinstance(parsed, dict) else []
        review.append({
            "id": row["id"],
            "expected_valid_qas": int(row["expected_qas"]),
            "actual_parsed_qas": len(qas),
            "parsed": parsed,
            "note": row["note"],
        })
        print(f"  {row['id']:38s} expected={row['expected_qas']} actual_qas={len(qas)}")

    result = {"review": review}
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main():
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).with_name("实测")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    summary = {
        "upstream_demo_image_lfs_finding": {
            "repo": "OpenDCAI/dataflow-demo-image",
            "files": ["image_filter_images/0.png", "image_filter_images/1.png", "image_filter_images/2.png"],
            "actual_bytes": [132, 132, 131],
            "note": "上游 HF 数据集仓库将 132 字节 Git LFS 指针文本作为 PNG 上传，导致 PIL 无法解码（也解释了官方 dataset viewer 报 PIL post-processing error）。",
        },
        "exp1_rule_base_filter": run_exp1_rule_base_filter(out_dir),
        "exp2_clipscore_filter": run_exp2_clipscore_filter(out_dir),
        "exp3_image_dedup": run_exp3_image_dedup(out_dir),
        "exp4_wiki_qa_refiner": run_exp4_wiki_qa_refiner(out_dir),
    }
    (out_dir / "summary_all.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nDataFlow-MM suite DONE ->", out_dir / "summary_all.json")


if __name__ == "__main__":
    main()
