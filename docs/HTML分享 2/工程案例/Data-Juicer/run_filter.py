"""Run the upstream image-shape operator and compare retained IDs with case labels."""

import json
import os
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from datasets import Dataset


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "工程代码" / "Data-Juicer"
sys.path.insert(0, str(SOURCE))

from data_juicer.ops.filter.image_shape_filter import ImageShapeFilter
from data_juicer.utils.constant import Fields


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=output)


def main():
    os.chdir(HERE)
    Path("images").mkdir(exist_ok=True)
    for name, size, color in [
        ("red_128", (128, 128), "red"),
        ("blue_64", (64, 64), "blue"),
        ("blue_32", (32, 48), "blue"),
        ("white_1", (1, 1), "white"),
    ]:
        Image.new("RGB", size, color).save(Path("images") / f"{name}.png")

    out = Path("实测")
    out.mkdir(exist_ok=True)
    inputs = read_rows(Path("input.jsonl"))
    labels = {row["id"]: row for row in read_rows(Path("human_review.jsonl"))}
    dataset = Dataset.from_list(inputs).add_column(Fields.stats, [{} for _ in inputs])
    summary = []
    for lower, mode in [(64, "all"), (32, "all"), (64, "any")]:
        op = ImageShapeFilter(min_width=lower, min_height=lower, any_or_all=mode)
        stats = dataset.map(op.compute_stats, batched=True)
        if (lower, mode) == (64, "all"):
            write_rows(out / "stats.jsonl", stats)
        kept = stats.filter(op.process, batched=True)
        name = f"{mode}_{lower}"
        write_rows(out / f"{name}_retained.jsonl", kept)
        passed = set(kept["id"])
        results = []
        for row in stats:
            key = row["id"]
            wanted = labels[key]["expected_keep"]
            actual = key in passed
            decision = {
                (True, True): "正确保留", (False, False): "正确剔除",
                (True, False): "误杀", (False, True): "漏筛",
            }[wanted, actual]
            results.append({
                "id": key, "stats": row[Fields.stats], "expected_keep": wanted,
                "actual_keep": actual, "review": decision, "reason": labels[key]["reason"],
            })
        write_rows(out / f"{name}_review.jsonl", results)
        summary.append({"min_width": lower, "min_height": lower, "any_or_all": mode,
                        "input": len(inputs), "retained": len(kept),
                        "counts": dict(Counter(row["review"] for row in results))})
    write_rows(out / "summary.jsonl", summary)
    for row in summary:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
