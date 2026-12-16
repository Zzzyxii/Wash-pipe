#!/usr/bin/env python3
"""模块二作业：Ray Data 清洗流水线（单机多进程模拟分布式）。

前置：先跑 `python3 src/filters.py` 生成 config.yaml（自动标定阈值）。
运行：python3 src/pipeline.py [--cpus 4] [--skip-scale]

产出（都在 outputs/）：
  evidence.csv      逐样本证据表（含全部分数与命中原因）
  filter_stats.csv  各环节独立过滤率 / 累计淘汰 / 与标准答案的 tp/fp/fn
  keep_list.json    最终保留清单
  scores.csv        分数缓存（调阈值时可复用，不必重跑图片打分）
  speedup.csv       1/2/4 进程耗时与加速比
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import ray

ROOT = Path(__file__).resolve().parents[1]
SRC_STR = str(Path(__file__).resolve().parent)
MANIFEST = ROOT / "data" / "manifest.jsonl"
OUT = ROOT / "outputs"

EVIDENCE_FIELDS = [
    "id", "image", "caption", "expect", "expected_hits", "tags", "source_id", "difficulty",
    "detail", "clarity", "contrast", "brightness", "band", "align",
    "bottom_white", "bottom_band_dark", "top_stddev", "whole_stddev", "center_white",
    "hit_rules", "decision",
]
SCORE_FIELDS = ["id", "detail", "clarity", "contrast", "brightness", "align",
                "bottom_white", "bottom_band_dark", "top_stddev", "whole_stddev", "center_white"]
STAGES = ["aesthetic", "alignment", "safety_watermark"]


def make_fns(cfg: dict):
    """闭包把 config 带给每个 worker；worker 内按绝对路径 import filters。"""
    def featurize(row):
        import sys
        if SRC_STR not in sys.path:
            sys.path.insert(0, SRC_STR)
        from filters import features
        from PIL import Image
        f = features(Image.open(row["image"]).convert("RGB"), row["caption"])
        return {**row, **f}

    def decide_row(row):
        import sys
        if SRC_STR not in sys.path:
            sys.path.insert(0, SRC_STR)
        from filters import decide
        return decide(row, row, cfg)

    return featurize, decide_row


def run(cpus: int, cfg: dict, items: list[dict]):
    """跑一遍完整 Ray Data DAG：from_items → repartition → map(算分数) → map(裁决)。"""
    ray.shutdown()
    ray.init(num_cpus=cpus, log_to_driver=False, include_dashboard=False,
             ignore_reinit_error=True)
    featurize, decide_row = make_fns(cfg)
    ds = ray.data.from_items(items).repartition(cpus)
    t0 = time.perf_counter()
    rows = ds.map(featurize).map(decide_row).take_all()
    elapsed = time.perf_counter() - t0
    ray.shutdown()
    return rows, elapsed


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def norm(j: dict) -> dict:
    r = {k: j.get(k, "") for k in EVIDENCE_FIELDS}
    for k in ("expected_hits", "tags"):
        v = j.get(k, [])
        r[k] = ";".join(map(str, v)) if isinstance(v, (list, tuple, set)) else str(v)
    return r


def stage_pred(j: dict) -> dict:
    h = j["hit_rules"]
    return {
        "aesthetic": "低质" in h,
        "alignment": "图文不对齐" in h,
        "safety_watermark": "安全/水印" in h,
    }


def write_outputs(judged: list[dict]):
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "evidence.csv", EVIDENCE_FIELDS, [norm(j) for j in judged])
    write_csv(OUT / "scores.csv", SCORE_FIELDS,
              [{k: j.get(k, "") for k in SCORE_FIELDS} for j in judged])

    keep = [{"id": j["id"], "image": j["image"], "caption": j["caption"]}
            for j in judged if j["decision"] == "keep"]
    with open(OUT / "keep_list.json", "w") as f:
        json.dump(keep, f, ensure_ascii=False, indent=2)

    preds = [stage_pred(j) for j in judged]
    expected = [set(j.get("expected_hits", [])) for j in judged]
    seen: set[str] = set()
    cumulative = 0
    total = len(judged)
    stats = []
    for s in STAGES:
        indep = sum(1 for p in preds if p[s])
        tp = fp = fn = new = 0
        for i, j in enumerate(judged):
            y, p = s in expected[i], preds[i][s]
            if y and p:
                tp += 1
            elif not y and p:
                fp += 1
            elif y and not p:
                fn += 1
            if p and j["id"] not in seen:
                seen.add(j["id"])
                new += 1
        cumulative += new
        stats.append({
            "环节": s,
            "独立命中数": indep,
            "独立过滤率": f"{indep / total:.1%}",
            "新增淘汰": new,
            "累计淘汰": cumulative,
            "标准答案正例": tp + fn,
            "判对tp": tp, "误判fp": fp, "漏判fn": fn,
        })
    stats.append({
        "环节": "合计",
        "独立命中数": sum(r["独立命中数"] for r in stats),
        "独立过滤率": "", "新增淘汰": "", "累计淘汰": cumulative,
        "标准答案正例": "", "判对tp": "", "误判fp": "", "漏判fn": "",
        "备注": "独立命中之和 > 累计淘汰的部分就是多标签重叠",
    })
    fields = ["环节", "独立命中数", "独立过滤率", "新增淘汰", "累计淘汰",
              "标准答案正例", "判对tp", "误判fp", "漏判fn", "备注"]
    write_csv(OUT / "filter_stats.csv", fields, stats)
    return cumulative, len(keep), stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpus", type=int, default=4)
    ap.add_argument("--skip-scale", action="store_true", help="跳过 1/2/4 进程耗时对比")
    args = ap.parse_args()

    import sys
    if SRC_STR not in sys.path:
        sys.path.insert(0, SRC_STR)
    from filters import load_config

    cfg = load_config()
    if not (ROOT / "config.yaml").exists():
        print("⚠️ 还没跑 filters.py，用的是占位阈值；建议先跑 python3 src/filters.py")

    items = [json.loads(line) for line in open(MANIFEST)]
    print(f"输入 {len(items)} 条，Ray Data 单机 {args.cpus} 进程…", flush=True)
    judged, t_main = run(args.cpus, cfg, items)
    dropped, kept, stats = write_outputs(judged)

    print(f"产出：保留 {kept} 条 / 淘汰 {dropped} 条（合计 {len(judged)} 条）")
    for r in stats:
        print(f"  {r['环节']:<20} 独立命中 {str(r['独立命中数']):>4}  累计淘汰 {str(r['累计淘汰']):>4}")

    if not args.skip_scale:
        timings = {args.cpus: t_main}
        for n in (1, 2, 4):
            if n == args.cpus:
                continue
            _, t = run(n, cfg, items)
            timings[n] = t
        base = timings.get(1, t_main)
        rows = [{"num_cpus": n, "seconds": round(t, 2), "speedup_vs_1": round(base / t, 2)}
                for n, t in sorted(timings.items())]
        write_csv(OUT / "speedup.csv", ["num_cpus", "seconds", "speedup_vs_1"], rows)
        print("耗时对比：" + ", ".join(
            f"{r['num_cpus']} 进程 {r['seconds']}s (x{r['speedup_vs_1']})" for r in rows))
    print("输出目录：", OUT)


if __name__ == "__main__":
    main()
