"""生成独立盲审页，或核对真人导出的 150 条标注。"""
import argparse
import base64
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

from prepare_public import DATA, ROOT

OUT = ROOT / "outputs" / "public"
SOURCE = DATA / "cc12m"
FIELDS = ("quality", "alignment", "watermark", "ad")
PROTOCOL = "wash-blind-cc12m-v1"


def read_panel():
    raw = (SOURCE / "blind150.jsonl").read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    if len(records) != 150 or len({r["id"] for r in records}) != 150:
        raise ValueError("Expected 150 distinct blind items")
    return records, hashlib.sha256(raw).hexdigest()


def render():
    rows, signature = read_panel()
    for row in rows:
        jpeg = (SOURCE / row["image"]).read_bytes()
        row["image"] = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    payload = json.dumps(dict(signature=signature, protocol=PROTOCOL, items=rows), ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("public_review.html").read_text(encoding="utf-8")
    with tempfile.NamedTemporaryFile("w", dir=OUT, delete=False, encoding="utf-8") as f:
        f.write(template.replace("<!--PAYLOAD-->", payload))
        os.fchmod(f.fileno(), 0o644)
    os.replace(f.name, OUT / "盲审150.html")


def truth(values):
    if 1 in values:
        return True
    return None if None in values else False


def measures(pairs):
    counts = Counter((gold, pred) for gold, pred in pairs if gold is not None)
    tp, fp, fn, tn = (counts[True, True], counts[False, True], counts[True, False], counts[False, False])
    denominator = 2 * tp + fp + fn
    return dict(evaluable=sum(counts.values()), uncertain=len(pairs)-sum(counts.values()),
                tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / denominator if denominator else None)


def score(path):
    from pipeline import stage_pred, write_csv
    rows, signature = read_panel()
    entry = json.loads(path.read_text(encoding="utf-8-sig"))
    if entry["protocol"] != PROTOCOL or entry["selection_sha256"] != signature:
        raise ValueError("标注文件与当前盲审列表不匹配")
    labels = {r["id"]: r for r in entry["labels"]}
    if len(entry["labels"]) != len(rows) or labels.keys() != {r["id"] for r in rows}:
        raise ValueError("需要这 150 条样本各一份显式保存的标注")
    for r in labels.values():
        for name in FIELDS:
            value = r[name]
            if value is not None and (type(value) is not int or value not in (0, 1)):
                raise ValueError(f"无效标注 {r['id']} {name}")
    manifest = (SOURCE / "manifest.jsonl").read_bytes()
    summary = json.loads((OUT / "summary.json").read_text())
    if hashlib.sha256(manifest).hexdigest() != summary["cc12m"]["manifest_sha256"]:
        raise ValueError("预测和样本版本不一致")
    if hashlib.sha256((OUT / "cc12m.csv").read_bytes()).hexdigest() != summary["cc12m"]["scores_sha256"]:
        raise ValueError("预测文件与本次运行的汇总不匹配")
    with (OUT / "cc12m.csv").open(encoding="utf-8-sig", newline="") as handle:
        predictions = {r["id"]: r for r in csv.DictReader(handle)}
    results, joined = {}, []
    for method in ("baseline", "improved"):
        pairs = {k: [] for k in ("overall", "quality", "alignment", "watermark_or_ad")}
        for key, label in labels.items():
            pred = predictions[key]
            flags = stage_pred({"hit_rules": pred[method + "_hits"]})
            overall = truth([label[n] for n in FIELDS])
            pairs["overall"].append((overall, pred[method] == "drop"))
            pairs["quality"].append((truth([label["quality"]]), flags["aesthetic"]))
            pairs["alignment"].append((truth([label["alignment"]]), flags["alignment"]))
            pairs["watermark_or_ad"].append((truth([label["watermark"], label["ad"]]), flags["safety_watermark"]))
            joined.append({**label, "method":method, "gold_decision":{True:"drop",False:"keep",None:"uncertain"}[overall],
                           "decision":pred[method], "hit_rules":pred[method + "_hits"]})
        results[method] = {k: measures(v) for k,v in pairs.items()}
    from public_eval import atomic_json
    write_csv(OUT / "review_comparison.csv", list(joined[0]), joined)
    atomic_json(OUT / "review_score.json", {"labels_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                "selection_sha256":signature,"frozen_sha256":summary["frozen_sha256"],"metrics":results})
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", nargs="?", type=Path, help="盲审页导出的 JSON；省略时生成盲审页")
    labels = p.parse_args().labels
    OUT.mkdir(parents=True, exist_ok=True)
    if labels:
        score(labels)
    else:
        render()

