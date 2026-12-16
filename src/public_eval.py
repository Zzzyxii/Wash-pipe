"""在开发集冻结阈值，随后在 CC12M 和 SugarCrepe 上评测。"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

from filters import decide, features, fit_safety, load_config, search_threshold
from prepare_public import CLIP_REV, DATA, MODEL_DIR, ROOT, lines

OUT = ROOT / "outputs" / "public"
MODEL_FILES = ("vision_model_quantized.onnx", "text_model_quantized.onnx", "tokenizer.json", "preprocessor_config.json")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        os.fchmod(f.fileno(), 0o644)
    os.replace(f.name, path)


def boundary(image):
    """横向强边界＋靠近图边一侧的平坦度，同时保留最佳位置。"""
    pixels = np.asarray(image.resize((96, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    adjacent = (pixels[:-1] + pixels[1:]) * 0.5
    upper, lower = adjacent[:-3], adjacent[3:]
    contrast = np.quantile(np.max(np.abs(upper - lower), axis=2), .25, axis=1)

    def border_score(rows, change):
        centre = np.median(rows, axis=1, keepdims=True)
        spread = np.quantile(np.max(np.abs(rows - centre), axis=2), .75, axis=1)
        return change / (5 + spread)

    top = border_score(upper[:27], contrast[:27])
    bottom = border_score(lower[-27:], contrast[-27:])
    return {"top_boundary": round(float(top.max()), 5), "bottom_boundary": round(float(bottom.max()), 5),
            "top_y_fraction": round((int(top.argmax()) + 2) / 128, 4),
            "bottom_y_fraction": round((len(contrast) - 27 + int(bottom.argmax()) + 2) / 128, 4)}


class Encoder:
    def __init__(self, threads=2):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.vision, self.text = [ort.InferenceSession(str(MODEL_DIR / name), options,
                                                providers=["CPUExecutionProvider"]) for name in MODEL_FILES[:2]]
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=77)
        prep = json.loads((MODEL_DIR / "preprocessor_config.json").read_text())
        self.mean = np.array(prep["image_mean"], dtype=np.float32)
        self.std = np.array(prep["image_std"], dtype=np.float32)
        self.size = prep["size"]["shortest_edge"]
        self.text_cache = {}

    def encode_image(self, image):
        size = self.size
        width, height = image.size
        new_size = (max(size, width * size // min(width, height)), max(size, height * size // min(width, height)))
        # A PIL resize with a source box avoids allocating huge intermediate panoramas.
        left, top = (new_size[0] - size) // 2, (new_size[1] - size) // 2
        box = (left * width / new_size[0], top * height / new_size[1],
               (left + size) * width / new_size[0], (top + size) * height / new_size[1])
        crop = image.resize((size, size), Image.Resampling.BICUBIC, box=box)
        x = (np.asarray(crop, dtype=np.float32) / 255 - self.mean) / self.std
        vector = self.vision.run(["image_embeds"], {"pixel_values": x.transpose(2, 0, 1)[None]})[0][0]
        return vector / np.linalg.norm(vector)

    def similarity(self, vector, caption):
        if caption not in self.text_cache:
            tokens = np.asarray([self.tokenizer.encode(caption).ids], dtype=np.int64)
            encoding = self.text.run(["text_embeds"], {"input_ids": tokens})[0][0]
            self.text_cache[caption] = encoding / np.linalg.norm(encoding)
        return float(vector @ self.text_cache[caption])


def calibrate():
    rows = [r for r in read_rows(ROOT / "data/manifest.jsonl") if r["tags"][0] != "nsfw_placeholder"]
    encoder = Encoder(4)
    calibration = []
    for i, row in enumerate(rows, 1):
        path = ROOT / row["image"]
        with Image.open(path) as im:
            image = im.convert("RGB")
        f = features(image, row["caption"])
        f.update(boundary(image))
        f["clip"] = encoder.similarity(encoder.encode_image(image), row["caption"])
        calibration.append((f, set(row["expected_hits"])))
        if i % 200 == 0:
            print("Development features", i, "/", len(rows), flush=True)
    _, _, threshold, *_ = search_threshold(calibration, "clip", "alignment", "lt")
    _, safety, _ = fit_safety(calibration, [("top_boundary", "gt"), ("bottom_boundary", "gt")])
    baseline = load_config()
    improved = {k: v for k, v in baseline.items() if not k.startswith("safety_")}
    improved["alignment_min"] = threshold
    for key, direction, cutoff in safety:
        improved[f"safety_{key}_{direction}"] = cutoff
    frozen = {"calibration_size": len(rows), "development_manifest_sha256": digest(ROOT / "data/manifest.jsonl"),
              "clip_revision": CLIP_REV, "model_sha256": {k: digest(MODEL_DIR / k) for k in MODEL_FILES},
              "baseline": baseline, "improved": improved}
    atomic_json(OUT / "frozen.json", frozen)
    print("Frozen thresholds:", improved, flush=True)


class PublicBatch:
    """每个 Ray actor 只加载一次模型，同图的正负描述复用视觉向量。"""
    def __init__(self, frozen):
        self.encoder = Encoder()
        self.cfg = frozen

    def __call__(self, batch):
        output = []
        for i, filename in enumerate(batch["image"]):
            dataset = str(batch["dataset"][i])
            with Image.open(DATA / dataset / str(filename)) as im:
                image = im.convert("RGB")
            caption = str(batch["caption"][i])
            f = features(image, caption)
            vector = self.encoder.encode_image(image)
            clip = self.encoder.similarity(vector, caption)
            row = {"id": str(batch["id"][i]), "image": str(filename), "caption": caption,
                   "lighting": f["align"], "clip": clip}
            if dataset == "sugarcrepe":
                negative = str(batch["negative_caption"][i])
                row.update(negative_caption=negative, lighting_negative=features(image, negative)["align"],
                           clip_negative=self.encoder.similarity(vector, negative))
            else:
                f.update(boundary(image))
                row.update({k: f[k] for k in ("clarity","band","bottom_band_dark","top_stddev","top_boundary",
                                               "bottom_boundary","top_y_fraction","bottom_y_fraction")})
                for method, score in (("baseline", f["align"]), ("improved", clip)):
                    result = decide({}, {**f, "align": score}, self.cfg[method])
                    row[method] = result["decision"]
                    row[method + "_hits"] = result["hit_rules"]
            output.append(row)
        return {key: [row[key] for row in output] for key in output[0]}


def evaluate(workers):
    import ray
    from pipeline import STAGES, stage_pred, write_csv

    frozen = json.loads((OUT / "frozen.json").read_text())
    assert frozen["clip_revision"] == CLIP_REV
    if {k: digest(MODEL_DIR / k) for k in MODEL_FILES} != frozen["model_sha256"]:
        raise ValueError("Model assets do not match frozen development configuration")
    ray.init(address="local", num_cpus=workers * 2, include_dashboard=False, log_to_driver=False,
             _node_ip_address="127.0.0.1", runtime_env={"env_vars": {
                 "PYTHONPATH": str(ROOT / "src"), "TOKENIZERS_PARALLELISM": "false", "WASH_CLIP_DIR": str(MODEL_DIR)}})
    summary = {"frozen_sha256": digest(OUT / "frozen.json"), "ray_workers": workers}
    try:
        with tempfile.TemporaryDirectory(dir=OUT) as temp:
            stage = Path(temp)
            for dataset, expected in (("sugarcrepe", 245), ("cc12m", 500)):
                manifest = DATA / dataset / "manifest.jsonl"
                source = read_rows(manifest)
                items = [{**r, "dataset": dataset} for r in source]
                scores = (ray.data.from_items(items, override_num_blocks=workers * 4)
                          .map_batches(PublicBatch, batch_size=8, batch_format="numpy", compute=ray.data.ActorPoolStrategy(size=workers),
                                       num_cpus=2, fn_constructor_kwargs={"frozen": frozen}).take_all())
                scores.sort(key=lambda r: r["id"])
                if len(scores) != expected or {r["id"] for r in scores} != {r["id"] for r in source}:
                    raise ValueError(f"Unexpected coverage for {dataset}")
                write_csv(stage / (dataset + ".csv"), list(scores[0]), scores)
                stats = {"rows": len(scores), "manifest_sha256": digest(manifest),
                         "scores_sha256": digest(stage / (dataset + ".csv"))}
                if dataset == "sugarcrepe":
                    for name in ("lighting","clip"):
                        margins = [r[name] - r[name + "_negative"] for r in scores]
                        stats[name] = {"correct": sum(v > 1e-7 for v in margins),
                                       "wrong": sum(v < -1e-7 for v in margins),
                                       "tie": sum(abs(v) <= 1e-7 for v in margins)}
                else:
                    for method in ("baseline", "improved"):
                        kept = {r["id"] for r in scores if r[method] == "keep"}
                        lines(stage / f"keep_{method}.jsonl", [r for r in source if r["id"] in kept])
                        flags = {r["id"]: stage_pred({"hit_rules": r[method + "_hits"]}) for r in scores}
                        seen = set()
                        stages = {}
                        for stage_name in STAGES:
                            hits = {key for key, tags in flags.items() if tags[stage_name]}
                            stages[stage_name] = {"hits": len(hits), "new_drops": len(hits - seen)}
                            seen.update(hits)
                        assert len(seen) + len(kept) == len(source)
                        stats[method] = {"keep": len(kept), "drop": len(seen), "stages": stages}
                    stats["download_status"] = dict(Counter(r["status"] for r in read_rows(DATA / dataset / "download_log.jsonl")))
                summary[dataset] = stats
                print(dataset, stats, flush=True)
            atomic_json(stage / "summary.json", summary)
            for path in stage.iterdir():
                os.replace(path, OUT / path.name)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["calibrate", "evaluate"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "calibrate":
        calibrate()
    else:
        evaluate(args.workers)

