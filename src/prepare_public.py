"""固定公开样本与 CLIP 版本。运行 python3 src/prepare_public.py cc12m|sugarcrepe|models。"""
import argparse
import csv
import hashlib
import io
import ipaddress
import json
import os
from pathlib import Path
import random
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin, urlsplit

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "public"
SEED = 20261130
TSV = "https://drive.usercontent.google.com/download?id=1mZ_sHAp7jpMfFVY2TFN9wZioYujoYfCL&export=download&confirm=t"
TSV_SIZE = 2707204412
CLIP_REV = "6b7c523703ae26e39be4b03774966f8571c7f523"
MODEL_DIR = Path(os.environ.get("WASH_CLIP_DIR", f"/tmp/wash-clip-{CLIP_REV[:8]}"))
SUGAR = "https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/main/data/swap_obj.json"
SUGAR_HASH = "073cdb8e253d053614e80710834d9773b09dbc1dd0a412f6f9492262caa1dcad"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
LIMIT = 8 * 1024 * 1024


MODEL_HASHES = {
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "preprocessor_config.json": "6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f",
}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def check_public_url(url):
    target = urlsplit(url)
    if target.scheme not in {"https", "http"} or target.username or target.password or target.port not in {None, 80, 443}:
        raise ValueError("unsupported URL")
    if not target.hostname:
        raise ValueError("missing hostname")
    addresses = socket.getaddrinfo(target.hostname, target.port or 443, type=socket.SOCK_STREAM)
    if any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ValueError("non-public address")


def fetch_image(url):
    for _ in range(5):
        check_public_url(url)
        with requests.get(url, stream=True, allow_redirects=False, timeout=(4, 6)) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            payload = bytearray()
            for chunk in response.iter_content(65536):
                payload.extend(chunk)
                if len(payload) > LIMIT:
                    raise ValueError("image exceeds 8 MiB")
            with Image.open(io.BytesIO(payload)) as original:
                if original.width * original.height > 32_000_000:
                    raise ValueError("image exceeds 32 MP")
                image = ImageOps.exif_transpose(original).convert("RGB")
                width, height = image.size
                image.thumbnail((768, 768), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=92)
            return buffer.getvalue(), hashlib.sha256(payload).hexdigest(), width, height
    raise ValueError("too many redirects")


def attempt(url):
    try:
        return fetch_image(url), None
    except (OSError, ValueError, requests.RequestException, Image.DecompressionBombError) as exc:
        code = getattr(getattr(exc, "response", None), "status_code", "")
        return None, f"{type(exc).__name__} {code}".strip()


def candidate_pool():
    rng = random.Random(SEED)
    window = 192 * 1024
    # One random byte window per stratum. Only whole TSV lines enter the sampling frame.
    offsets = [rng.randrange(i * TSV_SIZE // 16, (i + 1) * TSV_SIZE // 16 - window) for i in range(16)]

    def get_window(start):
        for trial in range(3):
            try:
                end = start + window - 1
                r = requests.get(TSV + f"&offset={start}", headers={"Range": f"bytes={start}-{end}"}, timeout=25, stream=True)
                with r:
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{TSV_SIZE}":
                        raise ValueError(f"unexpected TSV range {r.status_code}")
                    raw = r.raw.read(window + 1)
                if len(raw) != window:
                    raise IOError("incomplete TSV byte range")
                return list(csv.reader([s.decode("utf-8") for s in raw.split(b"\n")[1:-1]], delimiter="\t", quoting=csv.QUOTE_NONE))
            except (ValueError, OSError, requests.RequestException):
                if trial == 2:
                    raise
                time.sleep(trial + 1)
    candidates = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(get_window, offsets):
            for fields in rows:
                if len(fields) == 2 and fields[1].strip():
                    candidates.setdefault(fields[0], fields[1].strip())
    pairs = sorted(candidates.items())
    rng.shuffle(pairs)
    return pairs, offsets, window


def cc12m(stage):
    pairs, offsets, window = candidate_pool()
    print("CC12M candidate pool", len(pairs), flush=True)
    selected, ledger, seen = [], [], set()
    with ThreadPoolExecutor(max_workers=24) as workers:
        for start in range(0, len(pairs), 48):
            batch = pairs[start:start + 48]
            fetched = workers.map(attempt, (url for url, _ in batch))
            for (url, caption), (result, error) in zip(batch, fetched):
                entry = {"url": url, "status": error or "usable"}
                if result is not None:
                    data, raw_hash, width, height = result
                    digest = hashlib.sha256(data).hexdigest()
                    if digest in seen:
                        entry["status"] = "duplicate_image"
                    elif len(selected) >= 500:
                        entry["status"] = "over_quota"
                    else:
                        seen.add(digest)
                        key = "cc-" + hashlib.sha256(url.encode()).hexdigest()[:20]
                        image_path = "images/" + key + ".jpg"
                        (stage / image_path).write_bytes(data)
                        selected.append(dict(id=key, image=image_path, caption=caption, source_url=url,
                                             raw_sha256=raw_hash, image_sha256=digest, width=width, height=height))
                ledger.append(entry)
            print(f"CC12M {len(selected)}/500, attempted {len(ledger)}", flush=True)
            if len(selected) == 500:
                break
    if len(selected) != 500:
        raise RuntimeError(f"Only {len(selected)} usable images")
    lines(stage / "manifest.jsonl", selected)
    lines(stage / "download_log.jsonl", ledger)
    (stage / "sampling.json").write_text(json.dumps(dict(seed=SEED, source=TSV, bytes=TSV_SIZE,
        window_offsets=offsets, window_bytes=window, candidate_count=len(pairs)), indent=2))
    blind = random.Random(SEED + 1).sample(sorted(selected, key=lambda row: row["id"]), 150)
    lines(stage / "blind150.jsonl", [{key: row[key] for key in ("id", "image", "caption")} for row in blind])


def sugarcrepe(stage):
    r = requests.get(SUGAR, timeout=20)
    r.raise_for_status()
    if hashlib.sha256(r.content).hexdigest() != SUGAR_HASH:
        raise ValueError("Official swap_obj annotations changed")
    rows = json.loads(r.content)
    names = sorted({row["filename"] for row in rows.values()})
    def get(name):
        if name != Path(name).name or not name.endswith(".jpg"):
            raise ValueError("invalid COCO filename")
        for trial in range(3):
            result, error = attempt(COCO + name)
            if result is not None:
                (stage / "images" / name).write_bytes(result[0])
                return
        raise RuntimeError(f"COCO {name}: {error}")
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(get, names))
    assert len(rows) == 245
    lines(stage / "manifest.jsonl", [dict(id=f"swap-{key}", image="images/" + row["filename"],
          caption=row["caption"], negative_caption=row["negative_caption"], source_url=COCO + row["filename"])
          for key, row in rows.items()])
    print("SugarCrepe", len(rows), "pairs,", len(names), "images", flush=True)


def models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    def get(name):
        target = MODEL_DIR / Path(name).name
        if target.is_file() and file_hash(target) == MODEL_HASHES[name]:
            return
        url = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{CLIP_REV}/{name}"
        for trial in range(3):
            try:
                with requests.get(url, params={"download":"true","t":int(time.time())}, stream=True, timeout=(10,60)) as response:
                    response.raise_for_status()
                    with tempfile.NamedTemporaryFile(dir=MODEL_DIR, delete=False) as handle:
                        tmp = Path(handle.name)
                        try:
                            for chunk in response.iter_content(1 << 20):
                                handle.write(chunk)
                            if handle.tell() < 100:
                                raise IOError("incomplete model asset")
                            handle.flush()
                            if file_hash(tmp) != MODEL_HASHES[name]:
                                raise IOError("Model asset checksum mismatch")
                            os.replace(tmp, target)
                        finally:
                            tmp.unlink(missing_ok=True)
                print(name, target.stat().st_size, flush=True)
                return
            except (OSError, requests.RequestException):
                if trial == 2:
                    raise
                time.sleep(trial + 1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get, MODEL_HASHES))


def verify_dataset(target, name):
    rows = [json.loads(row) for row in (target / "manifest.jsonl").read_text().splitlines()]
    expected = 500 if name == "cc12m" else 245
    if len(rows) != expected or len({r["id"] for r in rows}) != expected:
        raise ValueError(f"Incomplete {name} manifest")
    for row in rows:
        path = target / row["image"]
        if not path.is_file() or ("image_sha256" in row and file_hash(path) != row["image_sha256"]):
            raise ValueError(f"Missing or changed sample {row['id']}")
    if name == "cc12m":
        ids = [json.loads(line)["id"] for line in (target / "blind150.jsonl").read_text().splitlines()]
        if len(ids) != 150 or len(set(ids)) != 150 or not set(ids) <= {r["id"] for r in rows}:
            raise ValueError("Invalid 150-item blind subset")



def prepare(name):
    if name == "models":
        models()
        return
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / name
    if target.is_dir():
        verify_dataset(target, name)
        return
    with tempfile.TemporaryDirectory(dir=DATA) as temporary:
        stage = Path(temporary) / name
        (stage / "images").mkdir(parents=True)
        (cc12m if name == "cc12m" else sugarcrepe)(stage)
        try:
            stage.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify_dataset(target, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("cc12m", "sugarcrepe", "models", "all"))
    name = parser.parse_args().dataset
    if name == "all":
        with ThreadPoolExecutor(max_workers=3) as jobs:
            list(jobs.map(prepare, ("models", "sugarcrepe", "cc12m")))
    else:
        prepare(name)
