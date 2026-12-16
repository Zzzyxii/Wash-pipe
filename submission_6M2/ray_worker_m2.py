
import io, json, os
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageChops, ImageFilter, ImageStat
from tokenizers import Tokenizer

def _mean_rgb(im): return sum(ImageStat.Stat(im).mean) / 3.0
def _maxstd_rgb(im): return max(ImageStat.Stat(im).stddev)
def _gray_ratio(im, lo, hi):
    hist = im.convert("L").histogram()
    return sum(hist[lo:hi]) / (sum(hist) or 1)

def compute_boundary(image):
    pixels = np.asarray(image.resize((96, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    adj = (pixels[:-1] + pixels[1:]) * 0.5
    upper, lower = adj[:-3], adj[3:]
    contrast = np.quantile(np.max(np.abs(upper - lower), axis=2), 0.25, axis=1)
    def score(rows, ch):
        c = np.median(rows, axis=1, keepdims=True)
        sp = np.quantile(np.max(np.abs(rows - c), axis=2), 0.75, axis=1)
        return ch / (5.0 + sp)
    return float(score(upper[:27], contrast[:27]).max()), float(score(lower[-27:], contrast[-27:]).max())

class RayCleanerActor:
    def __init__(self, sub_root, clip_dir, cfg):
        self.root = Path(sub_root)
        self.cfg = cfg
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        cdir = Path(clip_dir)
        self.vision = ort.InferenceSession(str(cdir / "vision_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
        self.text = ort.InferenceSession(str(cdir / "text_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(cdir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=77)
        prep = json.loads((cdir / "preprocessor_config.json").read_text())
        self.mean = np.array(prep["image_mean"], dtype=np.float32)
        self.std = np.array(prep["image_std"], dtype=np.float32)
        self.size = prep["size"]["shortest_edge"]
        self.tcache = {}

    def _clip(self, image, caption):
        s = self.size
        w, h = image.size
        nw, nh = max(s, w * s // min(w, h)), max(s, h * s // min(w, h))
        l, t = (nw - s) // 2, (nh - s) // 2
        box = (l * w / nw, t * h / nh, (l + s) * w / nw, (t + s) * h / nh)
        crop = image.resize((s, s), Image.Resampling.BICUBIC, box=box)
        x = (np.asarray(crop, dtype=np.float32) / 255.0 - self.mean) / self.std
        v = self.vision.run(["image_embeds"], {"pixel_values": x.transpose(2, 0, 1)[None]})[0][0]
        v = v / np.linalg.norm(v)
        if caption not in self.tcache:
            ids = np.asarray([self.tok.encode(caption).ids], dtype=np.int64)
            e = self.text.run(["text_embeds"], {"input_ids": ids})[0][0]
            self.tcache[caption] = e / np.linalg.norm(e)
        return float(v @ self.tcache[caption])

    def __call__(self, batch):
        out = []
        for i in range(len(batch["doc_id"])):
            rel = str(batch["image_path"][i])
            cap = str(batch["caption"][i])
            raw = batch["image_bytes"][i]
            im = Image.open(io.BytesIO(bytes(raw))).convert("RGB")
            w, h = im.size
            clarity = float(ImageStat.Stat(im.convert("L").filter(ImageFilter.FIND_EDGES)).mean[0])
            bdark = float(_gray_ratio(im.crop((0, int(h * 0.90), w, h)), 0, 60))
            wstd = float(_maxstd_rgb(im))
            tb, bb = compute_boundary(im)
            cscore = self._clip(im, cap)

            hit_aes = clarity > self.cfg["aesthetics_max"]
            hit_ali = cscore < self.cfg["align_min"]
            safety_flag = (wstd < self.cfg["safety_whole_stddev_lt"]) or ("nsfw" in cap.lower())
            watermark_flag = (tb > self.cfg["wm_top_boundary_gt"]
                              or bb > self.cfg["wm_bottom_boundary_gt"]
                              or bdark > self.cfg["wm_bottom_dark_gt"])
            reasons = []
            if hit_aes: reasons.append(f"低质(clarity={clarity:.2f})")
            if hit_ali: reasons.append(f"图文不对齐(clip={cscore:.3f})")
            if safety_flag: reasons.append(f"安全拦截(whole_std={wstd:.1f})")
            if watermark_flag: reasons.append(f"水印/广告(tb={tb:.2f},bb={bb:.2f})")
            out.append({
                "doc_id": str(batch["doc_id"][i]),
                "image_path": rel,
                "caption": cap,
                "aesthetics_score": round(clarity, 3),
                "align_score": round(cscore, 4),
                "safety_flag": bool(safety_flag),
                "watermark_flag": bool(watermark_flag),
                "hit_aesthetic": bool(hit_aes),
                "hit_alignment": bool(hit_ali),
                "top_boundary": round(tb, 3),
                "bottom_boundary": round(bb, 3),
                "hit_rules": ";".join(reasons),
                "decision": "drop" if reasons else "keep",
            })
        return {k: [r[k] for r in out] for k in out[0]}
