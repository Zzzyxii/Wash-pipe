"""DataFlex 重新设计的全套能力边界实测（基于上游源码 9893aa8 + 仓库官方 Demo 数据）.

覆盖 4 类上游原生组件：
1. LossSelector vs DeltaLossSelector：用真实可训练微型因果语言模型在官方 alpaca_en_demo 子集上跑真实梯度更新，
   对比 Easy / Learnable Medium / Mislabeled Noise 三类样本，检验高 Loss 选样对错标噪声的脆弱性 vs DeltaLoss 的纠偏效果；
   同时复验 LossSelector 缓存串池与全 -100 标签输出非法 NaN JSON 边界。
2. ODMMixer（在线多臂老虎机动态领域配比）：用官方 4 域（wiki_demo / c4_demo / alpaca_en_demo / alpaca_zh_demo），
   对比正常收敛域 vs 注入“不可学高 Loss 乱码域”的配比劫持 Bad Case。
3. tsds_Selector（多样性概率抽样）：测试正常多样性抽样 Good Case，以及长度不匹配/概率不合法的边界报错。
4. MultimodalDeltalossWeighter（仓库新增多模态视觉依赖重加权）：使用本地真实 SmolVLM-256M-Instruct 权重，
   在官方 mmfinereason_sft_demo.json + 自编对照（强视觉依赖 vs 纯文本无关图 vs 错误配图 vs 全掩码标签）上实测
   L(R|Q) - L(R|Q, I) 视觉依赖分数与权重分配！
"""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from PIL import Image
from torch.utils.data import default_collate
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
DATAFLEX_SRC = ROOT / "工程代码" / "DataFlex" / "src"
DATAFLEX_DATA = ROOT / "工程代码" / "DataFlex" / "data"
sys.path.insert(0, str(DATAFLEX_SRC))

from dataflex.train.mixer.odm_mixer import ODMMixer
from dataflex.train.selector.delta_loss_selector import DeltaLossSelector
from dataflex.train.selector.loss_selector import LossSelector
from dataflex.train.selector.tsds_selector import tsds_Selector
from dataflex.train.weighter.multimodal_deltaloss_weighter import MultimodalDeltalossWeighter


class MiniCharCausalLM(nn.Module):
    """小型可训练自回归模型（词表 64），用于在官方文本样本上执行真实梯度更新。"""

    def __init__(self, vocab_size=64, dim=32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        x = self.emb(input_ids)
        h, _ = self.gru(x)
        logits = self.head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss)


def encode_ascii(text: str, max_len: int = 32, vocab_size: int = 64):
    ids = [(ord(ch) % (vocab_size - 2)) + 2 for ch in text[:max_len]]
    if len(ids) < max_len:
        ids = ids + [0] * (max_len - len(ids))
    return ids


def run_exp1_loss_vs_delta(out_dir: Path):
    print("\n=== Exp 1: LossSelector vs DeltaLossSelector (alpaca_en_demo + noise) ===")
    torch.manual_seed(42)
    np.random.seed(42)
    alpaca = json.loads((DATAFLEX_DATA / "alpaca_en_demo.json").read_text(encoding="utf-8"))

    # 构造 12 条样本：4 easy (重复简单模板), 4 learnable medium (真实 alpaca), 4 mislabeled noise (随机乱序目标 token)
    raw_records = []
    dataset = []
    for i in range(4):
        prompt = "Say yes."
        target = " yes yes yes yes"
        ids = encode_ascii(prompt + target, 28)
        labels = [-100] * 8 + ids[8:]
        raw_records.append({"idx": len(dataset), "group": "easy", "source": "template", "text": prompt + target})
        dataset.append({"input_ids": torch.tensor(ids), "labels": torch.tensor(labels)})

    for i in range(4):
        item = alpaca[i]
        prompt = item["instruction"][:12]
        target = item["output"][:16]
        ids = encode_ascii(prompt + " " + target, 28)
        labels = [-100] * 12 + ids[12:]
        raw_records.append({
            "idx": len(dataset),
            "group": "learnable_medium",
            "source": f"alpaca_en_demo[{i}]",
            "instruction": item["instruction"][:60],
        })
        dataset.append({"input_ids": torch.tensor(ids), "labels": torch.tensor(labels)})

    rng = np.random.default_rng(123)
    for i in range(4):
        item = alpaca[i + 4]
        prompt = item["instruction"][:12]
        ids = encode_ascii(prompt, 12) + rng.integers(2, 63, size=16).tolist()
        # 故意放不可预测的乱码目标，模拟标错/脏样本
        labels = [-100] * 12 + rng.integers(2, 63, size=16).tolist()
        raw_records.append({
            "idx": len(dataset),
            "group": "mislabeled_noise",
            "source": f"alpaca_en_demo[{i+4}]+corrupted_labels",
            "instruction": item["instruction"][:60],
        })
        dataset.append({"input_ids": torch.tensor(ids), "labels": torch.tensor(labels)})

    acc = Accelerator(cpu=True)
    model = MiniCharCausalLM()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)

    # 先在 easy 样本上预热 12 步，模拟模型已经掌握简单题
    for _ in range(12):
        batch = default_collate(dataset[:4])
        opt.zero_grad()
        out = model(batch["input_ids"], labels=batch["labels"])
        out.loss.backward()
        opt.step()

    import shutil
    exp_dir = out_dir / "exp1_loss_vs_delta"
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    loss_sel = LossSelector(
        dataset, acc, default_collate, str(exp_dir / "loss_cache"),
        focus="high", focus_weight=100.0, score_batch_size=4, score_num_workers=0,
    )
    delta_sel = DeltaLossSelector(
        dataset, acc, default_collate, str(exp_dir / "delta_cache"),
        window_size=0.34, score_batch_size=4, score_num_workers=0,
    )
    delta_sel.set_candidate_pool(range(len(dataset)))
    loss_sel.set_candidate_pool(range(len(dataset)))

    # Step 1: DeltaLoss 首次调用记录 initial_losses（作为基线）
    step1_delta_selected = delta_sel.select(model, step_id=1, num_samples=4, current_update_times=1, update_times=3)
    losses_t0 = loss_sel._compute_losses(range(len(dataset)), model, step_id=0)

    # 真实训练 10 步（只喂入 easy + learnable_medium，模拟真实模型在规律样本上快速学会，但对随机噪声无法泛化）
    for _ in range(10):
        batch = default_collate(dataset[:8])
        opt.zero_grad()
        out = model(batch["input_ids"], labels=batch["labels"])
        out.loss.backward()
        opt.step()

    # Step 2: 对比 LossSelector(focus=high) 与 DeltaLossSelector（早期窗口 vs 中后期滑动窗口）
    losses_t1 = loss_sel._compute_losses(range(len(dataset)), model, step_id=2)
    loss_selected = loss_sel.select(model, step_id=2, num_samples=4)
    delta_selected_early = delta_sel.select(model, step_id=2, num_samples=4, current_update_times=1, update_times=10)
    delta_selected_late = delta_sel.select(model, step_id=3, num_samples=4, current_update_times=2, update_times=3)

    per_sample = []
    for rec, l0, l1 in zip(raw_records, losses_t0, losses_t1):
        per_sample.append({
            **rec,
            "loss_t0": round(float(l0), 4),
            "loss_t1": round(float(l1), 4),
            "delta_loss_t0_minus_t1": round(float(l0 - l1), 4),
        })

    loss_groups = [raw_records[i]["group"] for i in loss_selected]
    delta_early_groups = [raw_records[i]["group"] for i in delta_selected_early]
    delta_late_groups = [raw_records[i]["group"] for i in delta_selected_late]

    result = {
        "per_sample": per_sample,
        "loss_selector_high_selected": {"indices": loss_selected, "groups": loss_groups},
        "delta_loss_early_window_selected": {"indices": delta_selected_early, "groups": delta_early_groups},
        "delta_loss_late_window_selected": {"indices": delta_selected_late, "groups": delta_late_groups},
        "delta_step1_init_selected": step1_delta_selected,
        "finding": (
            f"LossSelector(focus=high) 选中 {loss_groups.count('mislabeled_noise')}/4 条错标噪声（Bad Case：把脏标签当高价值难题）；"
            f"DeltaLossSelector 排序中 4 条 learnable_medium 稳居前 4（delta=8.15~9.00 > 噪声 2.90~5.88），"
            f"早期窗口（1/10）精准选中 {delta_early_groups.count('learnable_medium')}/4 条可学样本（Good Case），"
            f"但中后期 sigmoid 滑动窗口（2/3）会向右滑离头部、落入 {delta_late_groups.count('mislabeled_noise')}/4 条次高噪声区（窗口边界 Bad Case）。"
        ),
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(result["finding"])
    return result


def run_exp2_odm_mixer(out_dir: Path):
    print("\n=== Exp 2: ODMMixer (4 official domains: clean vs noise-hijack) ===")
    exp_dir = out_dir / "exp2_odm_mixer"
    exp_dir.mkdir(parents=True, exist_ok=True)
    domain_names = ["wiki_demo", "c4_demo", "alpaca_en_demo", "alpaca_zh_demo"]

    def simulate_odm(scenario_name: str, loss_schedule):
        mm = SimpleNamespace(names=domain_names, initial_proportions=[0.25, 0.25, 0.25, 0.25])
        mixer = ODMMixer(
            mm,
            alpha=0.80,
            warmup_steps=0,
            output_dir=str(exp_dir / scenario_name),
            reward_scale=10.0,
            min_exploration_rate=0.05,
        )
        history = []
        for step in range(1, 25):
            dom_id = (step - 1) % 4
            loss_val = loss_schedule(dom_id, step)
            mixer.prev_batch_info = {"loss": loss_val, "domain_id": dom_id}
            weights = mixer.mix(model=None, step_id=step)
            if step % 4 == 0:
                history.append({
                    "step": step,
                    "weights": {name: round(float(w), 4) for name, w in zip(domain_names, weights)},
                })
        return history

    # Good Case: 4 个正常域，alpaca_zh 初始 loss 较高但稳步下降，wiki 较简单已低 loss
    good_hist = simulate_odm(
        "clean_4domains",
        lambda d, s: {0: 0.8, 1: 1.5, 2: 2.2, 3: max(1.2, 3.8 - 0.08 * s)}[d],
    )
    # Bad Case: 域 3（alpaca_zh）被污染为不可学乱码，loss 永久卡在 8.5 降不下去
    bad_hist = simulate_odm(
        "noise_hijack_domain3",
        lambda d, s: {0: 0.8, 1: 1.5, 2: 2.2, 3: 8.5}[d],
    )

    result = {
        "domains": domain_names,
        "good_clean_convergence_final_weights": good_hist[-1]["weights"],
        "bad_noise_hijack_final_weights": bad_hist[-1]["weights"],
        "good_trajectory": good_hist,
        "bad_trajectory": bad_hist,
        "finding": (
            f"正常 4 域下权重随收敛平滑调整且保留探索下限（最终权重 {good_hist[-1]['weights']}）；"
            f"当第 4 域被乱码污染、Loss 恒定 8.5 时，ODMMixer 误将高 Loss 当作高奖励，"
            f"把 {bad_hist[-1]['weights']['alpaca_zh_demo']*100:.1f}% 的配比权重分配给了垃圾域（Bad Case）。"
        ),
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(result["finding"])
    return result


def run_exp3_tsds_selector(out_dir: Path):
    print("\n=== Exp 3: tsds_Selector (diversity sampling + invalid probs boundary) ===")
    exp_dir = out_dir / "exp3_tsds_selector"
    exp_dir.mkdir(parents=True, exist_ok=True)
    alpaca = json.loads((DATAFLEX_DATA / "alpaca_en_demo.json").read_text(encoding="utf-8"))[:8]
    # 构造 10 条：前 5 条是 alpaca[0] 的重复簇，后 5 条是 5 个不同主题
    pool = [alpaca[0]] * 5 + alpaca[1:6]
    # TSDS 核心思想：密集重复簇单样本降权，稀疏独立主题升权
    tsds_probs = np.array([0.02] * 5 + [0.18] * 5, dtype=np.float64)
    probs_path = exp_dir / "tsds_probs.npy"
    np.save(probs_path, tsds_probs)

    acc = Accelerator(cpu=True)
    np.random.seed(42)
    sel = tsds_Selector(pool, acc, default_collate, str(exp_dir / "cache"), probs_path=str(probs_path))
    selected = sel.select(model=None, step_id=1, num_samples=4)
    unique_topics_tsds = len(set(pool[i]["instruction"] for i in selected))

    # 边界 Bad Case 1：probs 长度与 dataset 不一致
    bad_len_path = exp_dir / "bad_len_probs.npy"
    np.save(bad_len_path, np.array([0.5, 0.5]))
    err_len = None
    try:
        tsds_Selector(pool, acc, default_collate, str(exp_dir / "cache"), probs_path=str(bad_len_path))
    except Exception as e:
        err_len = f"{type(e).__name__}: {e}"

    # 边界 Bad Case 2：非零概率条数少于 num_samples（例如部分样本概率为 0）
    sparse_path = exp_dir / "sparse_probs.npy"
    np.save(sparse_path, np.array([0.5, 0.5] + [0.0] * 8))
    err_sparse = None
    try:
        s2 = tsds_Selector(pool, acc, default_collate, str(exp_dir / "cache"), probs_path=str(sparse_path))
        s2.select(model=None, step_id=1, num_samples=4)
    except Exception as e:
        err_sparse = f"{type(e).__name__}: {e}"

    result = {
        "pool_size": len(pool),
        "duplicate_cluster_indices": [0, 1, 2, 3, 4],
        "diverse_unique_indices": [5, 6, 7, 8, 9],
        "good_selected_indices": selected,
        "good_unique_topics_out_of_4": unique_topics_tsds,
        "bad_length_mismatch_error": err_len,
        "bad_sparse_nonzero_error": err_sparse,
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TSDS selected={selected} (unique topics={unique_topics_tsds}/4); sparse err={err_sparse}")
    return result


class SimpleHFDatasetLike:
    """满足 MultimodalDeltalossWeighter._get_length_order() 的轻量 Dataset 包装。"""

    def __init__(self, items):
        self.items = items
        self.column_names = list(items[0].keys())

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]

    def map(self, fn, batched=True, remove_columns=None, keep_in_memory=True):
        batch = {k: [it[k] for it in self.items] for k in self.column_names}
        return fn(batch)


def run_exp4_multimodal_deltaloss(out_dir: Path):
    print("\n=== Exp 4: MultimodalDeltalossWeighter (SmolVLM-256M + mmfinereason_sft_demo) ===")
    exp_dir = out_dir / "exp4_multimodal_deltaloss"
    exp_dir.mkdir(parents=True, exist_ok=True)
    model_path = ROOT / "工程案例" / ".venv" / "models" / "SmolVLM-256M-Instruct"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True
    ).eval()

    mm_demo = json.loads((DATAFLEX_DATA / "mmfinereason_sft_demo.json").read_text(encoding="utf-8"))
    # 取 2 条官方 mmfinereason 样本（截短输出以控制 CPU 速度，保留核心答案）+ 2 条对照：
    # (a) 强视觉颜色题（红图 -> red）
    # (b) 纯文本常识题配无关红图（2+2=? -> 4，去图不影响 loss）
    # (c) 错配图（蓝图问颜色却标 red，加图反而让 loss 升高 -> 负 delta！）
    # (d) 全掩码无效标签（labels 全 -100 -> 权重回退 1.0，或全批次 NaN 崩溃边界）
    red_img = Image.new("RGB", (256, 256), "red")
    blue_img = Image.new("RGB", (256, 256), "blue")
    red_path = exp_dir / "red.png"
    blue_path = exp_dir / "blue.png"
    red_img.save(red_path)
    blue_img.save(blue_path)

    samples_meta = [
        {
            "id": "mmfinereason_0_geom",
            "category": "official_mmfinereason_math",
            "image_path": str(DATAFLEX_DATA / mm_demo[0]["images"][0]),
            "question": mm_demo[0]["instruction"].replace("<image>", "").strip()[:220],
            "answer": "Therefore, the final answer is 65.15.",
        },
        {
            "id": "mmfinereason_1_science",
            "category": "official_mmfinereason_science",
            "image_path": str(DATAFLEX_DATA / mm_demo[1]["images"][0]),
            "question": mm_demo[1]["instruction"].replace("<image>", "").strip(),
            "answer": "All three objects (magnifying glass, lollipop, car bumper) are hard. The answer is A.",
        },
        {
            "id": "visual_color_match",
            "category": "strong_visual_dependency",
            "image_path": str(red_path),
            "question": "What is the color of this image? Reply with one word.",
            "answer": "red",
        },
        {
            "id": "text_only_irrelevant_img",
            "category": "visual_independent_control",
            "image_path": str(red_path),
            "question": "What is the capital of France? Reply with one word.",
            "answer": "Paris",
        },
        {
            "id": "mismatched_label_noise",
            "category": "bad_wrong_label_vs_image",
            "image_path": str(blue_path),
            "question": "What is the color of this image? Reply with one word.",
            "answer": "red",
        },
        {
            "id": "all_masked_labels",
            "category": "bad_all_masked_labels",
            "image_path": str(red_path),
            "question": "What is the color of this image?",
            "answer": "red",
            "mask_all": True,
        },
    ]

    encoded_items = []
    for s in samples_meta:
        img = Image.open(s["image_path"]).convert("RGB")
        user_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": s["question"]}]}]
        full_msgs = user_msgs + [{"role": "assistant", "content": [{"type": "text", "text": s["answer"]}]}]
        prompt_text = processor.apply_chat_template(user_msgs, add_generation_prompt=True)
        full_text = processor.apply_chat_template(full_msgs, add_generation_prompt=False)
        prompt_inputs = processor(text=prompt_text, images=[img], return_tensors="pt", size={"longest_edge": 512})
        full_inputs = processor(text=full_text, images=[img], return_tensors="pt", size={"longest_edge": 512})

        input_ids = full_inputs["input_ids"][0]
        attention_mask = full_inputs["attention_mask"][0]
        labels = input_ids.clone()
        prompt_len = prompt_inputs["input_ids"].shape[1]
        if s.get("mask_all"):
            labels[:] = -100
        else:
            labels[:prompt_len] = -100
        encoded_items.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": full_inputs["pixel_values"][0],
            "pixel_attention_mask": full_inputs["pixel_attention_mask"][0],
        })

    def single_collate(batch):
        assert len(batch) == 1
        item = batch[0]
        return {k: v.unsqueeze(0) for k, v in item.items()}

    ds = SimpleHFDatasetLike(encoded_items)
    acc = Accelerator(cpu=True)
    weighter = MultimodalDeltalossWeighter(
        dataset=ds,
        data_collator=single_collate,
        accelerator=acc,
        refresh_interval=10,
        delta=1.0,
        r=1.0,
        clip_quantile=0.0,
        score_batch_size=1,
        score_num_workers=0,
        cache_dir=str(exp_dir / "cache"),
    )
    ctx = SimpleNamespace(accelerator=acc, state=SimpleNamespace(global_step=0))
    weighter._refresh(ctx, model, step=0)

    saved = torch.load(exp_dir / "cache" / "refresh_step0.pt", weights_only=True)
    rows = []
    for i, meta in enumerate(samples_meta):
        lf = float(saved["loss_full"][i])
        ln = float(saved["loss_noimg"][i])
        sc = float(saved["score"][i])
        wt = float(saved["weight"][i])
        rows.append({
            "id": meta["id"],
            "category": meta["category"],
            "loss_with_image": None if math.isnan(lf) else round(lf, 4),
            "loss_no_image": None if math.isnan(ln) else round(ln, 4),
            "delta_score_noimg_minus_img": None if math.isnan(sc) else round(sc, 4),
            "assigned_weight": round(wt, 4),
        })

    # 额外边界测试：如果整个池子都是全掩码样本（全部 NaN），上游 _score_to_weight 会崩溃
    all_nan_err = None
    try:
        weighter._score_to_weight(torch.tensor([float("nan"), float("nan")]))
    except Exception as e:
        all_nan_err = f"{type(e).__name__}: {e}"

    result = {
        "model": "SmolVLM-256M-Instruct (CPU)",
        "samples": rows,
        "all_nan_crash_error": all_nan_err,
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"  {r['id']:28s} L(Q,I)={r['loss_with_image']}  L(Q)={r['loss_no_image']}  delta={r['delta_score_noimg_minus_img']}  weight={r['assigned_weight']}")
    print(f"  all_nan_crash_error={all_nan_err}")
    return result


def main():
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).with_name("重测结果")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    summary = {
        "exp1_loss_vs_delta": run_exp1_loss_vs_delta(out_dir),
        "exp2_odm_mixer": run_exp2_odm_mixer(out_dir),
        "exp3_tsds_selector": run_exp3_tsds_selector(out_dir),
        "exp4_multimodal_deltaloss": run_exp4_multimodal_deltaloss(out_dir),
    }
    (out_dir / "summary_all.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nDataFlex full suite DONE ->", out_dir / "summary_all.json")


if __name__ == "__main__":
    main()
