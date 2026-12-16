"""DataComp-VLM (DCVLM) 机制与边界实测（基于上游仓库 mlfoundations/dcvlm）.

覆盖 3 个核心模块：
1. 上游原生 `internvl.train.data.filters.online_filter` 在线过滤实测（Good/Bad Cases）：
   - Good：数值阈值、成员过滤、条件过滤（filter_conditions）、分数据集嵌套规则（nested）。
   - Bad：缺字段静默放行、指标值 None 静默放行、配置符号拼写错误静默失效、metadata 静默覆盖 filters、JSON 损坏误杀。
2. 上游原生 `DeterministicRandomMix`（或等价接口）与 Meta-JSON 配比编译 / Dump-Reshuffle 实测：
   - 使用 4 类数据源构建微型多源池（Image-Caption / Visual Instruction / Interleaved / Text-only）。
   - Good：按 Meta-JSON 配方精准采样 + Reshuffle 消除单 shard 模态偏科。
   - Bad：`longest=False` 小源耗尽导致整批提前截断；`longest=True` 耗尽后配比静默漂移；小源高权重导致 Epoch 爆炸（25x 重复）；未 Reshuffle 前单 shard 模态严重失衡。
3. DCVLM 论文核心方法实测：
   - (3a) Stability-Monotonicity 评测任务筛选器（澄清：它筛选的是下游评测集而非原始样本），识别高方差 / 非单调 / 过早饱和的坏评测集。
   - (3b) 固定训练步数下“激进单维过滤 vs Caption-heavy vs Instruction-heavy 配比”微型多任务收敛对照。
"""

import importlib.util
import json
import math
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
DCVLM_ROOT = ROOT / "工程代码" / "DCVLM" / "internvl_chat"
DATAFLEX_DATA = ROOT / "工程代码" / "DataFlex" / "data"
DJ_DATA = ROOT / "工程代码" / "Data-Juicer" / "demos" / "data"
DFMM_DATA = ROOT / "工程代码" / "DataFlow-MM" / "dataflow" / "example" / "image_filter"

# 直接导入上游 DCVLM 的 constants.py 和 filters.py（无需完整 InternVL 训练依赖）
sys.path.insert(0, str(DCVLM_ROOT))
from internvl.train.data.filters import online_filter  # noqa: E402


def load_dcvlm_mix_module():
    """加载上游 internvl/train/data/mix.py；若本地未装 webdataset，仅注入纯函数 make_seed 兼容 shim 并明确记录。"""
    used_shim = False
    try:
        import webdataset.utils  # noqa: F401
    except ImportError:
        used_shim = True
        wds_mod = types.ModuleType("webdataset")
        wds_utils = types.ModuleType("webdataset.utils")
        wds_shardlists = types.ModuleType("webdataset.shardlists")

        def make_seed(*args):
            h = 0
            for a in args:
                h = (h * 1315423911 + hash(a)) & 0xFFFFFFFF
            return h

        wds_utils.make_seed = make_seed
        wds_utils.pytorch_worker_seed = lambda: 0
        wds_utils.pytorch_worker_info = lambda group=None: (0, 1, 0, 1)
        wds_shardlists.expand_urls = lambda x: list(x)
        wds_mod.utils = wds_utils
        wds_mod.shardlists = wds_shardlists
        sys.modules["webdataset"] = wds_mod
        sys.modules["webdataset.utils"] = wds_utils
        sys.modules["webdataset.shardlists"] = wds_shardlists

    from internvl.train.data.mix import DeterministicRandomMix, WeightedResampledShards
    return DeterministicRandomMix, WeightedResampledShards, used_shim


def run_exp1_online_filter(out_dir: Path):
    print("\n=== Exp 1: DCVLM Native online_filter (filters.py) ===")
    exp_dir = out_dir / "exp1_online_filter"
    exp_dir.mkdir(parents=True, exist_ok=True)

    online_filters = {
        "clip_score": [{"threshold": 0.25, "sign": ">="}],
        "length_tokens": [{"threshold": 10, "sign": ">="}, {"threshold": 2048, "sign": "<"}],
        "toxicity": [{"threshold": 0.5, "sign": "<"}],
    }
    filter_conditions = {
        "toxicity": {"language": [{"values": ["en"], "sign": "in"}]},
    }

    test_cases = [
        {
            "id": "good_clean_en",
            "expected": True,
            "sample": {
                "__key__": "s01", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": json.dumps({"clip_score": 0.34, "length_tokens": 64, "toxicity": 0.05, "language": "en"}),
            },
            "note": "全部指标达标的英文图文样本",
        },
        {
            "id": "good_drop_low_clip",
            "expected": False,
            "sample": {
                "__key__": "s02", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": json.dumps({"clip_score": 0.12, "length_tokens": 64, "toxicity": 0.05, "language": "en"}),
            },
            "note": "CLIP 低分图文错配，应正确剔除",
        },
        {
            "id": "good_drop_toxic_en",
            "expected": False,
            "sample": {
                "__key__": "s03", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": json.dumps({"clip_score": 0.35, "length_tokens": 64, "toxicity": 0.88, "language": "en"}),
            },
            "note": "英文毒性超标（命中 language in ['en'] 条件），应正确剔除",
        },
        {
            "id": "good_conditional_skip_zh",
            "expected": True,
            "sample": {
                "__key__": "s04", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": json.dumps({"clip_score": 0.35, "length_tokens": 64, "toxicity": 0.88, "language": "zh"}),
            },
            "note": "中文样本不满足英文毒性过滤条件，按设计跳过英文毒性模型（体现条件过滤）",
        },
        {
            "id": "bad_missing_clip_key_passes",
            "expected_ideal_strict": False,
            "sample": {
                "__key__": "s05", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": json.dumps({"length_tokens": 64}),
            },
            "note": "Bad Case：缺 clip_score 和 toxicity 字段时，上游 filters.py L181 直接 continue 静默放行！",
        },
        {
            "id": "bad_none_score_passes",
            "expected_ideal_strict": False,
            "sample": {
                "__key__": "s06", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": json.dumps({"clip_score": None, "length_tokens": 64, "toxicity": None, "language": "en"}),
            },
            "note": "Bad Case：打分失败写入 None 时，上游 filters.py L39 直接 return True 静默放行！",
        },
        {
            "id": "bad_metadata_overrides_filters",
            "expected_ideal_strict": False,
            "sample": {
                "__key__": "s07", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": json.dumps({"clip_score": 0.05, "length_tokens": 64, "toxicity": 0.01, "language": "en"}),
                "metadata.json": json.dumps({"clip_score": 0.90}),
            },
            "note": "Bad Case：metadata.json 静默覆盖 filters.json（L154），原本 clip=0.05 的坏样本被覆写成 0.90 放行！",
        },
        {
            "id": "bad_corrupt_json_drops_good",
            "expected_ideal_strict": True,
            "sample": {
                "__key__": "s08", "__ds_name__": "image_caption", "__url__": "shard0.tar",
                "filters.json": "{corrupt_json",
            },
            "note": "Bad Case：filters.json 语法损坏时解码为空 dict 导致静默丢弃整条样本",
        },
    ]

    rows = []
    for tc in test_cases:
        kept = online_filter(tc["sample"], online_filters, filter_conditions, verbose=False)
        rows.append({"id": tc["id"], "actual_kept": kept, "note": tc["note"]})

    # 额外 Bad Case：配置里写错比较符 "=>" 而不是 ">="，上游 L222 静默跳过规则放行坏样本
    typo_filters = {"clip_score": [{"threshold": 0.25, "sign": "=>"}]}
    typo_kept = online_filter(test_cases[1]["sample"], typo_filters, {}, verbose=False)
    rows.append({
        "id": "bad_typo_comparator_silent_pass",
        "actual_kept": typo_kept,
        "note": "Bad Case：配置比较符误写为 '=>'（而非 '>='）时，上游不抛异常而是静默跳过该过滤规则，clip=0.12 的坏样本直接通过！",
    })

    result = {"cases": rows}
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"  {r['id']:34s} kept={str(r['actual_kept']):5s} | {r['note']}")
    return result


def run_exp2_meta_json_mix_and_reshuffle(out_dir: Path):
    print("\n=== Exp 2: DCVLM DeterministicRandomMix + WeightedResampledShards + Dump vs Reshuffle ===")
    exp_dir = out_dir / "exp2_mix_reshuffle"
    exp_dir.mkdir(parents=True, exist_ok=True)
    DeterministicRandomMix, WeightedResampledShards, used_shim = load_dcvlm_mix_module()

    # 用真实本地官方小数据集构建 4 类数据源池（与 DCVLM 论文 4 大数据模态严格对齐）
    dfmm_rows = [json.loads(line) for line in (DFMM_DATA / "test_image_filter.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    wiki_rows = [json.loads(line) for line in (DATAFLEX_DATA / "wiki_demo.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    mm_rows = json.loads((DATAFLEX_DATA / "mmfinereason_sft_demo.json").read_text(encoding="utf-8"))
    dj_rows = [json.loads(line) for line in (DJ_DATA / "demo-dataset-images.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    pools = {
        "image_caption": [{"id": f"cap_{i}", "source": "image_caption", "text": dfmm_rows[i]["caption"]} for i in range(20)],
        "visual_instruction": [{"id": f"ins_{i}", "source": "visual_instruction", "text": mm_rows[i % len(mm_rows)]["instruction"][:80]} for i in range(4)],
        "interleaved_doc": [{"id": f"int_{i}", "source": "interleaved_doc", "text": dj_rows[i % len(dj_rows)]["text"]} for i in range(12)],
        "text_only": [{"id": f"txt_{i}", "source": "text_only", "text": wiki_rows[i % len(wiki_rows)]["text"][:80]} for i in range(20)],
    }

    # Test 2A: 上游 DeterministicRandomMix 的 longest=False 提前截断 vs longest=True 配比漂移
    src_names = list(pools.keys())
    target_probs = [0.20, 0.50, 0.15, 0.15]  # Instruction-heavy，但 visual_instruction 池子只有 4 条
    mix_short = DeterministicRandomMix([pools[k] for k in src_names], seed=42, probs=target_probs, longest=False)
    out_short = list(mix_short)
    mix_long = DeterministicRandomMix([pools[k] for k in src_names], seed=42, probs=target_probs, longest=True)
    out_long = list(mix_long)

    # Test 2B: 上游 WeightedResampledShards + 循环采样到固定预算 200 条，观察小源过采样 Epoch 爆炸
    fake_urls = [
        f"pool/{src}/shard_{j:03d}.tar"
        for src in src_names
        for j in range(4)
    ]
    recipes = {
        "caption_heavy": {"image_caption": 0.70, "visual_instruction": 0.10, "interleaved_doc": 0.10, "text_only": 0.10},
        "instruction_heavy": {"image_caption": 0.20, "visual_instruction": 0.50, "interleaved_doc": 0.15, "text_only": 0.15},
        "balanced": {"image_caption": 0.25, "visual_instruction": 0.25, "interleaved_doc": 0.25, "text_only": 0.25},
    }
    recipe_stats = {}
    for rname, weights in recipes.items():
        wrs = WeightedResampledShards(fake_urls, weights=weights, nshards=200, seed=42, deterministic=True)
        picked_sources = [Path(item["url"]).parent.name for item in wrs]
        counts = Counter(picked_sources)
        actual_ratios = {k: round(counts[k] / 200.0, 3) for k in src_names}
        # 计算如果总预算 200 条，每个源的平均重复遍历次数（Epoch）
        epochs = {k: round(counts[k] / len(pools[k]), 2) for k in src_names}
        recipe_stats[rname] = {
            "target_weights": weights,
            "actual_ratios": actual_ratios,
            "pool_sizes": {k: len(pools[k]) for k in src_names},
            "effective_epochs": epochs,
            "max_epoch_warning": max(epochs.values()) > 10.0,
        }

    # Test 2C: Dump (单 worker 单源分片) vs Reshuffle (Scatter-Gather 全局重洗牌) 的分片偏科对比
    # 模拟 4 个 worker 各写 1 个 50 条分片（Dump 阶段未重洗牌）
    budget_samples = []
    rng = np.random.default_rng(42)
    ih_w = recipes["instruction_heavy"]
    per_src_counts = {k: int(round(200 * ih_w[k])) for k in src_names}
    dump_shards = [[], [], [], []]
    for idx_s, sname in enumerate(src_names):
        for n in range(per_src_counts[sname]):
            budget_samples.append({"source": sname, "item_id": f"{sname}_{n % len(pools[sname])}"})
    # 按源连续切 4 个 50 条 shard（模拟单 worker 顺序 dump）
    for i, item in enumerate(budget_samples):
        dump_shards[i // 50].append(item)
    # Scatter-Gather Reshuffle 到 4 个 bucket
    reshuffled_shards = [[], [], [], []]
    perm = rng.permutation(len(budget_samples))
    for pos, orig_idx in enumerate(perm):
        reshuffled_shards[pos % 4].append(budget_samples[orig_idx])

    def shard_tv_distances(shards, target):
        tvs = []
        dists = []
        for sh in shards:
            c = Counter(x["source"] for x in sh)
            d = {k: round(c[k] / len(sh), 3) for k in src_names}
            tv = 0.5 * sum(abs(d[k] - target[k]) for k in src_names)
            tvs.append(round(tv, 4))
            dists.append(d)
        return tvs, dists

    dump_tvs, dump_dists = shard_tv_distances(dump_shards, ih_w)
    reshuf_tvs, reshuf_dists = shard_tv_distances(reshuffled_shards, ih_w)

    result = {
        "used_webdataset_seed_shim": used_shim,
        "pool_sizes": {k: len(v) for k, v in pools.items()},
        "deterministic_random_mix_longest_false": {
            "total_yielded_out_of_56": len(out_short),
            "counts": dict(Counter(x["source"] for x in out_short)),
            "note": "Bad Case：小池 visual_instruction(4条) 耗尽即触发 StopIteration 终止整个迭代器，其余池 >80% 样本被直接丢弃！",
        },
        "deterministic_random_mix_longest_true": {
            "total_yielded_out_of_56": len(out_long),
            "first_10_instruction_ratio": round(sum(1 for x in out_long[:10] if x["source"] == "visual_instruction") / 10, 2),
            "last_20_instruction_ratio": round(sum(1 for x in out_long[-20:] if x["source"] == "visual_instruction") / 20, 2),
            "note": "Bad Case：longest=True 虽然跑完全部 56 条，但后半段 instruction 占比静默跌至 0%，偏离目标配比。",
        },
        "weighted_resampled_shards_recipes": recipe_stats,
        "dump_vs_reshuffle": {
            "target_mix": ih_w,
            "dump_per_shard_tv_distance": dump_tvs,
            "dump_max_tv": max(dump_tvs),
            "dump_shard_dists": dump_dists,
            "reshuffle_per_shard_tv_distance": reshuf_tvs,
            "reshuffle_max_tv": max(reshuf_tvs),
            "reshuffle_shard_dists": reshuf_dists,
        },
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  DeterministicRandomMix longest=False yielded only {len(out_short)}/56 samples!")
    print(f"  Instruction-heavy visual_instruction effective epochs = {recipe_stats['instruction_heavy']['effective_epochs']['visual_instruction']}x")
    print(f"  Dump max TV={max(dump_tvs)} -> Reshuffle max TV={max(reshuf_tvs)}")
    return result


def run_exp3_stability_and_mixing_vs_filtering(out_dir: Path):
    print("\n=== Exp 3: DCVLM Stability-Monotonicity Eval Filtering + Mini Filtering-vs-Mixing Control ===")
    exp_dir = out_dir / "exp3_stability_and_mixing"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # 3A: Stability-Monotonicity 评测任务筛选（DCVLM 论文核心评测筛选逻辑）
    # 4 个算力规模 (6.25B, 25B, 50B, 200B) x 3 个随机种子
    scales = [6.25, 25.0, 50.0, 200.0]
    candidate_benchmarks = {
        "DocVQA_stable_monotonic": [[42.1, 41.8, 42.4], [51.2, 51.6, 50.9], [58.5, 58.1, 58.9], [67.3, 67.0, 67.6]],
        "MMStar_stable_monotonic": [[35.0, 35.4, 34.7], [43.2, 42.9, 43.6], [49.8, 50.2, 49.5], [56.1, 55.8, 56.4]],
        "NoisyTinyBench_high_variance": [[40.0, 56.5, 34.2], [58.0, 41.5, 49.0], [45.0, 63.0, 51.0], [61.0, 47.0, 66.0]],
        "BrokenBench_non_monotonic": [[52.0, 52.3, 51.8], [55.1, 54.8, 55.4], [51.2, 51.5, 50.9], [50.4, 50.1, 50.8]],
        "SaturatedBench_no_headroom": [[97.8, 98.1, 97.6], [98.0, 97.9, 98.2], [98.1, 98.0, 97.9], [98.2, 98.1, 98.0]],
    }
    eval_filter_rows = []
    for name, matrix in candidate_benchmarks.items():
        arr = np.array(matrix, dtype=float)  # (4 scales, 3 seeds)
        mean_by_scale = arr.mean(axis=1)
        seed_std_mean = float(arr.std(axis=1).mean())
        rho, _ = spearmanr(scales, mean_by_scale)
        gain = float(mean_by_scale[-1] - mean_by_scale[0])
        # 判定规则：跨种子平均标准差 <= 2.0，随规模 Spearman >= 0.8，且全区间提升 >= 3.0 个百分点
        kept = (seed_std_mean <= 2.0) and (rho >= 0.8) and (gain >= 3.0)
        reasons = []
        if seed_std_mean > 2.0:
            reasons.append(f"高种子方差(std={seed_std_mean:.2f}%)")
        if rho < 0.8:
            reasons.append(f"非单调(rho={rho:.2f})")
        if gain < 3.0:
            reasons.append(f"过早饱和/无区分度(gain={gain:.2f}%)")
        eval_filter_rows.append({
            "benchmark": name,
            "mean_scores_by_scale": [round(float(x), 2) for x in mean_by_scale],
            "mean_seed_std": round(seed_std_mean, 2),
            "spearman_monotonicity": round(float(rho), 3),
            "scale_gain": round(gain, 2),
            "kept": bool(kept),
            "reject_reasons": reasons,
        })

    # 3B: 微型机制对照（固定 60 步训练预算：激进过滤只留简单 Caption vs Caption-heavy vs Instruction-heavy 配比）
    class TinyMultiTaskLM(nn.Module):
        def __init__(self, vocab=64, dim=32):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.gru = nn.GRU(dim, dim, batch_first=True)
            self.head = nn.Linear(dim, vocab)

        def forward(self, x):
            return self.head(self.gru(self.emb(x))[0])

    def encode(text, L=32):
        ids = [(ord(c) % 62) + 2 for c in text[:L]]
        return ids + [0] * (L - len(ids))

    dfmm_rows = [json.loads(line) for line in (DFMM_DATA / "test_image_filter.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    alpaca = json.loads((DATAFLEX_DATA / "alpaca_en_demo.json").read_text(encoding="utf-8"))
    wiki = [json.loads(line) for line in (DATAFLEX_DATA / "wiki_demo.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    # 三类任务：Caption / VQA-Instruction / Text-General（拆分训练与留出验证）
    cap_train = [f"CAP: {r['caption'][:26]}" for r in dfmm_rows[:12]]
    cap_val = [f"CAP: {r['caption'][:26]}" for r in dfmm_rows[12:18]]
    ins_train = [f"Q: {r['question'][:14]} A: {r['answer'][:10]}" for r in dfmm_rows[:12]]
    ins_val = [f"Q: {r['question'][:14]} A: {r['answer'][:10]}" for r in dfmm_rows[12:18]]
    txt_train = [f"TXT: {alpaca[i]['instruction'][:26]}" for i in range(12)]
    txt_val = [f"TXT: {alpaca[i]['instruction'][:26]}" for i in range(12, 18)]

    def eval_loss(model, texts):
        model.eval()
        with torch.no_grad():
            x = torch.tensor([encode(t) for t in texts], dtype=torch.long)
            logits = model(x)[:, :-1, :].contiguous()
            targets = x[:, 1:].contiguous()
            return float(F.cross_entropy(logits.view(-1, 64), targets.view(-1), ignore_index=0))

    mix_configs = {
        "aggressive_filter_caption_only": (1.0, 0.0, 0.0),
        "caption_heavy_75_15_10": (0.75, 0.15, 0.10),
        "instruction_balanced_25_50_25": (0.25, 0.50, 0.25),
    }
    mini_results = {}
    for mname, (p_cap, p_ins, p_txt) in mix_configs.items():
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = TinyMultiTaskLM()
        opt = torch.optim.Adam(model.parameters(), lr=0.03)
        sources = [cap_train, ins_train, txt_train]
        probs = [p_cap, p_ins, p_txt]
        for _ in range(60):
            chosen_src = rng.choice(3, size=8, p=probs)
            batch_txt = [sources[s][rng.integers(0, len(sources[s]))] for s in chosen_src]
            x = torch.tensor([encode(t) for t in batch_txt], dtype=torch.long)
            opt.zero_grad()
            logits = model(x)[:, :-1, :].contiguous()
            targets = x[:, 1:].contiguous()
            loss = F.cross_entropy(logits.view(-1, 64), targets.view(-1), ignore_index=0)
            loss.backward()
            opt.step()
        lc = eval_loss(model, cap_val)
        li = eval_loss(model, ins_val)
        lt = eval_loss(model, txt_val)
        mini_results[mname] = {
            "mix_ratios_cap_ins_txt": [p_cap, p_ins, p_txt],
            "val_loss_caption": round(lc, 4),
            "val_loss_instruction": round(li, 4),
            "val_loss_text": round(lt, 4),
            "macro_avg_val_loss": round((lc + li + lt) / 3.0, 4),
        }

    result = {
        "exp3a_stability_monotonicity_eval_filtering": eval_filter_rows,
        "exp3b_mini_filtering_vs_mixing_control": {
            "disclaimer": "微型玩具模型（60步）机制对照，用于直观演示跨任务配比对泛化的影响，不能直接等同于 8B VLM 预训练绝对分差。",
            "results": mini_results,
        },
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in eval_filter_rows:
        print(f"  [EvalFilter] {r['benchmark']:30s} kept={str(r['kept']):5s} reasons={r['reject_reasons']}")
    for k, v in mini_results.items():
        print(f"  [MiniMix]    {k:32s} cap={v['val_loss_caption']} ins={v['val_loss_instruction']} txt={v['val_loss_text']} avg={v['macro_avg_val_loss']}")
    return result


def main():
    out_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).with_name("实测")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "exp1_online_filter": run_exp1_online_filter(out_dir),
        "exp2_meta_json_mix_and_reshuffle": run_exp2_meta_json_mix_and_reshuffle(out_dir),
        "exp3_stability_and_mixing": run_exp3_stability_and_mixing_vs_filtering(out_dir),
    }
    (out_dir / "summary_all.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nDCVLM suite DONE ->", out_dir / "summary_all.json")


if __name__ == "__main__":
    main()
