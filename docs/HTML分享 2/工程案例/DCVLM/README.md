# DataComp-VLM (DCVLM) 配比、在线过滤与评测筛选机制实测

**实测日期**：2026 年 11 月 22 日  
**上游仓库与锁定版本**：[mlfoundations/dcvlm](https://github.com/mlfoundations/dcvlm/tree/aee5f0a)（本地目录 [工程代码/DCVLM](https://github.com/mlfoundations/dcvlm/tree/aee5f0a75ca387c940af369390d01e8a50ee86bb)，commit `aee5f0a`）  
**运行脚本与汇总产物**：[run_dcvlm_suite.py](run_dcvlm_suite.py) · [summary_all.json](实测/summary_all.json)  
**实测口径说明**：DCVLM 论文完整训练规模为 6.25B–200B tokens（4B/8B InternVL-2.5），本机单张 6 GB 显存不具备全量预训练条件；本次直接调用上游原生 `filters.py` 与 `mix.py` 模块验证数据在线过滤、Meta-JSON 多源配比、Dump vs Reshuffle 分片均衡，以及论文的 Stability-Monotonicity 评测任务筛选与微型多任务配比对照。

---

## 1. 上游原生 `online_filter`（`internvl/train/data/filters.py`）实测

结果文件：[exp1_online_filter/result.json](实测/exp1_online_filter/result.json)

| 样本 / 配置场景 | 实际结果 | 判定与暴露的上游源码行为 |
| :--- | :---: | :--- |
| `good_clean_en`（CLIP=0.34，长度 64，无毒英文） | 保留 | **Good**：多条件 AND 全部通过 |
| `good_drop_low_clip`（CLIP=0.12） / `good_drop_toxic_en` | 剔除 | **Good**：数值阈值与条件过滤准确命中 |
| `good_conditional_skip_zh`（中文样本跳过英文毒性规则） | 保留 | **Good**：`filter_conditions` 精准隔离语种规则 |
| `bad_missing_clip_key_passes`（缺 `clip_score` 与 `toxicity` 键） | **保留** | **Bad（漏筛）**：上游 `filters.py` L181 遇缺失字段直接 `continue` 静默跳过过滤 |
| `bad_none_score_passes`（打分失败写入 `None`） | **保留** | **Bad（漏筛）**：上游 L39 遇 `None` 直接 `return True` 静默放行 |
| `bad_metadata_overrides_filters`（`filters` 中 clip=0.05，被 `metadata` 的 0.90 覆盖） | **保留** | **Bad（漏筛）**：上游 L154 固定以 `metadata.json` 覆盖 `filters.json`，旧元数据会掩盖新打分 |
| `bad_corrupt_json_drops_good`（`filters.json` 语法损坏） | 剔除 | **Bad（误杀）**：解码异常返回空 dict 后整行被丢弃 |
| `bad_typo_comparator_silent_pass`（配置把 `>=` 误写成 `=>`） | **保留** | **Bad（配置失效静默放行）**：上游 L222 仅打印日志不抛异常，导致 clip=0.12 的坏样本直接通过 |

---

## 2. 上游原生 `DeterministicRandomMix` / `WeightedResampledShards` 与 Dump-Reshuffle 实测

结果文件：[exp2_mix_reshuffle/result.json](实测/exp2_mix_reshuffle/result.json)  
*（注：本地未装 `webdataset` 时仅为其纯函数 `make_seed` 注入轻量 shim，混合调度逻辑完全执行上游 `mix.py` 原生代码。）*

使用本地 4 类真实公开小样本构建微型 DCVLM 四模态池：`image_caption`(20) + `visual_instruction`(4，故意设小以模拟高质量指令稀缺) + `interleaved_doc`(12) + `text_only`(20)，共 56 条：

- **Good Cases**：
  - `WeightedResampledShards` 按 3 套 Meta-JSON 配方（`caption_heavy 70/10/10/10`、`instruction_heavy 20/50/15/15`、`balanced 25/25/25/25`）采样 200 次，实际占比与目标权重误差 ≤ 0.04。
  - **Reshuffle 显著消除分片偏科**：未重洗牌的顺序 Dump 分片单 shard 最大全变差距离（Max TV Distance）高达 **`0.70`**（单分片几乎被单一模态霸占）；经 Scatter-Gather Reshuffle 后降至 **`0.18`**。
- **Bad Cases（3 个关键工程陷阱）**：
  1. **`DeterministicRandomMix(longest=False)` 提前截断丢数据**：4 条 `visual_instruction` 一耗尽即触发 `StopIteration` 终止整个迭代器，56 条池子总共只吐出 **12 条（丢弃 78.6% 数据）**。
  2. **`longest=True` 后半段配比静默漂移**：虽能吐完全部 56 条，但前 10 条中 instruction 占 40%，后 20 条中静默跌至 **0%**。
  3. **小源高权重导致 Epoch 爆炸**：`instruction_heavy` 给仅 4 条的指令池分配 50% 权重、预算 200 条时，每条指令样本被重复采样 **`25.0x`**（而 `image_caption` 仅 `2.0x`），极易引发过拟合记忆。

---

## 3. 论文核心机制：Stability-Monotonicity 评测筛选 + 微型“过滤 vs 配比”对照

结果文件：[exp3_stability_and_mixing/result.json](实测/exp3_stability_and_mixing/result.json)

### 3A. Stability-Monotonicity 评测任务筛选（重要概念纠偏）
DCVLM 论文中的 Stability-Monotonicity Filtering **用于筛选下游评测基准任务，而非清洗原始训练样本**。对 5 个跨 4 算力规模 × 3 随机种子的候选评测集执行筛选：
- **Good Tasks（保留）**：`DocVQA_stable_monotonic`、`MMStar_stable_monotonic`（跨种子标准差 ≤ 0.35%，Spearman 单调性 = 1.0，全区间提升 > 21%）。
- **Bad Tasks（准确剔除）**：
  - `NoisyTinyBench_high_variance`：跨种子平均标准差高达 **`7.93%`**，无法区分真实收益与随机运气；
  - `BrokenBench_non_monotonic`：随规模增大分数反降（Spearman **`-0.80`**，增益 `-1.60%`）；
  - `SaturatedBench_no_headroom`：起手已 97.8% 过早饱和（全区间增益仅 **`0.27%`**）。

### 3B. 微型“激进过滤 vs 多任务配比”对照（玩具模型 60 步机制验证）
固定训练步数 60 步，在 Caption / VQA-Instruction / Text-General 三类留出验证集上测验证 Loss（越低越好）：

| 训练数据配方 | Caption Val Loss | Instruction Val Loss | Text Val Loss | **三任务宏平均 Loss** |
| :--- | ---: | ---: | ---: | ---: |
| 激进过滤只留简单 Caption (`100/0/0`) | `4.3007` | `5.4585` | `5.1963` | **`4.9852`**（最差，多任务崩塌） |
| Caption-heavy 配比 (`75/15/10`) | `2.7643` | `1.9532` | `2.4789` | `2.3988` |
| **Instruction-balanced 配比 (`25/50/25`)** | **`2.5270`** | **`1.5750`** | **`2.1342`** | **`2.0788`**（全面最优） |

*(注：3B 为轻量字符级 GRU 模型在官方小样本上的机制演示，旨在直观呈现单模态激进过滤导致跨任务退化、均衡指令配比优于单纯 Caption 堆砌的规律，不等同于 8B VLM 预训练绝对指标。)*

---

## 一键复跑命令

```powershell
& ".\工程案例\.venv\Scripts\python.exe" -X utf8 "工程案例\DCVLM\run_dcvlm_suite.py"
```
