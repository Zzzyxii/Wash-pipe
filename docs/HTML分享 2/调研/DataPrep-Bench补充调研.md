# OpenDCAI DataPrep-Bench 补充调研

**调研日期**：2026 年 11 月 22 日  
**本地克隆路径**：[工程代码/DataPrep-Bench](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167)  
**锁定版本**：commit [`877a2a0`](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167)（2026 年主干最新提交，含 Data Construction、Data Selection 与 Data Quality Evaluation 三大模块）  
**一手来源**：
- 论文：[DataPrep-Bench: Benchmarking LLMs as Training Data Preparators](https://arxiv.org/abs/2607.20465)（Hao Liang, Qifeng Cai, Yibo Lin 等，北京大学 OpenDCAI 等机构）
- 官方仓库：[OpenDCAI/Data-Preparation-Bench](https://github.com/OpenDCAI/Data-Preparation-Bench)（README 另链接作者个人镜像 `haolpku/Data-Preparation-Bench`）
- 项目主页：[datapreparationbench.github.io](https://datapreparationbench.github.io/)
- 数据集：[lhpku20010120/Data-Prep-Bench](https://huggingface.co/datasets/lhpku20010120/Data-Prep-Bench)（MIT License，含评测集 `eval/` 等）
- 独立发布的 Agent Skill：[data-construction-skill](https://clawhub.ai/technomad-ds/data-construction-skill)（仓库内版本 `1.0.1`）

> **来源口径说明**：下文涉及的架构设计、算子/脚本逻辑、配置参数与选样汇总数字均核对自本地克隆源码（[README.md](../工程代码/DataPrep-Bench/README.md)、[Experiment.md](../工程代码/DataPrep-Bench/Experiment.md) 及核心 Python 文件）；论文核心结论与跨模型相关性指标注明来自论文原文（arXiv:2607.20465）；本次未在本地启动 GPU/vLLM 实跑微调与评测。

---

## 1. 在 OpenDCAI 全家桶中的定位（兼辨析同名 PrepBench）

项目初始清单中的“Prep-Bench”在名称上存在两个完全不同的开源项目：
- **清华大学数据库组 `PrepBench`**（[工程代码/Prep-Bench](https://github.com/TsinghuaDatabaseGroup/prepbench/tree/993a3139da932e144d588f7b775d092827fc89c8)，VLDB 2026）：面向“自然语言驱动 CSV 表格清洗/重构”的数据工程智能体评测，与大模型训练数据无关。
- **北京大学 OpenDCAI `DataPrep-Bench`**（本次克隆至 [工程代码/DataPrep-Bench](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167)）：**OpenDCAI 全家桶的下游锚定评测基准与工具集**，专门评测“LLM、Agent 和数据流水线把原始材料变成 SFT 训练数据”的真实效果。

从源码依赖可直接看出 OpenDCAI 全家桶三兄弟的职责闭环：

| 全家桶成员 | 核心职责 | 与另外两者的源码级耦合关系（基于源码核对） |
| --- | --- | --- |
| **DataFlow / DataFlow-MM** | **怎么造数据 / 洗数据**：算子化离线制备与清洗框架 | 被 `DataPrep-Bench` 直接调用：构造赛道用其 `KBCCompositeCleaningFlashOperator`、`Text2QAGenerator`、`Text2MultiHopQAGenerator`；选样赛道用其 `PerplexityScorer`、`DeitaQualityScorer`、`FineWebEduScorer`、`MetaScorer`。 |
| **DataFlex** | **训练期/离线怎么选数据与配比**：动态训练调度与选样算法库 | 被 `DataPrep-Bench` 的 `data-selection` 直接依赖（见 [data-selection/pyproject.toml](../工程代码/DataPrep-Bench/data-selection/pyproject.toml)），复用了 `offline_tsds_Selector`（多样性选样）和 `offline_near_Selector`（近邻相似度选样）。 |
| **DataPrep-Bench** | **怎么验数据好不好**：统一下游锚定基准（覆盖构造、选择、质量评估） | 用统一基座模型、统一微调协议（LLaMA-Factory）和六大领域下游基准（`Data-Agent-Evaluation`），以**真实训练后的下游模型得分**作为金标准，检验数据构造流水线、选样器和免训练质量指标的有效性。 |

---

## 2. 三大赛道与实际样本拆解

DataPrep-Bench 将训练数据准备拆为三个互补赛道，统一覆盖 **通用文本（General）、数学（Math）、科学（Science）、医学（Medical）、金融（Finance）、法律（Law）** 六个纯文本领域。

### 2.1 赛道一：Data Construction（长文档/书籍到 SFT 数据构造）

- **代码目录**：[md_to_qa/](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167/md_to_qa) 与 [data_construction_skill/](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167/data_construction_skill)
- **解决的问题**：给不同方法输入相同的原始 Markdown 书籍/长文档，要求它们输出可用于 SFT 的监督数据。仓库并列保留了 4 条对照实现（源码核对）：
  1. `md_to_qa/LLM/`：单次或批量直接把截断后的整本书喂给大模型（脚本内置 `claude-opus-4-6` / `gpt-5.2` / `gemini-3-pro-preview` 配置）生成 JSON 问答列表。
  2. `md_to_qa/Agent/`：只给通用 Agent 极简任务约束（[prompt.txt](../工程代码/DataPrep-Bench/md_to_qa/Agent/prompt.txt)），由其自主处理目录内 Markdown。
  3. `md_to_qa/DataFlow/`：用 DataFlow 算子搭建两条标准流水线——一是 `KBCChunkGenerator → KBCTextCleaner → Text2MultiHopQAGenerator`（[dataflow_kbcleaning_pipeline.py](../工程代码/DataPrep-Bench/md_to_qa/DataFlow/dataflow_kbcleaning_pipeline.py)），二是 `KBCCompositeCleaningFlashOperator → Text2QAGenerator → 1–5 分 LLM 打分 → 保留 ≥ 4 分`（[dataflow_skill_md_to_qa_pipeline.py](../工程代码/DataPrep-Bench/md_to_qa/DataFlow/dataflow_skill_md_to_qa_pipeline.py)）。
  4. `data_construction_skill/`（即论文主推基线 **Data-Construction-Skill**）：用规范化的 Agent Skill 驱动分批全覆盖构造。

- **样本长什么样？（取自官方规范 [reference.md](../工程代码/DataPrep-Bench/data_construction_skill/reference.md)）**  
  Data-Construction-Skill 明确反对生成“根据本节内容回答……”这类“阅读理解题”，而是将同一段知识编译为三种互补的 SFT 监督样本：

  | 样本类型 | 教模型什么 | 官方样例（以 `buffer overflow` 知识点为例） |
  | --- | --- | --- |
  | `concept_qa` | 原子化可复用知识（定义、规则、分类、机制） | **问**：What is a buffer overflow?<br>**答**：A buffer overflow is a condition in which a program writes more data into a memory buffer than the buffer can hold, causing adjacent memory to be overwritten. |
  | `process_qa` | 简短有据的推理路径（规则应用、因果链、例外处理） | **问**：Why should input length be checked before writing into a fixed-size buffer?<br>**推理**：1) 固定缓冲区容量有限 → 2) 超长写入会越界 → 3) 越界会覆写相邻内存导致溢出。<br>**答**：先检查输入长度以防止越界破坏相邻内存。 |
  | `case_application` | 不依赖外部知识的真实场景迁移 | **案例**：程序用 16 字节缓冲区存用户名，但未校验输入长度。<br>**问**：该设计有何风险及原因？<br>**分析**：16 字节上限 + 未校验超长输入 → 越界覆写相邻内存。<br>**答**：存在缓冲区溢出风险。 |

- **最值得借鉴的工程机制（源码核对，零模型依赖）**：
  - **逐块状态台账（`chunk_status.jsonl`）**：每个切分后的 chunk 必须且只能落到一个终态——`kept`（并记录三类样本条数）或 `skipped`（必须从 9 个固定枚举里选 `skip_reason`，如 `navigation`、`pedagogy`、`broken_ocr`、`duplicate_scope` 等，禁止随意编造理由）。
  - **规则质检脚本（[validate_qa_jsonl.py](../工程代码/DataPrep-Bench/data_construction_skill/scripts/validate_qa_jsonl.py)）**：纯正则/结构检查，自动捕获 5 类典型 bad case——占位问题（如 `这段内容的要点是什么`）、文档锚定泄露（`according to the passage` / `根据本节`）、引用编号提问（`section 3.2` / `chapter 4`）、元回答套话（`this section mainly discusses`）、空洞套路推理（`first identify the question` / `therefore the correct answer is`），并统计精确重复和归一化问题/答案重复。
  - **100% 覆盖率审计（[check_coverage.py](../工程代码/DataPrep-Bench/data_construction_skill/scripts/check_coverage.py)）**：交叉核对原始分块文件、状态台账与合并后的 QA 文件，只有同时满足 `unprocessed_chunks == 0`、`sample_without_status_preview` 为空、`sample_status_mismatch_preview` 为空时，任务才算完成。
- **论文结论（原文）**：在联合 Dolly-15k 微调评测下，`Data-Construction-Skill` 在 Llama-3.1-8B 金融领域将仅用 Dolly-15k 的基线绝对值提升近 **+20 分**，在知识密集提取领域与强 Agent 及 DataFlow 方案持平或占优。

### 2.2 赛道二：Data Selection（候选 SFT 池子集筛选）

- **代码目录**：[data-selection/](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167/data-selection)（独立子工程，需 Python 3.12）
- **统一架构（源码核对）**：
  - 将输入统一归一化为 `messages` 格式（原生兼容 Alpaca `instruction`/`output` 与 ShareGPT `conversations`）。
  - 所有选样器实现同一 `Selector` 协议（`select(samples) -> list[dict]`），支持通过 [runner.py](../工程代码/DataPrep-Bench/data-selection/src/data_selection/runner.py) 一次性评测多个预算 `k=[1000, 10000, 100000]`：对打分类选样器（`_score_based = True`），只按 `max(k)` 打分排序一次再截断，并支持 `scores_cache_path` 断点续跑。
- **内置 10 类选样策略**：
  - 无模型基线：`RandomSelector`、`SourceBalancedRandomSelector`、`LengthBasedSelector`
  - 复用 DataFlow 算子：`PerplexityBasedSelector`（low/high/mid 三档，KenLM）、`DeitaQualitySelector`（质量 × 复杂度）、`QualityScorerSelector`（FineWeb-Edu / PairQual）、`LLMAsSelector`（`MetaScorer` 多维 LLM 打分）
  - 复用 DataFlex 离线选择器：`EmbeddingSimilaritySelector`（NEAR 领域质心余弦相似度）、`DiversityKCenterSelector`（TSDS 核密度 + FAISS 多样性选样）
  - 组合器：`CompositeSelector`（串联多级选样器）
- **关键实证发现（核对自 [Experiment.md](../工程代码/DataPrep-Bench/Experiment.md) 与 [selection_overview.png](../工程代码/DataPrep-Bench/assets/selection_overview.png)）**：  
  在 Qwen2.5-7B 上跨越 6 个领域与 `1k / 10k / 100k` 预算的综合平均分排名如下：
  1. `diversity_kcenter`（TSDS）：**57.4**
  2. `source_balanced_random`（按来源均衡随机）：**57.2**
  3. `random`（均匀随机基线）：**57.1**
  4. `quality_scorer`（FineWeb-Edu / PairQual）：56.3
  5. `embedding_similarity-new`（NEAR）：56.2
  6. `perplexity_based`（低困惑度）：56.2
  7. `perplexity_based_high`：55.9
  8. `perplexity_based_mid`：55.7
  9. `deita_quality`：55.6
  10. `length_based`：55.4

  **启示**：在 10 种主流策略中，**只有多样性选样（TSDS）和按来源均衡采样平均胜过纯随机**；绝大多数单维启发式或通用质量打分器（长度、困惑度、DEITA、FineWeb-Edu）平均分反而低于随机基线。例如在科学领域 `length_based` 10k 表现很强（46.10），但在金融 1k（48.28 vs random 58.02）和法律 1k（52.06 vs random 72.38）严重滑坡。这印证了**不能把单一启发式指标当作跨领域普适门槛**。

### 2.3 赛道三：Data Quality Evaluation 与 DAS（训练前数据质量预测）

- **代码目录**：[src/distflow/](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167/src/distflow)（核心包名为 `distflow`）
- **解决的问题**：如何**在不真正花算力微调模型之前**，预测一个候选数据集能给目标领域带来多大训练收益？
- **评测方式（源码核对 [benchmark.py](../工程代码/DataPrep-Bench/src/distflow/benchmark.py)）**：  
  `DataQualityEvaluatorBenchmark` 在同一批候选数据集池（6 领域共 16 个公开数据集，各采样 20k 条分别微调 Qwen2.5-7B、Llama-3.1-8B、Mistral-7B-v0.3 得到真实下游准确率）上，计算待测质量指标输出分数与真实下游准确率之间的 **Pearson / Spearman 相关系数**和线性拟合。
- **官方主推基线 —— DAS（Distributional Alignment Score）**：
  - 实现位于 [src/distflow/metrics/dsa.py](../工程代码/DataPrep-Bench/src/distflow/metrics/dsa.py) 与 [src/distflow/mmd.py](../工程代码/DataPrep-Bench/src/distflow/mmd.py)。
  - **计算逻辑**：无需微调，直接取 5,000 条候选样本和 5,000 条目标领域参考集（Domain Proxy），用 `Qwen/Qwen3-Embedding-8B`（4096 维，右截断 40,960 tokens）提取嵌入向量，用 RBF 核（$\sigma = 1.0$）计算有偏最大均值差异（MMD），再取负号作为对齐分：
    $$\text{DAS}(S_{\text{cand}}, S_{\text{proxy}}) = -\,\text{MMD}_{\text{biased}}(S_{\text{cand}}, S_{\text{proxy}})$$
    分数越高（MMD 越小），说明候选集在语义表示空间上越贴近目标领域高质量分布。
  - **工程细节**：`distflow` 支持 OpenAI/vLLM 异步高并发嵌入（默认 1024 并发）、`SentenceTransformers` 本地嵌入、Redis 缓存，以及失败样本比例熔断（`max_fail_ratio=0.02`）。
  - **官方参考集配置**：Math 用 `ODA-Math-460k`，General 用 `Infinity-Instruct`，Medical 用 `ReasonMed`，Science 用 `Logics-STEM`，Finance 用 `Fin-o1 (FinCoT)`，Law 用 `DISC-Law-SFT`。
  - **论文结论（原文）**：DAS 在 6 个领域中的 4 个取得跨模型相关性第一，是唯一在 Math、Science、Medical 三个领域同时突破 Pearson $r > 0.70$ 的质量指标，优于传统的质量打分、多样性与启发式指标。

---

## 3. 统一微调与下游评测协议

| 维度 | 配置细节（核对自 [README.md](../工程代码/DataPrep-Bench/README.md)、[Experiment.md](../工程代码/DataPrep-Bench/Experiment.md) 与 [Data-Agent-Evaluation/README_zh.md](../工程代码/DataPrep-Bench/Data-Agent-Evaluation/README_zh.md)） |
| --- | --- |
| **微调框架** | LLaMA-Factory + DeepSpeed ZeRO-3；lr=`5e-6`，cosine 衰减，warmup `0.1`，3 epochs，bf16 |
| **基座模型** | 构造赛道：`Qwen2.5-7B`、`Llama-3.1-8B`；选样赛道：`Qwen2.5-7B`；质量评估赛道：加测 `Mistral-7B-v0.3` |
| **防坍塌混训策略** | 构造赛道将生成的领域数据（主设定上限 20,000 条，超出随机下采样）与 **Dolly-15k** 联合微调，避免垂域数据把通用指令跟随能力训坏 |
| **评测框架** | [Data-Agent-Evaluation/](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167/Data-Agent-Evaluation) 统一脚本 `run_all_bench.sh`：General 用 `lm-evaluation-harness`（MMLU-Redux）；Math 用 `Qwen2.5-Math`（GSM8K/AMC23/AIME24/MATH 等 7 项）；Science 用 `lm-open-science-evaluation`（MMLU-Pro/GPQA/SuperGPQA/ChemBench/SciBench 等）；Finance/Medical/Law 用自研 `simple-evaluation`（vLLM 推理 + LLM-as-a-Judge 校准） |
| **评测数据与子模块** | `Data-Agent-Evaluation/` 下三个外部评测框架以 git submodule 登记（克隆时默认空目录，需按需 `git submodule update --init`）；垂域评测集 `business.jsonl` / `law.jsonl` / `medicine.jsonl` 托管于 HF `lhpku20010120/Data-Prep-Bench/eval` |

---

## 4. 复现条件、能力边界与对本多模态项目的启发

### 4.1 复现条件与边界

1. **模态限制（最关键边界）**：DataPrep-Bench 当前全部代码、参考集与评测基准均为**纯文本**，不支持图像、图表、视频或音频输入，不能直接替代多模态数据清洗或 VLM 评测。
2. **算力与环境门槛**：
   - 仅运行 `data_construction_skill/scripts/` 下的分块、去重、规则校验与覆盖率审计脚本：**纯 Python 标准库，CPU 零依赖即可直接运行**。
   - 运行 `data-selection` 轻选样器（Random / SourceBalanced / Length）：Python 3.12 + `uv sync` 可本地跑；运行 NEAR / TSDS / DEITA / QualityScorer 需安装 `dataflex`、`open-dataflow`、`faiss-cpu` 及 GPU 嵌入模型。
   - 运行 `distflow` DAS 指标或下游训练评测：官方配置需 GPU + `vllm`（部署 `Qwen3-Embedding-8B` 或被测 7B/8B 模型）+ DeepSpeed ZeRO-3；另外 `accuracy/` 汇总表未随仓库提交，运行 `examples/run_benchmark.py` 时需从 `Experiment.md` 填入或自行提供下游准确率。

### 4.2 可直接迁移到我们多模态后训练流水线的 4 项设计

1. **把 `Data-Construction-Skill` 的台账与审计脚本迁移到图文/文档合成**：保留 `kept` / `skipped` + 固定枚举 `skip_reason` 的逐项状态台账，以及类似 `validate_qa_jsonl.py` 和 `check_coverage.py` 的自动化体检脚本（拦截“根据上图所示但缺图”“占位模板问句”“元描述回答”和漏处理样本）。
2. **用“三层监督形态”设计图文/文档问答**：不仅做单步事实问（`concept_qa`），对有图表计算、多步逻辑或流程规范的图文素材，显式拆出有据推理（`process_qa`）与场景应用（`case_application`），同时严禁编造素材里不存在的外部前提。
3. **警惕单维静态筛选，优先保证来源均衡与多样性**：DataPrep-Bench 在 6 大领域的对照结果证明，按长度、困惑度或单一质量分粗暴过滤极易不如随机采样；进入规模化选样时，优先考虑按来源分层配比（`SourceBalancedRandom`）与多样性覆盖（如 TSDS/聚类选样）。
4. **用“分布对齐（DAS）”和“混入通用数据（Dolly-15k）”指导第二阶段实验设计**：在多模态场景下，可借鉴 DAS 的思路，用多模态编码器（如 CLIP / SigLIP / Qwen2.5-VL embedding）计算合成图文集与目标评测代理集的分布距离作低成本预筛；进入真正 SFT 验证时，借鉴其“垂域数据 + 通用指令集联合微调”的协议，防止模型专项刷分却把通用能力训退化。
