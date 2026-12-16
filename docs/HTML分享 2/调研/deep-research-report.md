# 多模态后训练数据合成、清洗与筛选链路深度调研

## 研究口径、名称核验与结论摘要

本报告以“**把图像、文档、视频等原始素材变成可直接进入多模态后训练的监督样本**”为主线，重点覆盖四类动作：原始素材解析与结构化、合成问答/描述/推理轨迹、质量清洗与去重、训练前或训练中的筛选/重加权。检索优先采用项目论文、官方技术报告、官方 GitHub、官方文档和官方数据集页面；截至 **2026-11-20**，三个指定名称的实际定位需要先做边界澄清。citeturn942785view0turn942785view1turn942785view2

**DataFlow** 在当前公开生态里有两个容易混淆的层次：`OpenDCAI/DataFlow` 是通用的数据准备系统，而 `OpenDCAI/DataFlow-MM` 是其面向图像、视频、音频等模态的扩展；后者明确以“为 Multimodal Large Language Models 准备数据”为目标，并把规则、深度模型、LLM/VLM/API 统一封装为 operator，再组成 pipeline。因此本文涉及多模态时，除非另有说明，“DataFlow”主要指 **DataFlow-MM + DataFlow 的通用 operator/pipeline 机制**。citeturn942785view0turn523596search4

**DataFlex** 并不是“原始数据清洗器”。它位于数据已经变成训练样本之后，负责训练过程中的 **data selection、data mixture、data reweighting**；官方自己也把 DataFlow 定位为 upstream、DataFlex 定位为 downstream，两者通过标准训练数据格式衔接、没有代码依赖。其最新公开仓库称论文已被 NeurIPS 2026 Evaluation & Dataset Track 接收；v1.1.0 release 进一步加入了 multimodal data selection。换言之，它属于“筛选链路”，但属于**训练期动态筛选**，而非原始图像/视频清洗。citeturn942785view1turn368655search2

**Prep-Bench** 也不是多模态后训练数据生成系统。官方定义是一个 **自然语言驱动的表格数据准备 benchmark**：输入为自然语言请求与 CSV，agent 生成正确的输出表，再与 ground truth 比较；v0.1.0 公布 306 个 case、829 个输入表，支持 clarified、interactive、workflow 三种模式。它与本题最有价值的关联是：为“数据准备链路如何设计可复现测试用例、ground truth、交互澄清和 workflow 执行验证”提供了成熟范式，但不能把它的实验结果直接当作多模态清洗性能证据。citeturn942785view2turn688090view0

综合公开资料，最值得复用的不是某一个完整框架，而是一个较稳定的**分层模式**：先做确定性解析、格式检查、哈希/语义去重与低成本质量过滤，再用较强 VLM/LLM 做语义判断、补充标注或样本合成，随后通过可验证答案、规则或多次 rollout 做二次筛选，最终在训练阶段再根据目标任务使用 difficulty、loss、gradient similarity 或 domain mixture 做动态选样。这一模式同时出现在 DataFlow-MM、NeMo Curator、MMVistaReason、LLaVA 系列与 DataFlex 中。citeturn440403search1turn507397search1turn942785view4turn499563search0

## 公开链路总览

| 链路 | 来源与发布时间/状态 | 主要模态 | 目标训练任务 | 覆盖环节 | 公开材料与证据边界 |
|---|---|---|---|---|---|
| **DataFlow / DataFlow-MM** | OpenDCAI；DataFlow 2025 年公开，技术报告 2025-12，DataFlow-MM 为多模态扩展 | 文本、图像、视频、音频 | SFT、RL、RAG、VQA、图像生成/编辑等 | 解析、生成、清洗、结构化、评估、pipeline 编排 | 官方仓库、文档、Demo 数据均公开；多模态实例包括 ContextVQA、图像编辑、图像生成。citeturn368655search1turn942785view0turn440403search1 |
| **DataFlex** | OpenDCAI；NeurIPS 2026 Evaluation & Dataset Track；v1.1.0 | 训练样本；v1.1.0 扩展到 multimodal selection | SFT/预训练中的动态选样、混合、重加权 | 训练期 selection、mixture、reweighting | 代码、配置、文档齐全；不是原始素材清洗器。citeturn368655search2turn499563search0 |
| **Prep-Bench** | 清华数据库组；VLDB 2026；release v0.1.0 | CSV/表格 | 数据准备 agent 评测 | NL 请求澄清、代码生成、workflow、结果评测 | 306 case、GT、user simulator、workflow executor、smoke test 全公开；非多模态后训练链路。citeturn942785view2turn688090view0 |
| **NVIDIA NeMo Curator** | NVIDIA；当前文档 26.09 / v1.4.0 | 文本、图像、视频、音频 | 预训练与后训练数据集准备 | 加载、embedding、质量打分、NSFW、去重、视频切分、运动过滤、SDG | 官方代码与 tutorials 完整，图像和视频链路尤其适合作为清洗工程基线。citeturn942785view3turn507397search3 |
| **LLaVA** | UW–Madison / Microsoft 等；NeurIPS 2023 | 图像+文本 | 多模态 instruction tuning | 图像元信息转文本表示、GPT-4 合成 conversation/detail/reasoning、训练格式化 | 论文、提示词、150K/158K 数据公开；是经典“弱视觉输入→强文本教师合成 instruction”范式。citeturn487290academia8turn487290search0 |
| **LLaVA-Med** | Microsoft / LLaVA 团队；2023 | 生物医学图像、figure caption/context | 医学视觉对话 SFT | caption/context 提取→GPT-4 few-shot 合成多轮 QA→postprocess | generation/postprocess 源码和 few-shot prompt 公开，适合源码级复现。citeturn942785view5turn150955view7 |
| **MMVistaReason** | 2026 arXiv + 官方仓库 | 多源图像/VQA | 多模态 reasoning SFT + RL | 多级去重、视觉质量过滤、MLLM 清洗、答案标准化、难度筛选、teacher cascade、RL frontier selection | 清洗与构造目录公开；README 披露 528K SFT、63K RL 数据及具体 teacher cascade。citeturn942785view4 |
| **DataClaw0** | 2026 arXiv v2 / 项目页 | 长视频、GUI trace、embodied trajectory、editing sequence | GUI、视频生成、时空 VQA 等后训练 | factual anchor 抽取、intent-conditioned semantic synthesis、结构化监督生成 | 方法和定性 case 已公开，但官方明确写明代码、权重、数据集、DataClaw-val 尚待论文接收后发布，因此暂不具备工程级复现条件。citeturn671747search0turn671747search4 |
| **Oasis** | ICCV 2025 | 图像 | multimodal instruction tuning | 单图→MLLM 自回归产生候选 instruction→LLM 分类→LLM 质量控制→答案生成 | 论文公开完整三阶段方法；适合研究“减少手工 prompt 设计”的 instruction synthesis。citeturn695012search8 |
| **MMInstruct** | 2024 | 图像 | VLM SFT | GPT-4V/GPT-3.5 生成 + manual correction；覆盖 judgement、MCQ、长/短 VQA | 论文披露 973K instructions、24 domains 和人工修正；可作为“模型生成+人工纠错”的半自动范式。citeturn695012academia9 |

从工程成熟度看，**DataFlow-MM 与 NeMo Curator** 最适合搭建真实生产 pipeline：前者偏“生成和算子编排”，后者偏“大规模筛选、质量分与去重”。**LLaVA/LLaVA-Med** 更适合作为 instruction synthesis 的可复现历史基线；**MMVistaReason** 则代表了 2026 年更接近 reasoning 后训练的“清洗→难度筛选→teacher trajectory→RL frontier”完整闭环。citeturn440403search1turn507397search0turn942785view4

## 代表性实现拆解

### DataFlow / DataFlow-MM：从原图到结构化 Context-VQA

DataFlow 的核心抽象是 `operator` 与 `pipeline`。官方框架文档将 operator 定义为规则、深度学习模型或 LLM 驱动的基本处理单元，pipeline 则通过串行或并行连接这些单元来完成生成、清洗、验证等整条数据流程；字段名由 `run()` 参数映射，因此同一个算子可适配 `question`、`instruction`、`human` 等不同数据 schema。citeturn523596search4

DataFlow-MM 的 **ContextVQA** 是与本题最匹配的官方样例之一。原始输入是一张图像路径，可附带一条 conversation prompt；pipeline 首先由 `PromptedVQAGenerator` 调用 VLM，根据图像生成“Wikipedia-style article + QA pairs”的非结构化文本，然后由 `WikiQARefiner` 去掉 Markdown/多余空白并把结果解析成 `{context, qas}`。最终记录保留原图，并附带一段 context 以及若干 `question/answer` 对，可直接继续转成 SFT 或 knowledge-VQA 数据格式。citeturn440403search1turn440403search2

官方本地示例明确使用 `Qwen/Qwen2.5-VL-3B-Instruct`，参数为 `temperature=0.7`、`top_p=0.9`、`max_tokens=512`；API 示例则展示了一个 OpenAI-compatible endpoint 与 `gpt-5-nano-2025-08-07`。因此，这条链路中“生成质量”高度依赖所选 VLM、prompt 与 sampling 参数，官方样例输出只能视为**示例行为**，不能视为固定 deterministic ground truth。citeturn440403search1turn440403search2

沿一条样本看，官方输入示例为 `person.png` 加一条“写一篇与图片相关但不要直接提图片的 Wikipedia article，再生成 QA”的请求；官方展示的输出包含关于 *Nightmare Alley* 的文章与问题“What genre does this film belong to?”，答案为“Psychological thriller”。这个例子证明了算子链可以把单图转成“视觉线索 + 外部知识风格 context + QA”格式，但同时暴露出一个重要风险：如果 VLM 从视觉内容推断出了错误实体，后面的 `WikiQARefiner` 只负责结构化，不会自动校验事实真实性。换言之，**生成与格式清洗已公开，事实验证并未在该样例链路中体现**。citeturn440403search1

值得复用的部分是：把“生成”和“解析/结构化”拆开；每个阶段写入独立字段，如 `vqa` 与 `context_vqa`；通过 `FileStorage` 保存中间结果以便断点续跑；把 VLM backend 与 operator 解耦。需要补强的部分是：在生成器和 refiner 之间插入**图文一致性/事实检查/答案可验证性**算子。citeturn440403search1turn523596search4

### DataFlex：训练期间的动态样本选择，而不是上游清洗

DataFlex 的数据输入已经是训练样本。官方 README 将其分成三类：`dynamic_select`、`dynamic_mix`、`dynamic_weight`。以 dynamic selection 为例，先做若干 warmup step；到达更新点后暂停训练，selector 根据当前模型状态重新选择训练样本，然后重建 dataloader；这一过程每隔 `update_step` 重复。citeturn499563search0

最直接的低成本筛选器是 **Loss Selector**：先计算每个样本的训练 loss，再按分位数切成 low/medium/high 三档，通过 `focus` 与 `focus_weight` 提高某一档样本的采样概率。官方例子中 `quantiles=[0.33,0.66]`、`focus="medium"`、`focus_weight=5.0`。这种策略适用于“已清洗但质量/难度分布不均”的训练集，而不适用于判断图像是否损坏或问答是否事实错误。citeturn499563search3

更强的 **NICE selector** 则使用梯度相似性：训练样本计算 SFT loss gradient，validation/reward 数据通过 Monte Carlo rollout、reward model 得到 policy gradient；两侧梯度经过 TRAK 随机投影后对齐并归一化，再按与 validation 样本的平均相似度排序，选择 top-k。官方配置公开 `proj_dim=4096`、`mc_samples=4`，并支持本地 vLLM reward backend 或 OpenAI-compatible API。citeturn499563search2

因此，一条样本在 DataFlex 中的生命周期不是“原图→问答”，而是“已格式化训练样本→计算 loss/gradient/embedding→得到 score/weight→被选中、降权或本轮不采样”。它特别适合接在 DataFlow-MM、LLaVA、MMVistaReason 产出的数据后面。DataFlex 官方也明确写明 DataFlow 可以把 raw file 处理成清洗、增强、格式化后的 JSON，再直接喂给 DataFlex。citeturn942785view1turn499563search0

官方仓库还给出了 DoReMi 的三阶段 workflow：先训练 reference model，再用 proxy model 动态优化 domain weights，最后按优化得到的权重训练 final model。这个设计值得复用到多模态数据域混合，例如 OCR、图表、自然图像、文档截图、视频问答等不同域，但目前公开结果主要围绕 Open-Hermes、SlimPajama 与 MMLU；不能把其收益直接外推成“多模态上一定提升”。citeturn368655search3turn499563search0

### Prep-Bench：最值得借鉴的是“数据链路测试框架”

Prep-Bench 的一个 case 是“自然语言 query + 输入 CSV → agent 处理 → `result/output_*.csv`”。`clarified` 模式直接给澄清后的 query；`interactive` 允许 agent 调 user simulator；`workflow` 则再要求生成 workflow JSON 并由 workflow executor 执行。三种模式最终都只根据 `result/output_*.csv` 与 ground truth 对比评分。citeturn688090view0

对多模态数据工程来说，真正可复用的是这个**评测契约**：每个 pipeline case 有固定 workspace；输入、配置、中间文件、最终结果路径分离；最终输出存在可自动比较的 GT；交互澄清与 pipeline execution 也可被单独测试。官方仓库为 `case_001/002/003` 指定为 smoke test，还提供 `scripts/validate_dataset.py`，其官方预期摘要为 `cases=306 input_tables=829 gt_cases=306 solution_cases=306 errors=0`。citeturn688090view0turn688090view1

如果把这一思想迁移到多模态链路，可以为“损坏图像”“重复图像”“低美学图”“图文不一致”“问答不可验证”“答案格式非法”“边界阈值”等各建一个 fixture，并固定预期 `keep/drop/review`、结构化字段以及错误码。这比只看最终 benchmark 分数更适合数据工程回归测试。该迁移是本文基于 Prep-Bench 机制做出的工程推论，而不是 Prep-Bench 作者对多模态任务做出的实验结论。citeturn942785view2turn688090view0

### NeMo Curator：清洗、打分与去重的工程基线

NeMo Curator 的图像 beginner pipeline 是目前公开资料里最清晰的“原始图像→过滤后训练素材”范例之一：`FilePartitioningStage` 对 WebDataset tar 切分，`ImageReaderStage` 解码图像，`ImageEmbeddingStage` 生成 CLIP embedding，`ImageAestheticFilterStage` 计算 aesthetic score 并过滤低分图，`ImageNSFWFilterStage` 去掉 NSFW，再由 `ImageWriterStage` 写回 tar 与 metadata。官方当前 26.09/v1.4.0 教程里，美学阈值与 NSFW 阈值都示例为 `0.5`。citeturn507397search0turn507397search3

此处的 keep/drop 逻辑是明确可测试的：aesthetic score `< 0.5` 被过滤，而 NSFW score `>= 0.5` 被过滤。输出 parquet 会保留 `aesthetic_score` 和 `nsfw_score`，因此后续实测可以直接比较 score、是否写入输出 shard、以及边界阈值行为。citeturn507397search2

语义去重另有完整 workflow。官方首先用 CLIP ViT-L/14 生成 768 维 embedding，再运行 `SemanticDeduplicationWorkflow`，示例参数为 `n_clusters=100`、`eps=0.01`，得到需要删除的 ID；最后 `ImageDuplicatesRemovalStage` 根据 removal parquet 删除重复图。官方还给出统计脚本，可以计算被标记删除的 image ID 数量与去重前后数据规模。citeturn507397search1

NeMo Curator 的优势在于**数据清洗的 score 和中间 artifact 都显式可观测**，这比“VLM 一步判断好/坏”更适合作为生产基线。局限也很清楚：aesthetic/NSFW/CLIP similarity 只能覆盖视觉质量与相似度，并不能判断“图像与 instruction 的逻辑一致性”或“QA 是否可由图像推出”；这些仍需要 VLM/规则/答案验证层。citeturn507397search0turn507397search1

视频侧的官方能力包括 scene detection、clip extraction、motion filtering、aesthetic filtering、embedding 和 semantic dedup；官方仓库的 `tutorials/video/getting-started/video_split_clip_example.py` 明确引用 `MotionFilterStage`、`MotionVectorDecodeStage` 和 `ClipAestheticFilterStage`。因此视频原始流最可复用的第一层不是直接做 QA，而是**先切 clip，再根据运动量、质量和重复度减熵**。citeturn695012search5turn507397search6

### LLaVA / LLaVA-Med：从视觉元数据合成 instruction

LLaVA 是最早且最容易解释的合成范式之一。原始图像先由 captions 与 bounding boxes 转成文本形式的视觉描述，再交给仅文本 GPT-4；作者使用少量人工 few-shot seed，生成三类数据：conversation、detailed description、complex reasoning，最终得到约 158K visual instruction samples，其中 58K conversation、23K detail、77K complex reasoning。citeturn487290academia8turn487290search9

LLaVA 官方仓库仍公开三类 GPT-4 prompt，目录组织为 `system_message.txt`、few-shot 输入与 few-shot reference output；官方数据页列出 `conversation_58k.json`、`detail_23k.json`、`complex_reasoning_77k.json`。这使它非常适合作为“同一图像元信息→不同 instruction 类型”的对照基线。citeturn487290search0

LLaVA-Med 把这种思路迁移到医学论文图片。源码 `llava/instruct/instruct_generate.py` 接收 `fig_caption` 与可选 `in_text_mention`，system prompt 明确要求生成 2–3 轮与视觉内容有关的 QA，同时禁止直接暴露 caption/context 来源、避免诊断性医学建议。few-shot examples 被插入消息列表后，再请求模型生成对话。默认脚本参数为 `batch_size=3`、`max_size=60000`。citeturn150955view7

这一案例的价值在于：**原始图像不一定直接喂给 teacher**。当图像已伴随高质量 caption、OCR、layout、metadata 或文档上下文时，可以把这些“可验证的中间结构”作为 teacher 输入，再要求 teacher 产生 instruction/response。这会显著降低视觉模型调用成本，但代价是合成样本只能覆盖中间结构里已经捕获的信息。citeturn150955view7turn487290search9

### MMVistaReason 与 DataClaw0：从“清洗”进一步走向难度和任务目标对齐

MMVistaReason 的清洗阶段明确包含 image hash、perceptual hash、semantic similarity 三层去重；同时过滤 corrupted、blank、blurry、low-resolution、极端长宽比图像，再做 language standardization、irrelevant-content removal、answerability filtering、instruction refinement、answer extraction/canonicalization 以及 domain/task/source metadata annotation。citeturn942785view4

清洗后不是全部进入 SFT。官方流程让 `Qwen3.5-4B-Instruct` 每题生成 4 次；只要任一次做对，就视为“对后续 distillation cascade 太容易”而移除，四次全错才进入更强 teacher cascade。保留样本依次交给 `Qwen3.5-9B`、`27B`、`122B-A10B`，样本归到第一个能正确解答它的 teacher；最终公开的三个 SFT 子集分别约 355K、124K、49K，合并为 527,809 条。citeturn942785view4

所有入选 trajectory 还必须满足答案正确以及 `<think>...</think><answer>...</answer>` 结构有效；多个候选存在时，用 length-normalized final-answer likelihood 做 Answer-Likelihood Best-of-N。随后 RL 数据又根据 post-SFT rollout pass rate 选择每个模型 scale 的“frontier data”，重点训练“可学但尚未掌握”的中间难度样本。citeturn368655search5turn942785view4

这里最值得复用的不是具体 Qwen 型号，而是四级筛选原则：**素材质量 → 可回答性 → 对模型是否过易 → 轨迹是否正确且格式有效**。这比单纯依赖一个 scalar quality score 更贴近 reasoning post-training 的真实需求。官方也报告了 4B/9B 模型在 15 个 multimodal benchmarks 上的结果，但这些是该特定数据配方、模型族和训练设置下的实验结果，不能直接推广为“difficulty filtering 普遍提高所有 MLLM”。citeturn942785view4

DataClaw0 则把“最终任务目标”进一步前置。它从长视频、GUI trace、embodied trajectory、editing sequence 等高熵流中先提取 **deterministic factual anchors**，再结合 domain-specific intent 做 top-down semantic synthesis，生成 schema-aligned、evidence-grounded supervision；论文还以 GUI navigation、action video generation 和 spatio-temporal VQA 的下游 SFT 来验证数据价值。citeturn671747academia5turn671747search1

不过截至本报告日期，DataClaw0 官方仓库仍明确标注 code、weights、dataset 与 DataClaw-val “upon paper acceptance” 才发布，因此它目前只能作为**方法设计参考**，不能进入后文“官方工程样例可复现实测”清单。citeturn671747search0

## 公开代码与官方样例对照表

下表只收录有公开工程代码或官方可执行示例的案例；任何官方没有给出的模型、阈值或输出均明确标记为“未公开”，不进行推测。

| 案例 / 算子链 | 官方样例出处与实现路径 | 输入与配置 | 对照基准 | 后续实测观察点 |
|---|---|---|---|---|
| **DataFlow-MM ContextVQA，本地版** | 官方文档；初始化后入口 `api_pipelines/image_contextvqa.py` / 文档完整 `ContextVQAPipeline`；核心 `PromptedVQAGenerator` + `WikiQARefiner`。citeturn440403search2 | `./example_data/image_contextvqa/sample_data.json`，示例图 `person.png`；`Qwen/Qwen2.5-VL-3B-Instruct`，TP=1，temperature=0.7，top_p=0.9，max_tokens=512。citeturn440403search2 | **官方实际示例输出**：最终有 `context_vqa.context` 与 `context_vqa.qas[]`；文档展示电影类型问答。citeturn440403search2 | 比较 `vqa` 原始文本、refiner 后 JSON 是否可解析、`context` 是否为空、`qas` 数量、question/answer 字段、事实是否与图像匹配；重点加入 hallucination bad case。 |
| **DataFlow-MM ContextVQA，API 版** | 官方文档，`image_contextvqa.py`。citeturn440403search1 | 示例 OpenAI-compatible API；文档展示 `gpt-5-nano-2025-08-07`；`max_workers=10`、timeout=1800。citeturn440403search1 | **官方实际示例输出**，但生成内容非确定性。citeturn440403search1 | 固定输入后比较 schema 稳定性、QA 数量、空响应、API timeout、Markdown 清洗、不同模型输出漂移。 |
| **DataFlow-MM Image Editing API** | `dataflow/statics/api_pipelines/image_editing_api_pipeline.py`；`PromptedImageEditGenerator`。citeturn523596search1 | 官方输入有“Change the guitar to a piano.”；默认示例 `api_format=gemini`、`model_name=gemini-3-pro-image-preview`、batch=4。citeturn523596search1 | **官方实际示例行为**：新增 `output_image` 路径；示例为 `./cache_local/image_edit_api/sample_0/...png`。citeturn523596search1 | 比较输出路径、文件存在性、编辑指令满足度、未编辑区域保持度、多图输入和多轮编辑是否按模型能力工作；官方未给像素级 GT。 |
| **DataFlow-MM Demo Image 数据** | Hugging Face `OpenDCAI/dataflow-demo-image`。citeturn150955view1 | 官方数据页显示 test split 3 rows、约 16.9 MB。citeturn150955view1 | **仅输入样例**；dataset viewer 当前报告 PIL image post-processing error。citeturn150955view1 | 应首先验证下载后的文件能否由本地 PIL/解码器打开；把“官方 viewer 解码失败”纳入环境兼容性记录，而不要先判定素材本身必然损坏。 |
| **DataFlex Loss Selector** | `examples/train_lora/selectors/loss.yaml`；组件配置 `src/dataflex/configs/components.yaml`。citeturn499563search3 | `focus=medium`、`focus_weight=5.0`、`quantiles=[0.33,0.66]`；训练配置 `warmup_step=10`、`update_step=10`、`update_times=2`。citeturn499563search3 | **官方预期行为**：样本按 loss 分三档，focus 档被提高采样概率；缓存 `step_{id}.json`。citeturn499563search3 | 固定 seed 后比较各样本 loss、bucket、采样概率/结果；重点测试分位点边界、样本不足时 replacement 行为。 |
| **DataFlex NICE Selector** | `examples/train_lora/selectors/nice.yaml`；`src/dataflex/configs/components.yaml`。citeturn499563search2 | `proj_dim=4096`、`mc_samples=4`、seed=123；reward backend 可 local vLLM 或 API；官方 example training 使用 Llama-3.1-8B。citeturn499563search2 | **官方预期行为**：训练梯度与 validation policy gradient 投影后做 similarity ranking，选 top-k。citeturn499563search2 | 比较 projected gradient cache、similarity、排名、被选 ID；reward backend 改变时结果应单独记录，不应与同一基准混比。 |
| **DataFlex DoReMi** | `examples/train_full/mixers/doremi_step1_static_qwen_pt_full.yaml`、`step2_dynamic...`、`step3_static...`。citeturn499563search0 | 三步：reference→proxy 动态优化权重→final static mixture；具体 domain weight 取决于运行输出。citeturn499563search0 | **官方预期行为**：Step 2 输出优化 domain weights，Step 3 使用它们。citeturn499563search0 | 比较各更新周期的 domain proportions、final weights、最终采样计数；未公开固定 universal expected weights。 |
| **Prep-Bench case_001 clarified** | `scripts/prepare_run.py`、`scripts/evaluate_submission.py`、GT 在 `src/evaluate/gt/case_xxx/`。citeturn688090view0 | `--mode clarified --case case_001`；workspace 有 `query.md`、`inputs/`、`result/`。citeturn688090view0 | **测试定义的预期输出**：最终 `result/output_*.csv` 与 GT 比较。citeturn688090view0 | 比较表 schema、行列、值与 evaluation summary；结果缺失应触发 `NOT_FOUND`。citeturn688090view2 |
| **Prep-Bench dataset validator** | `scripts/validate_dataset.py`。citeturn688090view1 | 直接执行，无模型配置。 | **官方固定预期输出**：`cases=306 input_tables=829 gt_cases=306 solution_cases=306 errors=0`。citeturn688090view1 | 可作为 CI 最小验收；任一数字或 errors 变化都应报警。 |
| **Prep-Bench evaluator demo** | `examples/evaluate_demo.py`。citeturn688090view1 | 把已知正确 GT 拷入公开 result layout。 | **测试行为基准**：known-correct output 应通过 evaluator。citeturn688090view1 | 用它验证 evaluator 自身与路径契约，再测试 agent 输出，避免把 evaluator 配置错误误判为 agent 失败。 |
| **NeMo Curator Image Beginner** | `tutorials/image/getting-started/image_curation_example.py`。citeturn507397search5 | WebDataset tar；CLIP embedding；aesthetic threshold=0.5；NSFW threshold=0.5；embedding batch=32；默认 CLI 示例可调。citeturn507397search5turn507397search3 | **官方预期行为**：低于美学阈值的图被删，高于/等于 NSFW 阈值的图被删；输出 tar + parquet，metadata 有两个 score。citeturn507397search2 | 对同一图比较 `aesthetic_score`、`nsfw_score`、keep/drop、输出 shard；重点测试恰好 0.5、坏图、超大图、解码失败。 |
| **NeMo Curator Image Semantic Dedup** | 官方 dedup tutorial；`SemanticDeduplicationWorkflow` + `ImageDuplicatesRemovalStage`。citeturn507397search1 | CLIP ViT-L/14 embedding=768 dims；示例 `n_clusters=100`、`eps=0.01`。citeturn507397search1 | **官方预期行为**：输出 removal parquet；随后从原 WDS 删除重复 image IDs。citeturn507397search1 | 比较 duplicate cluster、被删 ID、保留代表项、重复率；测试 exact duplicate、轻裁剪、压缩、语义相似但不同内容。 |
| **NeMo Curator Video Getting Started** | `tutorials/video/getting-started/video_split_clip_example.py`。citeturn507397search6 | 公开代码包含 motion vector decode、motion filter、clip aesthetic filter；具体输入视频和阈值依教程版本。 | **官方说明的预期行为**；部分字段/固定输出未公开。citeturn695012search5turn507397search6 | 比较切出的 clip 数、起止时间、motion score、aesthetic score、keep/drop；边界应含静态视频、快速镜头切换、短片段。 |
| **LLaVA GPT-4 prompt baseline** | 官方 `docs/Data.md` 的 `prompts` 目录；三类 conversation/detail/reasoning。citeturn487290search0 | 输入来自图像 caption 与 bounding boxes；GPT-4 + few-shot seed；具体历史 API 参数在当前数据页未完整公开。citeturn487290search9 | **官方数据产物**：58K conversation、23K detail、77K reasoning 文件。citeturn487290search0 | 同一 caption/boxes 下比较问题类型、是否引用不可见信息、空间关系错误、答案是否能由视觉表示支持；API sampling 参数未公开的部分必须记录为“未公开”。 |
| **LLaVA-Med generation** | `llava/instruct/instruct_generate.py`。citeturn150955view7 | 输入 `fig_caption`、可选 `in_text_mention`；few-shot；default batch=3、max_size=60000；README 给出 `--use_inline_mentions True` 示例。citeturn150955view7turn942785view5 | **源码定义的预期行为**：生成至少 2–3 turn 视觉对话；禁止显式说 caption/context，避免医疗建议。citeturn150955view7 | 比较 turn 数、是否泄露“caption/context”、是否出现不可视事实、是否违规给诊断建议、`pair_id` 去重逻辑、失败请求是否在后续 round 重试。 |
| **LLaVA-Med postprocess** | `llava/instruct/instruct_postprocess.py`。citeturn150955view8 | 输入为 generation JSONL；README 给出脚本运行方式。citeturn942785view5 | **源码行为基准**；固定最终文本输出未在 README 中公开。 | 比较解析后的 conversation schema、异常生成是否被剔除、格式不完整时的行为；缺少公开 fixed expected output，应自行建立 golden fixtures。 |

对于仓库版本，**Prep-Bench 明确标注 release v0.1.0**；NeMo Curator 当前官方文档明确标注 **26.09 / v1.4.0**。DataFlex 当前公开 release notes 为 **v1.1.0**。DataFlow-MM、LLaVA-Med 和 MMVistaReason 的所检索官方页面没有稳定暴露可引用的 commit hash，因此这里不填猜测值；做实测时应在拉取仓库后把 `git rev-parse HEAD` 固化到实验记录中。citeturn942785view2turn507397search3turn368655search2

## 可复用的数据处理步骤与推荐组合

一个面向实际多模态后训练的稳健链路，建议采用“**便宜且确定性的过滤在前，昂贵且语义化的判断在后，训练目标相关选择最后做**”的顺序。这与 NeMo Curator 的 stage pipeline、MMVistaReason 的 staged filtering、DataFlow 的 operator composition 和 DataFlex 的 downstream scheduling 是相容的。citeturn507397search0turn942785view4turn523596search4turn942785view1

1. **先做输入完整性与格式标准化。** 对图像检查可解码、分辨率、长宽比、空白/模糊；视频先做 scene/clip splitting、时长与运动量检查；文档保留 page、bbox、OCR、reading order 与 source metadata。此阶段应做到 deterministic，并为所有 drop 产生原因码，避免把“模型认为不好”当作唯一解释。NeMo Curator 与 MMVistaReason 都把损坏、低分辨率、模糊、极端比例等放在语义判断之前。citeturn942785view4turn695012search5
2. **分层去重，而不是单一 hash。** 建议先 exact hash，再 perceptual hash，再 embedding/semantic dedup；保留 cluster 与 representative ID，而不是只输出“删/留”。MMVistaReason 明确同时使用 image hash、perceptual hash、semantic similarity；NeMo Curator 则给出 CLIP embedding→clustering→removal IDs 的工程实现。citeturn942785view4turn507397search1
3. **把视觉结构抽取与 instruction synthesis 分开。** 对文档/图表/科研图像，先抽 caption、OCR、bbox、layout、table、figure context，再用强模型生成 QA/描述/推理；LLaVA 与 LLaVA-Med 都证明了“视觉结构文本化→LLM 合成 instruction”是一条可操作路线。对于需要直接识别视觉细节的任务，再改用 VLM 直接看图。citeturn487290search9turn150955view7
4. **生成后一定再做语义验证。** 最少应检查 schema、language、答案非空、instruction-answer 逻辑、图文一致性、answerability；对于 reasoning 样本，进一步要求 final answer 可由规则、标注或外部 verifier 校验。DataFlow-MM 的 ContextVQA 已展示“生成→refine”两阶段，但事实正确性并未被 refiner 自动保证；MMVistaReason 则把 answerability、answer canonicalization 与 trajectory correctness 放入后续筛选。citeturn440403search1turn942785view4
5. **把“质量”和“难度”分开。** 高质量但过易的数据未必值得进入 reasoning SFT；困难到所有强 teacher 都无法可靠解答的数据也可能是噪声。MMVistaReason 的 small-model rollout 过滤和 teacher cascade 给出了一种可复用的分层难度近似；DataFlex 则提供 loss、gradient similarity、domain mixture 等训练期动态信号。citeturn942785view4turn499563search2turn499563search3
6. **人工复核只处理模型最不确定或风险最高的样本。** 可设三分流：`keep`、`drop`、`review`。`review` 触发条件可包括 VLM judge 与规则冲突、多个 verifier 分歧、接近阈值、敏感领域、重要 benchmark-like 样本或高价值 rare domain。MMInstruct 使用 GPT-4V/GPT-3.5 加 manual correction，说明人工修正仍然是高质量合成数据的一种现实组成部分。citeturn695012academia9
7. **所有 operator 输出保留中间字段。** 建议至少保留 `source_id`、原始路径/hash、解析结果、generator model/version、prompt_id、raw_generation、refined_generation、所有 quality scores、dedup cluster、keep/drop/review reason、reviewer、最终 train split。DataFlow 的字段映射与 FileStorage、NeMo Curator 的 parquet score、Prep-Bench 的 workspace/GT 分离都支持这种可追溯设计。citeturn440403search1turn507397search2turn688090view0

推荐的工程组合是：**NeMo Curator 做视觉/视频物理质量与去重 → DataFlow-MM 做 VLM synthesis 与结构化 → 自定义 verifier / MMVistaReason 式 answerability+difficulty 层 → DataFlex 做训练期选择与 mixture/reweighting**。这是基于公开组件功能做出的系统组合建议，不是任何一个项目官方给出的端到端 benchmark 配方。citeturn507397search0turn440403search1turn942785view4turn499563search0

## 后续可复现实测操作清单与证据边界

首轮复现最适合选 **同一小批输入跨多个阶段保存输出**。图像可准备：一张正常照片、一张重复副本、一张轻微裁剪/压缩版、一张模糊低分辨率图、一张极端长宽比图、一张图文不匹配样本；视频准备静止片段、正常运动片段、快速切镜片段和近重复 clip。先跑 NeMo Curator 的 quality + dedup，记录全部 score、cluster、keep/drop；再把保留图输入 DataFlow-MM ContextVQA，固定模型、temperature、prompt 和 seed 能固定的部分，并保存 raw VLM response 与 refined JSON。这个设计直接对应官方教程公开的可观测字段。citeturn507397search2turn507397search1turn440403search2

第二轮应建立 **golden test fixtures**。可直接照 Prep-Bench 的思路，为每个 operator 写输入 fixture 与预期行为，而不是只测整链路：坏图必须报解码错误或 drop；恰好 aesthetic=0.5 要验证阈值的 `>=` 语义；exact duplicate 应稳定落入同一去重结果；非法 VQA 文本应验证 `WikiQARefiner` 的 failure mode；最终输出缺字段应由 schema validator 拒绝。Prep-Bench 的 `case_001/002/003` smoke-test 设计和 known-correct evaluator demo 很适合直接借鉴到这里。citeturn688090view0turn688090view1

第三轮再加入 **质量判定与难度筛选**。对同一批 cleaned VQA，可让小模型多次 rollout；将“至少一次正确”的题记为 easy，将“全部错误”但强 teacher 可解的题作为 candidate reasoning data；若强 teacher 也无法得到可验证答案，则进入 review 或 drop，而不是自动当成“最难优质样本”。这对应 MMVistaReason 公布的 4-rollout small-model filter 和 teacher cascade，但具体 4 次、具体模型尺寸不应机械复制，应在自己的模型规模和任务上重新校准。citeturn942785view4

最后再做 **DataFlex 式训练期 A/B**：固定 cleaned dataset 和训练预算，只改 selector。例如 baseline=random，实验组=loss-medium、NICE 或 static mixture；记录每轮选中的 sample IDs、domain distribution、loss 分布和验证集指标。官方 DataFlex 已证明这些算法在其 Open-Hermes/SlimPajama/MMLU 设置下能优于部分随机/默认基线，但该结论的适用条件就是官方实验设定，因此多模态项目必须自己复测，不能把 MMLU 结果作为视觉任务收益的先验证据。citeturn368655search3turn499563search0

证据边界方面需要特别注意三点。第一，**DataClaw0 当前方法公开但工程资产尚未公开**，因此不应把项目页的 qualitative case 写成可复现实测样例。citeturn671747search0 第二，**DataFlow-MM 的生成示例是实际示例输出，不是固定 expected output**；模型/API 版本、sampling、供应商后端变化都可能改变文本，因此测试应优先比较 schema、约束遵守与 verifier 结果，而不是逐字匹配。citeturn440403search1turn440403search2 第三，**Prep-Bench 与 DataFlex 都不是“原始多模态清洗框架”**：前者应作为数据链路评测方法论复用，后者应作为训练期 data-centric optimization 复用；把二者直接列为图像清洗算法会造成概念错误。citeturn942785view1turn942785view2

总体而言，公开资料已经足以搭出一条可复现的多模态后训练数据链路：用 NeMo Curator 一类工具解决**物理质量、score 与去重**，用 DataFlow-MM/LLaVA 类方法解决**样本合成与结构化**，用 MMVistaReason 类方法解决**可回答性、正确性和难度筛选**，用 DataFlex 解决**最终训练阶段的数据选择、混合和重加权**，再用 Prep-Bench 式 case/GT/smoke-test 机制把每个算子固定成可回归的工程测试。现有公开项目中，没有单一系统同时把这五层都做到最完整；将它们分层组合，比寻找一个“一站式黑盒清洗模型”更容易复现、定位失败和持续迭代。citeturn507397search0turn440403search1turn942785view4turn499563search0turn688090view0