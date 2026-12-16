# DataFlow 官方算子编排、运行与故障处理

**DataFlow 按任务选择算子，用 Python `forward()` 串接字段，通过 `Storage` 传递每一步的数据。** 官方交付算子库、预置流水线、示例数据和可视化编排入口。开发者指定目标字段、执行顺序、筛选阈值和训练输出格式。运行中断可按条件启用检查点，单条失败回放有专门入口，答案是否符合图像需要链路里的质量判定。本文核对本地锁定的 DataFlow `316322e`、DataFlow-MM `1552534` 和在线官方文档。原有案例用于复核算子问题，本次另外运行了官方离线示例和 VQA 输入校验、格式化对照。 [DataFlow 框架设计](https://opendcai.github.io/DataFlow-Doc/zh/guide/basicinfo/framework/) · [DataFlow 锁定源码](https://github.com/OpenDCAI/DataFlow/tree/316322e22db0556260b7f15bd84c39eaa8727a35) · [DataFlow-MM 锁定源码](https://github.com/OpenDCAI/DataFlow-MM/tree/155253460f6f2e50705a3e779f259b382a382822)

## 约 200 个算子怎么组织

主仓 `dataflow/operators` 在锁定版本有 **207 处** `@OPERATOR_REGISTRY.register(...)` 装饰器声明，DataFlow-MM 同口径有 **67 处**。这是基于源文件的静态计数。主仓按文件目录有 61 个 generate、53 个 eval、72 个 filter 和 21 个 refine 注册类。加载具体算子还取决于当前安装的包、该模块导出和算子依赖。主仓按任务领域分模块，例如 `core_text`、`general_text`、`reasoning`、`text_sft`、`code`、`knowledge_cleaning` 和 `core_vision`。DataFlow-MM 把图像和视频能力放在 `core_vision`，音频放在 `core_audio`，并带 `core_text`、`conversations`。可按领域在 API 目录找类名，再查 `run()` 的字段与参数。 [官方 API 目录](https://opendcai.github.io/DataFlow-Doc/zh/api/home/) · [主仓算子目录](https://github.com/OpenDCAI/DataFlow/tree/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/operators) · [MM 算子目录](https://github.com/OpenDCAI/DataFlow-MM/tree/155253460f6f2e50705a3e779f259b382a382822/dataflow/operators) · [注册与延迟加载](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/utils/registry.py#L76-L129)

| 按作用找类 | 对一行样本做什么 |
| --- | --- |
| `generate` | 生成问答、描述或训练消息，写入输出字段。某些专用生成算子还会增行。 |
| `eval` | 给样本写分数、类别或有效性标记，供后续选用。 |
| `filter` | 按规则、阈值或评估结果保留满足条件的行。 |
| `refine` | 清洗、归一化或解析字段。 |

四类是选算子的索引。具体保留几行、修改哪些字段，以该算子的实现为准。`Prompt` 描述模型任务，`Serving` 负责调用模型，算子负责组合输入、处理结果和写回 `Storage`。纯规则算子可以离线执行。主仓 `open-dataflow` 和多模态 `open-dataflow-mm` 都提供名为 `dataflow` 的 Python 包，两个仓库应在独立环境中运行。 [官方分类](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/operators/README.md) · [主仓包配置](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/pyproject.toml#L4-L44) · [MM 包配置](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/pyproject.toml#L4-L42)

## 一条样本怎么通过流水线

用官方 CPU 训练准备范例看四步。输入 `{"id":"one","question":"1+1?","answer":"2"}`，同批还有一条 `answer` 为空的坏样本。流水线先检查原始问答并标记 `source_valid`，然后按标记筛行，再把保留的 `question` 和 `answer` 组装成 `messages`，最后检查消息结构。脚本读取第四步文件，只把 `messages` 导出到 `training.jsonl`。首步缓存保留原始样本和检查标记，供查阅空答案为何被剔除。示例断言 3 条输入中 2 条进入最终导出。 [官方 CPU 示例](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/cpu_pipelines/training_data_preparation.py#L13-L55)

`__init__` 配好算子、存储和所需的 Serving。`forward()` 按顺序调用 `op.run(storage=self.storage.step(), …)`。普通 `FileStorage` 的第一步读输入，写 `<前缀>_step1.<格式>`；第二步读这份文件，再写 `<前缀>_step2.<格式>`。链路靠字段名对接，如评估写出 `source_valid`，下一步就在同名字段筛选。中间文件通常保留用于审计的源列和新增列。最终需要哪种字段、要不要另外生成报告，由脚本决定。 [FileStorage 步进和文件命名](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/utils/storage.py#L552-L571) · [FileStorage 写出格式](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/utils/storage.py#L722-L740)

`PipelineABC` 可先 `compile()`，记录 `forward()` 中的算子调用，读取首份输入的列名，再按顺序核对上游输出能否供给下游输入。字段未对上时会报告算子名、缺失列和 `run()` 参数。字段通过检查后，编译版本仍按记录顺序执行，可用 `draw_graph()` 输出依赖关系。字段检查覆盖列名，逐行空值、图片能否打开和答案事实性由执行步骤检测。 [编译与字段检查](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/pipeline/Pipeline.py#L44-L136) · [可视化依赖](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/pipeline/Pipeline.py#L253-L272) · [顺序执行](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/pipeline/Pipeline.py#L508-L542)

## 官方入口和运行产物

主仓文档给了两种 Python 入门方式。可以复制「第一个 Pipeline」手写脚本，也可以在空目录执行 `dataflow init`，取出 `cpu_pipelines`、`api_pipelines`、`gpu_pipelines`、`core_text`、`playground` 和 `example_data` 等模板及样本。选中模板后检查相对路径、输入字段、缓存目录，按脚本所在工作目录运行 `python <脚本>`。API 模板还需配置 endpoint、模型与对应的密钥环境变量。DataFlow-MM 用独立环境执行 `dataflowmm init`。模板用到体积较大的媒体示例时，按仓库 README 提供的链接获取。 [主仓快速上手](https://opendcai.github.io/DataFlow-Doc/zh/guide/first_pipeline/) · [初始化教程](https://opendcai.github.io/DataFlow-Doc/zh/guide/dataflow_init/) · [复制脚本源码](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/cli_funcs/cli_init.py#L18-L44) · [MM 快速上手](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/README.md#quick-start)

在 `dataflow init` 初始化后的目录，可用下面的官方离线示例观察原始行、四步缓存和训练导出。`--output-dir` 使用待创建的目录。 [训练准备示例参数](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/cpu_pipelines/training_data_preparation.py#L29-L55)

```powershell
python .\cpu_pipelines\training_data_preparation.py --output-dir .\训练准备示例
```

| 想看什么 | 官方脚本或产物 |
| --- | --- |
| 文本清洗、合成、训练转换 | CPU `text_pt_filter.py` 做文本清理、去重和规则筛选。API `text_sft_synthesis_pipeline.py` 生成并处理文本指令样本。CPU `conversation_training_preparation.py` 示范 Alpaca、ShareGPT 及工具对话的验证、格式转换、隔离与汇总。 [文本清洗脚本](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/cpu_pipelines/text_pt_filter.py) · [SFT 合成脚本](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/api_pipelines/text_sft_synthesis_pipeline.py) · [对话结构验证示例](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/cpu_pipelines/conversation_training_preparation.py) |
| 图文任务 | 主仓 `playground/vqa.py` 只有一个看图生成步骤。主仓另有 PDF 提取 VQA 的多步脚本。MM 的 `image_vqa.py` 先生成 `question`，再用图和问题生成 `answer`，配置对应 `cache_local/qa_api_step1.json` 和 `qa_api_step2.json`。MM 的 `image_visual_only_mcq_api_pipeline.py` 展示了生成、解析、视觉依赖验证三个不同步骤。 [主仓 VQA 示例](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/playground/playground/vqa.py) · [PDF VQA 脚本](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/api_pipelines/pdf_vqa_extract_pipeline.py#L58-L108) · [MM 两步 VQA](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/statics/pipelines/api_pipelines/image_vqa.py#L19-L69) · [MM 选择题验证](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/statics/pipelines/api_pipelines/image_visual_only_mcq_api_pipeline.py#L123-L169) |
| 文件和日志 | 普通本地脚本主要查看各步文件、最终导出、控制台日志及异常。DataFlow 默认将 `ERROR` 以下发到标准输出，`ERROR` 及以上发到标准错误。本项目图文案例中原生算子写 `vision_step1.jsonl`，项目脚本另写 `review.jsonl`、`sft.jsonl` 和 `missing_error.txt`。 [官方日志配置](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/logger.py#L80-L113) · [项目图文脚本](../工程案例/DataFlow/run_vision.py) · [既有图文结果](../工程案例/README.md#dataflow-图文问答与-sft-导出) |
| 可视化执行 | 官方 WebUI 提供拖拽画布、执行状态和下载结果，文档描述后端通过 Ray 执行。`dataflow webui` 是独立界面入口，当前官方仓库也以 DataFlow-Harness 名称提供 MCP 和 Agent Skills。Agent 可以查询算子并生成工作流，画布上可再检查参数和字段。 [官方 WebUI 文档](https://opendcai.github.io/DataFlow-Doc/zh/guide/webui/) · [官方 Harness 仓库](https://github.com/OpenDCAI/DataFlow-WebUI#names-you-will-see) |

## 出错时由哪一层处理

| 故障 | 官方机制 | 适用范围 |
| --- | --- | --- |
| 输入列名或前后步骤字段接错 | 主仓 `PipelineABC.compile()` 报 `Key Matching Error`，包含算子、输入列和应检查的参数。 | 适用于采用编译入口的流水线。直接调用 `forward()` 的脚本沿实际执行路径报错。 [字段诊断源码](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/pipeline/Pipeline.py#L92-L136) |
| 运行到中途退出 | 已落盘的步骤文件供检查。普通编译 pipeline 可传 `resume_step` 跳过较早步骤，后续步骤读取已有缓存。主仓 `BatchedPipelineABC` 或 `StreamBatchedPipelineABC` 支持显式检查点目录与配置，按步骤或批次记账恢复。符合条件的新本地运行也可由默认 `resume_from_last=True` 创建 `.dataflow_checkpoint/manifest.json`。 | 显式增强检查点要求单一本地输入源、支持的 Storage 和格式，批模式限 JSONL/CSV。检查点管 Storage 内的产物和游标，未提交批次重跑时外部 API 调用等副作用会重发生。 [恢复入口](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/pipeline/Pipeline.py#L508-L584) · [自动选择检查点](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/utils/pipeline_runner.py#L168-L192) · [增强检查点约束](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/utils/pipeline_checkpoint.py#L89-L137) · [副作用范围](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/utils/pipeline_checkpoint.py#L292-L300) |
| 输入 JSONL 里有坏行，或文本生成存在单条失败 | 显式启用 `JSONLReadPolicy` 记录坏行。`APILLMServing_request` 可配置重试、请求预算和结果记录。官方 `RecordedGenerationRunner` 可导出成功视图、对齐的 outcome、汇总报告，再通过 `only_failed=True` 只回放失败行。 | 官方 CPU 示例用假 Serving 演示隔离 1 个坏行和回放 2 个失败样本。真实调用需要接入符合记录接口的 Serving，主仓的 `APIVLMServing_openai` 使用另一套图像接口。 [官方离线示例](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/cpu_pipelines/resilient_jsonl_processing.py#L26-L49) · [记录执行器](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/utils/record_execution.py#L8-L73) · [文本 Serving 设置](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/serving/api_llm_serving_request.py#L28-L53) |
| 主仓 VQA 行缺图，或输出内容不合格 | 主仓 `PromptedVQAGenerator` 跳过空输入，却把生成结果整列写回原表。混合有效行与空输入可产生长度不匹配。图像路径打不开时，Serving 读取图片产生的异常可经 `future.result()` 抛出。正常写出后，答案对错由评估、过滤或人工抽查判断。 | 首轮项目 bad case 的 `ValueError` 来自记录对齐阶段。这一批次没有走到写文件。语义错误如把两圆答成 `1.`，会成为正常字符串并进入原始结果。 [生成算子](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/operators/core_vision/generate/prompted_vqa_generator.py#L49-L67) · [Serving 图片读取](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/serving/api_vlm_serving_openai.py#L56-L78) · [并发取结果](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/serving/api_vlm_serving_openai.py#L355-L375) · [实测报错原文](../工程案例/DataFlow/图文结果/missing_error.txt) |

## 既有实测问题与官方算子复用

第一轮图文闭环用项目脚本接入本地 SmolVLM，调用官方生成和存储，再用已知答案做复核。单算子小样本适合定位具体错误，如一条空输入如何导致整批异常。首轮缺了同一批样本在官方编排下的对照，因此无法从该轮记录判断官方前置和下游算子是否能拦住这些问题。现在用原样本做了前置校验对照，另核对官方示例和相关算子契约。[原图文闭环](../工程案例/README.md#dataflow-图文问答与-sft-导出) · [DataFlow-MM 原始与补充测试](../工程案例/调研与实测看板.html#sub-dfmm)

DataFlow-MM 有一条官方数据选择示例，顺序是规则筛选 → CLIP 打分截断 → 图像去重 → KNN → 无图答题筛选 → 有图答错的难样本筛选。每步接收上一步的保留集。最后两步的输出回答列配置为同一个字段，前一阶段回答可从中间文件取回。筛选阶段剔除的行要回到上一步缓存才能找回。另一个官方 MCTS 示例先解析推理链，显式规定只给空链调用视觉生成。这两段源码展示了算子如何按任务互补，以及回退条件由谁定义。[DataFlow-MM 数据选择流程](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/test/test_data_selection.py#L90-L139) · [MCTS 空链回退](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/statics/pipelines/api_pipelines/vision_mct_reasoning_api_pipeline.py#L64-L89)

| 既有问题 | 官方能力和适用条件 | 当前证据 |
| --- | --- | --- |
| 主仓 VQA 跳过空行，回填时报行数不匹配 | 在生成前接官方 `PandasOperator`，给它显式的结构校验规则。先检查 `raw_content` 是包含非空图和问题字段的对象，实际生产再检查路径可读。文本专用 `ContentNullFilter` 调用 `.strip()`，用于嵌套对象会报错。生成算子的根因仍是过滤输入后按整表回填，修复时应按行位置或 ID 对齐。 | **同批实跑。** 无前置时编译成功但运行报 `ValueError`，前置过滤后正常行产出。固定模型回答用于隔离对齐行为。 [对照结果](../artifacts/DataFlow官方编排核验/vqa_guard/result.json) · [复跑脚本](../artifacts/DataFlow官方编排核验/run_vqa_guard.py) |
| 主仓图文训练格式手工拼接 | 官方 PDF VQA 的 `VQAFormatter` 可从结构化问答与 Markdown 图片引用生成 `messages` 和 `images`。我们原输入是分开的图片名和问题，需要先映射出 `vqa_pair`。文件存在性、内容正确性仍要另查。 | **本地实跑。** 两条均被格式化，其中一条引用缺失的文件，算子记录警告后仍导出。 [官方格式化源码](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/operators/pdf2vqa/generate/vqa_formatter.py#L133-L258) · [日志](../artifacts/DataFlow官方编排核验/vqa_formatter.log) · [实际输出](../artifacts/DataFlow官方编排核验/vqa_formatter/messages.json) |
| 两个圆答成 1、空白图答成 0 | 先验题目是否有图像依据，再对可作答的题用可核验答案或独立图像证据复核。在 DataFlow-MM 中，`VisualGroundingRefiner` 提供看图复核声明的接口，已用于图像描述流程。手工计数或程序真值仍是本例可执行的判定标准。 | **原案例已比较图像输入长边和基于答案的筛选。** 2048 时计数正确，空白图仍给出数字。将原案例接入官方视觉复核算子的效果目前是源码判断。 [图文实测](../工程案例/README.md#dataflow-图文问答与-sft-导出) · [官方独立看图复核示例](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/statics/pipelines/api_pipelines/image_scale_caption_api_pipeline.py#L141-L172) |
| 文本空串与空格串、中文和短答案被 n-gram 误杀 | 纯文本可先归一化空格，用 `ContentNullFilter` 去空，再做去重。对中文 `NgramFilter(language="auto")` 可按汉字切分。合法短问答应单独配置 n 值或绕开长文本筛选。对同模板、不同图或不同答案的 VQA，按图、问题、答案形成去重键，保留冲突供复核。 | **既有实测。** Hash→WordNumber→Ngram 把 5 条混合样本缩为 1 条，中文在 auto 模式恢复，少于 5 个词的英文短答仍被误杀。 [实测表](../工程案例/调研与实测看板.html#sub-df) · [复跑脚本](../工程案例/DataFlow/run_supp_tests.py) |
| MM 的规则筛选误杀中文、放行较长问题配 `OK.` 或公交图配披萨 | `RuleBaseFilter` 可调整空格分词的平均词长上限。先按语言选规则，用 `FunctionalRefiner` 承载自定义的按题型答案检查。CLIP 可作粗图文匹配初筛。合法短答和无信息的短答要依据题型区分。 | **既有单算子实测和源码判断。** 公交图配披萨能被 CLIP 明显压低，答案充分性需要单独规则。 [MM 四类实测](../工程案例/DataFlow-MM/README.md#1-四类原生算子-good--bad-case-实测汇总) |
| MM CLIP 固定比例误杀，以及左右写反得分更高 | 用同尺度的绝对阈值或先打分再按 `select` 标记保留，可消除强制按比例砍掉尾部。`ImageClipFilter` 支持绝对阈值，替换算子时重新校准分数。精确空间关系应核对图中证据，例如可信物体框的位置或独立看图判断。 | **既有实测和源码判断。** 全部正确的 5 条设为保留 80% 时少了 1 条。该对照中写反为 0.3488，正确为 0.3456，同一 CLIP 下限阈值分不开这对样本。 [原始分数](../工程案例/DataFlow-MM/实测/exp2_clipscore_filter/result.json) |
| MM 同图多题被去重，图像多样性缓存污染 | 官方 `BatchVQAGenerator` 支持一图多题。图片资产可先归并，再展开并保留问答引用。`ImageDiversityFilter` 的问题是分别更新图和文本缓存，再决定是否保留，后接过滤器无法重新取回此时已丢掉的样本。可绕开该算子，或修代码让缓存只在整行保留后一起更新。 | **原件出错已实测，替代编排为源码判断。** [同图多题实测](../工程案例/DataFlow-MM/实测/exp3_image_dedup/result.json) · [官方一图多问示例](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/statics/pipelines/api_pipelines/image_scale_caption_api_pipeline.py#L141-L172) |
| `WikiQARefiner` 吞编号题、漏中文、放过事实错误 | 官方 ContextVQA 中生成后直接用解析器。可以在解析前规范编号和中英文标签，或配置结构化生成再做格式与题数校验。格式和事实各自验收，事实判断要回到图像、原文或其他可信来源。 | **问题已实测，替代解析与复核待用同批验证。** [错误产物](../工程案例/DataFlow-MM/实测/exp4_wiki_qa_refiner/result.json) · [官方生成与解析](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/statics/pipelines/api_pipelines/image_contextvqa.py#L46-L63) |
| `Conversation2Message` 角色错译、占位符与图数冲突 | 转换前显式检查原始角色和媒体数量，保留源记录。主仓官方 `ShareGPTStructureSampleEvaluator` → `ValidationFlagFilter` → `ShareGPTMessagesGenerator` 可参考其文本对话结构做法。主仓与 MM 分环境，MM 的图像占位符对齐需在其链路另验收。 | **主仓官方对话例已实跑，MM 图文替换组合仅核对源码。** [对话复核报告](../artifacts/DataFlow官方编排核验/conversation_training_preparation/summary.json) · [MM 边界用例](../工程案例/调研与实测看板.html#sub-dfmm) |
| `VisionDependentFilter` 与 `FailRateFilter` 将调用/解析失败和错答混在一起，后者单机参数不匹配 | 将有图和无图的推理结果、请求状态和裁判结果写入不同字段。多选题可参照官方 `VisualDependencyRefiner` 双路判断，并检查失败状态。单机参数错误需要修正算子与 Serving 的方法契约，或用经过验证的替代实现。 | **边界问题已实测或由锁定源码确认，替代链路未实跑。** [官方数据选择配置](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/test/test_data_selection.py#L119-L139) · [可对照的多选题链路](https://github.com/OpenDCAI/DataFlow-MM/blob/155253460f6f2e50705a3e779f259b382a382822/dataflow/statics/pipelines/api_pipelines/image_visual_only_mcq_api_pipeline.py#L123-L169) |
| `TextNormalizer` 改坏负号、小数点和公式 | `remove_puncs=False` 可避开额外去标点正则，语言归一仍会执行。公式和数值保留原字段，按字段或题型决定是否归一化。 | **破坏案例已实测，关闭配置对原样本的行为目前为源码判断。** [MM 边界用例](../工程案例/调研与实测看板.html#sub-dfmm) |

## 本次实跑与复跑方式

2026 年 11 月 23 日在 Windows 上，用原项目 Python 环境和锁定源码运行。官方示例输入沿用其自带数据。VQA 对照复用原有坏样本，用固定输出验证行对齐，未测模型正确率。

| 本次运行 | 实际产物 |
| --- | --- |
| 官方 `training_data_preparation.py` | 3 条问答中，空答案在第 1 步标为 `empty_content`，第 2 步滤掉，最终导出 2 条 `messages`。 [首步缓存](../artifacts/DataFlow官方编排核验/training_data_preparation/cache/dataflow_cache_step_step1.jsonl) · [最终导出](../artifacts/DataFlow官方编排核验/training_data_preparation/training.jsonl) |
| 官方 `conversation_training_preparation.py` | Alpaca、ShareGPT、工具对话共 6 条，3 条写出且匹配预期，3 条因空内容、对话结构或工具响应缺失被隔离。 [汇总](../artifacts/DataFlow官方编排核验/conversation_training_preparation/summary.json) |
| 官方 `resilient_jsonl_processing.py` | 1 行非 JSON 被单独记录，10 条可读记录首轮成功 8 条。修复测试服务后只重跑失败的 2 条，最终 10 条成功。该脚本用官方预置假服务。 [坏行日志](../artifacts/DataFlow官方编排核验/resilient_jsonl_processing/read-errors.jsonl) · [回放汇总](../artifacts/DataFlow官方编排核验/resilient_jsonl_processing/ledger/report.json) |
| 官方 `text_pt_filter.py` | 用自带的 10 条 `pt_input.jsonl`，执行 23 个算子步骤并生成 23 份缓存，最终保留 6 条。第 4 步 MinHash 去重 10→9，第 6 步词数筛选 9→8，第 16 步水印筛选 8→7，第 18 步大写比例筛选 7→6。运行前补齐现有环境缺少的依赖。此模板顺序执行 `forward()`。 [官方脚本](https://github.com/OpenDCAI/DataFlow/blob/316322e22db0556260b7f15bd84c39eaa8727a35/dataflow/statics/pipelines/cpu_pipelines/text_pt_filter.py#L64-L160) · [实跑日志](../artifacts/DataFlow官方编排核验/text_pt_filter/run_with_torch.log) · [第 23 步输出](../artifacts/DataFlow官方编排核验/text_pt_filter/run/cache/dataflow_cache_step_step23.jsonl) |
| DataFlow 编译 VQA 前置校验对照 | 同时含正常图文行和空输入行。有无前置都能编译，无前置报行数不匹配，有前置时保留正常行并生成。 [对照结果](../artifacts/DataFlow官方编排核验/vqa_guard/result.json) |
| 官方 `VQAFormatter` 小样本 | 生成 `messages/images`，正常图的 1 张图片有 1 个占位符。构造的丢图记录仍输出，日志有缺图警告。 [原输入](../artifacts/DataFlow官方编排核验/vqa_formatter/input.jsonl) · [运行日志](../artifacts/DataFlow官方编排核验/vqa_formatter.log) |

在项目根目录复跑问答、对话、失败回放三个官方示例及 VQA 前置对照。输出目录每次使用新名字。

```powershell
$env:PYTHONPATH = (Resolve-Path '工程代码/DataFlow').Path
$python = './工程案例/.venv/Scripts/python.exe'
$entry = '工程代码/DataFlow/dataflow/statics/pipelines/cpu_pipelines'
foreach ($name in @('training_data_preparation','conversation_training_preparation','resilient_jsonl_processing')) {
    & $python -X utf8 "$entry/$name.py" --output-dir "artifacts/DataFlow官方编排核验/复跑-$name"
}
& $python -X utf8 'artifacts/DataFlow官方编排核验/run_vqa_guard.py' 'artifacts/DataFlow官方编排核验/复跑-vqa_guard'
```

23 步文本模板的复跑工作目录是 `artifacts/DataFlow官方编排核验/text_pt_filter/run`。原生脚本从上一级 `example_data/GeneralTextPipeline/pt_input.jsonl` 读入，写入当前目录的 `cache`。此次用原项目 `.venv` 和专用 `deps` 目录运行，`PYTHONPATH` 同时包含克隆仓库和 `deps`，`NLTK_DATA` 指向同一实验目录下的 `nltk_data`。主仓和 MM 的线上生成模板在本次调研中按源码核对。
