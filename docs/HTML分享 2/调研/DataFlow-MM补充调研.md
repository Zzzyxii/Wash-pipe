# OpenDCAI DataFlow-MM 补充调研

**调研日期**：2026 年 11 月 22 日  
**本地克隆路径**：[工程代码/DataFlow-MM](https://github.com/OpenDCAI/DataFlow-MM/tree/155253460f6f2e50705a3e779f259b382a382822)  
**锁定版本**：commit [`1552534`](https://github.com/OpenDCAI/DataFlow-MM/tree/155253460f6f2e50705a3e779f259b382a382822)（`update image_vqa_pipeline (#71)`，包名 `open-dataflow-mm`，`__version__ = '0.0.1'`）  
**一手来源**：
- 官方仓库：[OpenDCAI/DataFlow-MM](https://github.com/OpenDCAI/DataFlow-MM)（Apache-2.0）
- 官方文档：[DataFlow-MM-Doc](https://OpenDCAI.github.io/Dataflow-MM-Doc/)
- HF 演示与产出集：[OpenDCAI/dataflow-mm-datasets](https://huggingface.co/collections/OpenDCAI/dataflow-mm-datasets)（含 `dataflow-demo-image`、`dataflow-demo-video`、`dataflow-demo-audio`、`dataflow-demo-image-gen` 及成品集 `dataflow-mm-context_vqa`、`dataflow-mm-region_caption`、`dataflow-mm-audio_asr_pipeline`）

> **来源口径说明**：本文所有算子清单、管线结构、模型名、阈值、样本样例与工程注意事项均逐一核对自本地克隆源码（commit `1552534`）；本次完成源码走读与结构拆解，未新建独立环境实跑重型多模态 GPU 管线。

---

## 1. 定位与和主仓库 DataFlow 的差异

`DataFlow-MM` 是 OpenDCAI `DataFlow` 面向**图像、视频、音频及文生图/图编辑**的独立多模态仓库，沿用主仓库的 `FileStorage` + `OperatorABC` + `Serving`（本地 vLLM / OpenAI 兼容 API / Diffusers）三层抽象，但算子资产高度聚焦多模态后训练准备：

| 对比维度 | `DataFlow`（主仓库 `316322e`） | `DataFlow-MM`（多模态仓库 `1552534`） |
| --- | --- | --- |
| 发行包名 / CLI / 版本 | `open-dataflow` / `dataflow` / `1.0.13` | `open-dataflow-mm` / `dataflowmm` / `0.0.1`（Alpha） |
| Python import 顶层包名 | `dataflow` | **`dataflow`（同名冲突，必须独立虚拟环境安装）** |
| 核心模态覆盖 | 文本、PDF/知识库、代码、数学、Text-to-SQL，附少量基础 VQA 算子 | 图像理解与生成/编辑、视频切分与 CoT QA、音频 VAD/ASR/AQA |
| 预置管线数量（源码统计） | 以文本/知识/代码/数学为主 | **47 条多模态管线**（14 条 `api_pipelines` + 3 条 `cpu_pipelines` + 24 条 `gpu_pipelines` + 6 条 `playground` 视频脚本） |

---

## 2. 算子体系与代表性多模态链路拆解

`DataFlow-MM` 按 [dataflow/operators/README.md](../工程代码/DataFlow-MM/dataflow/operators/README.md) 将算子严格划分为四类语义契约：`Generate`（行数不变、新增文本字段）、`Eval`（行数不变、新增分数字段）、`Filter`（删行筛选）、`Refine`（行数不变、改写或校验字段），另设 `generaterow`（音频切分扩行）与 `conversations/format`。

### 2.1 图像与图文问答链路（对本项目参考价值最高）

1. **视觉依赖双盲校验（防“不看图也能答对”的伪多模态题）**
   - **`VisualDependencyRefiner`**（[visual_dependency_refiner.py](../工程代码/DataFlow-MM/dataflow/operators/core_vision/refine/visual_dependency_refiner.py) + [image_visual_only_mcq_api_pipeline.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/api_pipelines/image_visual_only_mcq_api_pipeline.py)）：先用 `FixPromptedVQAGenerator` 生成多选题并正则解析，再对每题执行 **4 次选项随机轮换（`rotate_num=4`）+ 有图/无图双盲作答**，默认要求有图准确率 `pass_visual_min = 1.0`（且支持追加 `None of the above` 干扰项）同时无图准确率 `pass_textual_max = 0.25`，精准过滤纯常识题与选项位置偏置题。
   - **`VisionDependentFilter`**（[vision_dependent_filter.py](../工程代码/DataFlow-MM/dataflow/operators/core_vision/filter/vision_dependent_filter.py)）：面向开放 VQA，刻意不传图片做纯文本推理并用 OpenCompass Verifier 核对标准答案——**无图答对的样本会被剔除**，仅保留必须看图才能答对的样本。
2. **空间定位绑定推理（Grounded CoT）与区域描述**
   - **`ImageGCoTPipeline`**（[image_gcot_api_pipeline.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/api_pipelines/image_gcot_api_pipeline.py)）：给定 `(image, question, answer)`，依次执行 `PromptTemplatedVQAGenerator` 生成分步 CoT 和可见物体关键词 → `FunctionalRefiner` 清洗 CoT 与合并多词短语 → `VLMBBoxGenerator` 逐关键词调用 VLM 检测边界框 → 将坐标注入 `Answer:` 之前的 CoT 文本中，形成带空间定位依据的视觉推理样本。
   - **`ImageRegionCaptionPipeline`**（[image_region_caption_api_pipeline.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/api_pipelines/image_region_caption_api_pipeline.py)）：`ImageBboxGenerator` 将已有目标框绘制到图像上，再交由 `PromptedVQAGenerator` 针对带框图像生成区域级描述。
   - **`VisionMCTSReasoningPipeline`**（[vision_mct_reasoning_api_pipeline.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/api_pipelines/vision_mct_reasoning_api_pipeline.py)）：先用 `MCTSTreeRefiner` 从 MCTS 搜索树抽取推理链，失败时由 `VisualReasoningGenerator`（如 `prompt_type="spatial"`）回退补齐。
3. **图文多维质检与难例过滤算子群**
   - **规则 + 安全**：[RuleBaseFilter](../工程代码/DataFlow-MM/dataflow/operators/core_vision/filter/rule_base_filter.py) 内置 15 条文本启发式（省略号/词长/符号比/HTML 实体/水印/身份证敏感词/大写占比/唯一词比/JS 残片等）+ 图像尺寸与长宽比检查（默认 16–8192 px）+ `Falconsai/nsfw_image_detection`；另有 `ImageSensitiveFilter`。
   - **图文对齐与逻辑一致**：[ImageClipFilter](../工程代码/DataFlow-MM/dataflow/statics/pipelines/gpu_pipelines/image_filter_clip.py)（默认 `openai/clip-vit-base-patch32`，阈值 `0.25`）、`ImageLongClipEvaluator`、`ImageVQAScoreEvaluator`，以及 [ImageConsistencyFilter](../工程代码/DataFlow-MM/dataflow/statics/pipelines/gpu_pipelines/image_filter_consistency.py)（默认 `facebook/bart-large-mnli` NLI 模型校验 Caption 与 QA 是否自相矛盾，阈值 `0.35`）。
   - **去重、复杂度、美学、多样性与难例筛选**：`ImageDeduplicationFilter`（`imagehash`）、`ImageComplexityFilter`、`ImageAestheticFilter`、`ImageDiversityFilter`、`DataTailorFilter`、`KNNSimilarityFilter`、`FailRateFilter`（[failrate_filter.py](../工程代码/DataFlow-MM/dataflow/operators/core_vision/filter/failrate_filter.py)，用 rollout + verifier 筛出模型答错的高价值难例）。
4. **程序化无 VLM 合成（CPU 可跑）**
   - [MultimodalMathPipeline](../工程代码/DataFlow-MM/dataflow/statics/pipelines/cpu_pipelines/multimodal_math.py) 调用 `MultimodalMathGenerator`，用程序直接绘制数学函数图像并同步输出精确问答对（与 CoSyn 思路相通，无需教师 VLM）。
5. **官方内置正反测试样本（[test_image_filter.jsonl](../工程代码/DataFlow-MM/dataflow/example/image_filter/test_image_filter.jsonl)，共 37 条）**
   仓库自带一份非常适合做规则/算子对比的小样本集，针对 3 张图刻意构造了 6 类典型 bad case 与正样本对照：
   - **正常正样本**：如海报/婚礼/歌单图的准确描述与事实问答（第 1–6、11–16、21–26 行）；
   - **图文错配（测 CLIP 过滤）**：第 32 行把健身歌单图错写成 `"A steaming cheese pizza with pepperoni slices..."`；
   - **描述与问答自相矛盾（测 NLI 一致性过滤）**：第 31 行 caption 写 `"A groom in a tuxedo..."`，问答却答 `"No, he is wearing casual clothes."`；
   - **低复杂度电报体 / 过短文本（测复杂度过滤）**：第 9–10 行 `"Man wears tuxedo, man faces camera..."`、第 30 行 `"OK."`；
   - **暴力/敏感虚构描述（测安全过滤）**：第 7–8、17–18、27–28、34 行捏造谋杀/暴力剧情；
   - **逐字重复（测去重）**：第 35 行与第 1 行完全一致。

### 2.2 视频与音频链路

- **视频 8 步切分与质量过滤**（[video_clip_and_filter_pipeline.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/gpu_pipelines/video_clip_and_filter_pipeline.py)）：
  `VideoInfoFilter`（OpenCV 提元信息）→ `VideoSceneFilter`（PySceneDetect 按 2–15 秒切场景）→ `VideoClipFilter`（帧数/FPS/分辨率初筛）→ `VideoFrameFilter`（抽帧）→ `VideoAestheticFilter`（ViT-L-14 + MLP 美学分 `aes_min=4`）→ `VideoLuminanceFilter`（亮度 `20–140`）→ `VideoOCRFilter`（PP-OCRv5 过滤文字遮挡比 `ocr_max=0.3`）→ `VideoClipGenerator`（切出最终片段）。
- **视频推理 CoT 合成与奖励过滤**（[video_cotqa_api_pipeline.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/api_pipelines/video_cotqa_api_pipeline.py)）：调用 `qwen3-vl-8b-instruct` 生成 `<think>...</think><answer>...</answer>`，提取答案后经 `GeneralTextAnswerEvaluator` 算分，再由 `ScoreFilter(min_score=0.6)` 过滤。另有长视频管线 `video_longvideo_cotqa_api_pipeline.py` 与摘要管线 `video_caption_api_pipeline.py`。
- **音频 VAD / ASR / AQA 链路**（[audio_asr_pipeline.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/gpu_pipelines/audio_asr_pipeline.py) 等）：Silero VAD 切分时间戳并按行展开 → `Whisper-large-v3` 或 `Qwen3-Omni-30B` 转写 → 中英文 `TextNormalizer`（含 `cn_tn.py`）规范化 → `MahmoudAshraf/mms-300m-1130-forced-aligner` 做 CTC 强制对齐评估与阈值过滤。

---

## 3. 复现条件、源码实查发现的工程坑与复用建议

### 3.1 环境与源码实查注意事项

1. **命名空间冲突**：`open-dataflow-mm` 的顶层包同样叫 `dataflow`，与主仓库 `open-dataflow` 不能装在同一 Python 环境中。
2. **依赖较重且版本受限**：[requirements.txt](../工程代码/DataFlow-MM/requirements.txt) 混合了 `torch<=2.8.0`、`diffusers==0.33.1`、`paddleocr`、`scenedetect`、`ultralytics`、`torchaudio`、`ray` 等依赖，且 `pyproject.toml` 标注 `vllm<0.8`、`sglang<=0.4.3`。建议优先在独立环境中只安装所需子模块，或直接使用 `api_pipelines/` 配合远程兼容 API。
3. **源码小瑕疵（复用前需留意）**：
   - [rule_base_filter.py](../工程代码/DataFlow-MM/dataflow/operators/core_vision/filter/rule_base_filter.py#L384) 的 `run()` 默认参数把 `input_image_key` 写成了 `"text"`，调用时需显式传 `input_image_key="image"`；
   - [image_filter_clip.py](../工程代码/DataFlow-MM/dataflow/statics/pipelines/gpu_pipelines/image_filter_clip.py#L50) 与 `image_filter_consistency.py` 的默认示例路径写为 `./dataflow/example/test_image_filter/...`，仓库实际路径为 `./dataflow/example/image_filter/test_image_filter.jsonl`；
   - [failrate_filter.py](../工程代码/DataFlow-MM/dataflow/operators/core_vision/filter/failrate_filter.py#L91-L101) 非 Ray 分支调用 `generate_from_input_with_message` 传参名为 `image_inputs=`，而 Ray 分支为 `image_list=`，本地跑前需核对 Serving 接口签名；
   - 目前版本为 `0.0.1`，仓库与文档尚未给出多模态管线在 VLM 基准上的系统消融实验分数。

### 3.2 对本多模态项目的优先借鉴项

1. **引入“有图 vs 无图”视觉依赖校验**：`VisualDependencyRefiner`（多选题 4 次选项轮换 + 双盲阈值）与 `VisionDependentFilter`（开放题无图试答过滤）直接解决多模态 SFT 中常见的“伪视觉问答”痛点，非常适合作为下一阶段质检环节。
2. **用 NLI 校验描述与问答一致性**：`ImageConsistencyFilter`（`bart-large-mnli`）把 caption 与 QA 对照检查逻辑矛盾，正好补足我们此前在 Data-Juicer 实测中暴露出的“尺寸和图文都正常，但答案写反”的漏筛问题。
3. **借鉴 GCoT 与程序化绘图思路**：对需要细粒度空间依据的任务借鉴 `ImageGCoTPipeline`（CoT 关键词 → 检测框回注）；对图表/函数类任务借鉴 `MultimodalMathGenerator` 的代码生图 + 同步出答案范式。
4. **直接拿 `test_image_filter.jsonl` 的 6 类坏样本分类法扩充我们的质检基准**：图文错配、描述问答自矛盾、低复杂度电报体、过短文本、暴力敏感捏造、精确重复。
