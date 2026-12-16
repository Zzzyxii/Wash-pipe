# NVIDIA NeMo Curator 本地复现核验与阻塞记录

**核验日期**：2026 年 11 月 22 日  
**上游仓库与锁定版本**：[NVIDIA-NeMo/Curator](https://github.com/NVIDIA-NeMo/Curator/tree/a3a2e8f)（本地浅克隆至 [工程代码/NeMo-Curator](https://github.com/NVIDIA-NeMo/Curator/tree/a3a2e8fb56bc35e58464058a3721e37e9bb44b1f)，commit `a3a2e8f`，包版本 `1.4.0`）  
**实测结论**：**原生 Windows 环境下无法运行官方图像清洗与语义去重主链路**，已记录具体依赖与源码级阻塞点，按团队约定不强行绕过或伪造结果。

---

## 1. 本地 Windows 环境阻塞核验证据

我们对上游源码和 PyPI 依赖做了三项直接核验：

| 核验项 | 实测命令 / 源码位置 | 实际观察到的结果与阻塞点 |
| :--- | :--- | :--- |
| **PyPI 依赖解析** | `pip install --dry-run "nemo-curator[image_cpu]"` | `nemo-curator==1.4.0` 的 `image_cpu` extra 仅声明 `Pillow` 和 `torchvision`（见 [pyproject.toml](../../工程代码/NeMo-Curator/pyproject.toml#L161-L164)），**不包含图像读取必需的 `nvidia-dali`，也不包含去重必需的 RAPIDS 组件**。 |
| **图像读取阶段硬依赖 DALI** | [image_reader.py](../../工程代码/NeMo-Curator/nemo_curator/stages/image/io/image_reader.py#L60-L68) 与 [pyproject.toml](../../工程代码/NeMo-Curator/pyproject.toml#L167-L172) | 官方教程 `tutorials/image/getting-started/image_curation_example.py` 的入口 `ImageReaderStage` 强依赖 `nvidia.dali`（`nvidia-dali-cuda120`），若缺失直接抛出 `RuntimeError("nvidia.dali is required to use ImageReaderStage...")`。NVIDIA DALI 官方仅发布 Linux 轮子，**无原生 Windows 支持**。 |
| **语义去重硬依赖 Linux RAPIDS** | [pyproject.toml](../../工程代码/NeMo-Curator/pyproject.toml#L100-L108) | `deduplication_cuda12` 强依赖 `cudf-cu12`、`cuml-cu12`、`pylibraft-cu12`、`raft-dask-cu12`、`rapidsmpf-cu12` 等全套 NVIDIA RAPIDS GPU 库，同样仅支持 Linux + CUDA 12 环境。 |
| **WSL2 环境检查** | `wsl -l -v` | 当前执行环境返回 `Wsl/E_ACCESSDENIED`，无法自动切入 WSL2 Ubuntu 子系统。 |

---

## 2. 源码走读发现的真实能力边界（供后续 Linux GPU 实跑重点验证）

直接走读官方图像链路源码（[image_curation_example.py](../../工程代码/NeMo-Curator/tutorials/image/getting-started/image_curation_example.py)、[image_reader.py](../../工程代码/NeMo-Curator/nemo_curator/stages/image/io/image_reader.py)、[aesthetic_filter.py](../../工程代码/NeMo-Curator/nemo_curator/stages/image/filters/aesthetic_filter.py)），已可明确 3 个工程取舍与潜在 Bad Case：

1. **格式硬编码限制（Bad Case 风险）**：`ImageReaderStage._create_dali_pipeline`（L77–80）写死了 `fn.readers.webdataset(paths=tar_paths, ext=["jpg"], missing_component_behavior="skip")`——它**只读取 `.jpg` 图像**，且明确跳过同 shard 里的 JSON 元数据；如果业务数据以 `.png` / `.webp`（如截图、图表、文档页）打包进 tar，会被直接忽略。
2. **美学分过滤对业务图/文档图的误杀风险**：`ImageAestheticFilterStage` 默认阈值 `score_threshold=0.5`，仅基于 CLIP 嵌入的视觉审美打分做过滤。它适合从互联网爬虫图中筛掉糊图/水印图，但对于**折线图、发票表单、纯白底几何题图**等“视觉不美观但信息密度极高”的后训练素材极易造成误杀。
3. **只管视觉素材质量，不管多模态问答正确性**：整个官方图像链路（`ImageReaderStage → ImageEmbeddingStage → ImageAestheticFilterStage → ImageNSFWFilterStage → SemanticDeduplicationWorkflow`）只覆盖“图像本身能不能入库”，**不检查图文匹配逻辑、问题可回答性或答案对错**，用于多模态后训练时必须在下游接语义校验与答案核验层。

---

## 3. 后续在 Linux GPU 机器上的最小复跑入口

若团队后续在 Ubuntu 22.04 + CUDA 12 机器上补跑 NeMo Curator，可直接按以下最小方案验证上述边界：
1. 安装：`uv pip install "nemo-curator[image_cuda12]"`
2. 构造约 25 张 `.jpg` 的微型 WebDataset `.tar` 分片（混入清晰自然图、纯色糊图、压缩/裁切近重复图，以及特意转成 `.jpg` 的图表/文档截图，另混入 2 张 `.png` 验证 `ext=["jpg"]` 跳过行为）。
3. 运行官方 [image_curation_example.py](../../工程代码/NeMo-Curator/tutorials/image/getting-started/image_curation_example.py)（`--aesthetic-threshold 0.5 --nsfw-threshold 0.5`）并核查输出 Parquet 中的 `aesthetic_score`、`nsfw_score` 与留存清单。
