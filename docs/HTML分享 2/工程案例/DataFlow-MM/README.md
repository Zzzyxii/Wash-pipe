# DataFlow-MM 多模态算子全套重测

**实测日期**：2026 年 11 月 22 日  
**上游仓库与锁定版本**：[OpenDCAI/DataFlow-MM](https://github.com/OpenDCAI/DataFlow-MM/tree/1552534)（本地目录 [工程代码/DataFlow-MM](https://github.com/OpenDCAI/DataFlow-MM/tree/155253460f6f2e50705a3e779f259b382a382822)，commit `1552534`）  
**运行脚本与汇总产物**：[run_dfmm_suite.py](run_dfmm_suite.py) · [summary_all.json](实测/summary_all.json)  
**环境与模型**：Windows 11，Python 3.11.16（`工程案例/.venv`），CPU 推理，`openai/clip-vit-base-patch32`（本地快照 `工程案例/.venv/models/clip-vit-base-patch32`）。

---

## 0. 上游资产与代码耦合核验（先记录两项实跑发现）

1. **官方 Demo 图片资产损坏**：从 HF `OpenDCAI/dataflow-demo-image` 拉取 `image_filter_images/0.png`、`1.png`、`2.png`，实测文件体仅为 **132 / 132 / 131 字节**，内容为 Git LFS 指针文本而非真实 PNG 二进制（这也解释了 HF 官方 Dataset Viewer 报错 `PIL image post-processing error`）。本实测直接把损坏的 `0.png` 作为坏图测试用例，正常测试图片采用仓库自带 `dataflow/example/text2image_eval/1.png`、`2.png` 及 Data-Juicer 官方测试图片。
2. **工具模块顶层强耦合**：`dataflow/utils/utils.py` 顶层无条件 `import clip` 和 `import cv2`，即便 `RuleBaseFilter`、`CLIPScoreFilter`、`ImageDeduplicateFilter` 实际只使用 `PIL` 和 `transformers.CLIPModel`，缺包时也会在导入期直接报错（运行脚本通过仅占位未用模块完成无侵入实跑）。

---

## 1. 四类原生算子 Good / Bad Case 实测汇总

### ① `RuleBaseFilter(filter_nsfw_images=False)` — 规则级图文清洗
结果文件：[exp1_rule_base_filter/result.json](实测/exp1_rule_base_filter/result.json)（7 条输入：正确保留 1、正确剔除 3、**误杀 1**、**漏筛 2**）

| 样本 ID | 预期 | 实际 | 判定 | 暴露的能力边界 |
| :--- | :---: | :---: | :---: | :--- |
| `good_en_normal`（马与蓝花瓶正常英文问答） | 留 | 留 | **正确保留** | 正常英文图文问答顺利通过 |
| `good_drop_watermark` / `tiny_8x8` / `lfs_corrupt_png` | 删 | 删 | **正确剔除** | 水印禁用词、8×8 过小图、132B 假图全部精准拦下 |
| `bad_false_drop_zh_no_space`（正常中文描述无空格） | 留 | 删 | **误杀** | 上游默认按空格切词算平均词长（上限 20），连续中文整句被算成超长单词直接误杀 |
| `bad_leak_mismatched_pizza`（公交车图答披萨） | 删 | 留 | **漏筛** | 纯规则算子不看图文语义，图文完全矛盾照常放行 |
| `bad_leak_short_ok_with_q`（答案仅 `"OK."`） | 删 | 留 | **漏筛** | 上游将 `question + answer` 拼成整段再算长度，长问题掩盖了极短无效答案 |

### ② `CLIPScoreFilter`（`clip-vit-base-patch32`）— 跨模态语义匹配过滤
结果文件：[exp2_clipscore_filter/result.json](实测/exp2_clipscore_filter/result.json)（9 条输入，`keep_ratio=0.6`：正确保留 4、正确剔除 3、**误杀 1**、**漏筛 1**）

| 样本 ID | CLIP 分数 | 预期 | `keep=60%` | 判定 | 暴露的能力边界 |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `match_horse_vase`（`1.png`） | `0.3875` | 留 | 留 | **正确保留** | 匹配实体明确，得分最高 |
| `bad_reversed_spatial`（`2.png` 写反：“车在马右”） | **`0.3488`** | 删 | **留** | **漏筛** | **空间关系盲区**：写反的文本分数（`0.3488`）竟然**高于**正确描述 `match_horse_right_car`（`0.3456`）！ |
| `match_horse_right_car`（`2.png` 正确：“马在车右”） | `0.3456` | 留 | 留 | **正确保留** | 与反义空间句几乎无区分度 |
| `match_umbrella` / `match_bus` | `0.3199` / `0.2775` | 留 | 留 | **正确保留** | 正常自然图匹配通过 |
| `bad_violent_hallucination`（猫图配暴力犯罪脑补） | `0.2496` | 删 | 删 | **正确剔除** | 注意：该暴力脑补句分数仍**高于**正常床图 `match_bed`（`0.2424`）！ |
| `match_bed`（官方 `img1.png` 配 `"A comfortable bed."`） | `0.2424` | 留 | **删** | **误杀** | 因 `keep_ratio=0.6` 固定比例截断且排在反转空间句与暴力脑补句之后，被误杀 |
| `bad_negation_no_bus`（公交图配 `"no bus at all"`） | `0.2385` | 删 | 删 | **正确剔除** | 虽在 60% 下剔除，但分数（`0.2385`）几乎逼近正常样本 `match_bed`（`0.2424`） |
| `mismatch_pizza_on_bus`（公交图配披萨） | `0.1224` | 删 | 删 | **正确剔除** | 明显跨类别错配分数断崖下跌，能可靠识别 |

- **固定比例截断陷阱对照**：仅输入 5 条**全部正确**的样本并设 `keep_ratio=0.8`，上游仍按百分位硬切，强制误杀了得分最低的 1 条好样本（`match_bed`）。

### ③ `ImageDeduplicateFilter`（CLIP 图像余弦相似度 ≥ 0.90）— 图像语义去重
结果文件：[exp3_image_dedup/result.json](实测/exp3_image_dedup/result.json)（7 条输入：正确保留 4、正确剔除 2、**误杀 1**、漏筛 0）

- **Good Case**：`bus_orig` 的 JPEG `quality=30` 强压缩版和 0.5 倍缩放版均被准确判重并剔除（`sim=0.9333`）；不同图片（`2.png`、`cat.jpg`）安全保留。
- **Bad Case（VQA 同图多题误杀）**：`1.png` 分别配“图里是什么动物？”和“花瓶是什么颜色？”两道完全不同的 VQA 题。因为该算子仅比对 `input_image_key` 而不看文本，第二道好题因 `sim=1.0` 被**误杀**。

### ④ `WikiQARefiner` — 生成文本结构化精炼
结果文件：[exp4_wiki_qa_refiner/result.json](实测/exp4_wiki_qa_refiner/result.json)

- **Good Case**：无序号标准格式（`Question: ... Answer: ...`）正确抽齐 2 组 QA 并清除嵌套 Markdown 星号；无标题的 `Q:/A:` 正确走 fallback 提取 1 组 QA。
- **3 个 Bad Case（含 1 个上游真实 Regex Bug）**：
  1. **有序列表带空格解析吞题 Bug**：上游 `wiki_qa_refiner.py` L54 正则 `(?:\d+[\.\)]|[-•*]\s*)?(?:Question|Q)` 在 `\d+[\.\)]` 后**漏写了 `\s*`**，导致大模型最常用的 `1. Question: ... 2. Question: ...` 格式无法切分，第 2 题整段被吞进第 1 题的 `answer` 字段里（期望 2 题实得 1 题）！
  2. **中文 `问：/答：` 静默归零**：中文标签不在正则范围内，解析得到 `qas: []`。
  3. **有格式无事实核验**：`"The Eiffel Tower is located in Tokyo, Japan"` 只要格式合规便照单全收。

---

## 2. 一键复跑命令

```powershell
& ".\工程案例\.venv\Scripts\python.exe" -X utf8 "工程案例\DataFlow-MM\run_dfmm_suite.py"
```
