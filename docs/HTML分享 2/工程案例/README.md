# 第一阶段工程案例集

第一次看这条链路，可以先打开[调研与实测看板](调研与实测看板.html)（含全套调研与重测交互图表）或[现场走读页](现场走读.html)，数一数原图上的黑圆，再看模型回答、筛选判断和训练样本。下面保留每项实测的原始文件。本阶段使用 Windows，工程源码按默认分支浅克隆到 `工程代码/`，按各自实测时的提交定位。

| 工程 | 本地目录 | 本次版本 |
| --- | --- | --- |
| DataFlow | [工程代码](https://github.com/OpenDCAI/DataFlow/tree/316322e22db0556260b7f15bd84c39eaa8727a35) | [`316322e`](https://github.com/OpenDCAI/DataFlow/tree/316322e22db0556260b7f15bd84c39eaa8727a35) |
| DataFlow-MM | [工程代码](https://github.com/OpenDCAI/DataFlow-MM/tree/155253460f6f2e50705a3e779f259b382a382822) | [`1552534`](https://github.com/OpenDCAI/DataFlow-MM/tree/155253460f6f2e50705a3e779f259b382a382822)（已实测 4 类多模态算子，详见[实测页](DataFlow-MM/README.md)与[补充调研](../调研/DataFlow-MM补充调研.md)） |
| DataFlex | [工程代码](https://github.com/OpenDCAI/DataFlex/tree/9893aa8736fdd8fbe4ae836adfab74f89ef1a193) | [`9893aa8`](https://github.com/OpenDCAI/DataFlex/tree/9893aa8736fdd8fbe4ae836adfab74f89ef1a193)（已扩展 4 类选样/配比/多模态加权实测，详见[重测页](DataFlex/README.md)） |
| Prep-Bench | [工程代码](https://github.com/TsinghuaDatabaseGroup/prepbench/tree/993a3139da932e144d588f7b775d092827fc89c8) | [`993a313`](https://github.com/TsinghuaDatabaseGroup/prepbench/tree/993a3139da932e144d588f7b775d092827fc89c8) |
| Data-Juicer | [工程代码](https://github.com/datajuicer/data-juicer/tree/5ac35f40ddad2d6d35a6df01d96b8b64084572bf) | [`5ac35f4`](https://github.com/datajuicer/data-juicer/tree/5ac35f40ddad2d6d35a6df01d96b8b64084572bf)（已扩展宽高/长宽比/phash 去重/BLIP 图文匹配与 OP Insight 实测，详见[重测页](Data-Juicer/重测说明.md)） |
| NeMo Curator | [工程代码](https://github.com/NVIDIA-NeMo/Curator/tree/a3a2e8fb56bc35e58464058a3721e37e9bb44b1f) | [`a3a2e8f`](https://github.com/NVIDIA-NeMo/Curator/tree/a3a2e8f)（原生 Windows 受 DALI/RAPIDS 阻塞，详见[核验与阻塞记录](NeMo-Curator/README.md)） |
| DataComp-VLM (DCVLM) | [工程代码](https://github.com/mlfoundations/dcvlm/tree/aee5f0a75ca387c940af369390d01e8a50ee86bb) | [`aee5f0a`](https://github.com/mlfoundations/dcvlm/tree/aee5f0a)（已实测原生在线过滤、Meta-JSON 配比/Reshuffle 与评测任务筛选，详见[实测页](DCVLM/README.md)） |
| DataPrep-Bench（OpenDCAI 补充调研） | [工程代码](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167) | [`877a2a0`](https://github.com/OpenDCAI/Data-Preparation-Bench/tree/877a2a021ad2e96191f6698006f12037b6b2e167)（源码与实证核对，未本地 GPU 微调实跑；详见[补充调研](../调研/DataPrep-Bench补充调研.md)） |

Good case 指实际结果符合该步预期。Bad case 包括误筛、运行失败或实际产出的错误结果。每一节标注输入来源和判定口径。

## DataFlow 文本清洗

用 6 条手工构造的 [JSONL 输入](DataFlow/input.jsonl)，经原生 `HashDeduplicateFilter` 和 `WordNumberFilter` 两步处理，由原生 `FileStorage` 写出每一步。MD5 精确去重后剩 5 条。以空白分割计词，`3 ≤ 词数 < 20` 后剩 3 条。把下限从 3 改成 1 后剩 5 条。

| 样本 | 预期 | 实际结果与判定 |
| --- | --- | --- |
| `en_valid` | 保留首条完整操作说明 | 精确去重和词数筛选均保留，计 8 词。Good。 |
| `en_duplicate` | 剔除逐字相同的重复记录 | 精确去重剔除。Good。 |
| `en_paraphrase` | 语义去重场景下应只留一条同义指令 | 改写句通过两步。Bad，体现精确去重对语义重复的覆盖范围。 |
| `zh_valid` | 保留完整中文操作说明 | 空格分词将整句计为 1 词，下限 3 时被剔除。Bad，误杀。降至 1 时恢复。 |
| `noise` | 剔除重复广告 `buy buy buy buy buy now` | 计 6 词，在两组阈值下都保留。Bad，漏筛。 |
| `short_noise` | 剔除仅含一个单词的广告 `buy` | 下限 3 时正确剔除。Good。降至 1 时随中文样本一同放行。Bad。 |

实际文件：[去重结果](DataFlow/文本实测/text_step1.jsonl)、[下限 3](DataFlow/文本实测/min_words_3/text_step1.jsonl)、[下限 1](DataFlow/文本实测/min_words_1/text_step1.jsonl)。上游精确去重和缺失值处理的两组 CPU 测试共 43 项通过。

### 对照人工预期统计筛选结果

以“保留首条完整英文说明和完整中文说明，剔除重复、同义改写与广告”为任务目标。按 6 条原始输入统计，逐条判据见上表。

| 词数下限 | 正确保留 | 正确剔除 | 误杀好样本 | 漏筛坏样本 |
| --- | ---: | ---: | ---: | ---: |
| 3 | 1 | 2 | 1 | 2 |
| 1 | 2 | 1 | 0 | 3 |

## DataFlow 图文问答与 SFT 导出

用 4 张手工构造的图片和对应问题运行原生 `PromptedVQAGenerator`。本地适配器在 CPU 上调用真实 SmolVLM-256M-Instruct 权重，图像预处理长边设为 512，贪心生成至多 16 个 token。原生 `FileStorage` 保存每条模型回答。新增的复核规则对照人工可核验答案，用通过的样本导出 `messages` 和 `images` 两个训练字段。[模型快照](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3)

| 输入 | 预期 | 原始输出与判定 |
| --- | --- | --- |
| [红图](DataFlow/图文结果/images/red.png)、[蓝图](DataFlow/图文结果/images/blue.png)，问颜色 | `red`、`blue` | `Red`、`Blue`，图文一致。两条 good case。 |
| [两个黑圆](DataFlow/图文结果/images/circles.png)，问数量 | `2` | `1.`。Bad，计数错误。 |
| [空白图](DataFlow/图文结果/images/blank.png)，问限速牌数字 | `unknown` | `0.`。Bad，图片无牌，回答缺乏图像依据。 |
| 同批一条完整记录、一条 `raw_content=null` | 完整记录应可继续处理，缺字段记录可定位 | 算子跳过空输入后，把 1 条回答写回 2 行，抛出 `ValueError`。Bad，批次写出失败。 |

逐张核对了 4 张图和答案。对同一批原始回答，逐字匹配保留 0 条。忽略大小写、末尾标点并归一化 `two` 后保留 2 条颜色问答，两条内容错误仍被剔除。图文答案筛选和 SFT 字段映射由本次脚本实现。

实际文件：[输入](DataFlow/图文结果/input.jsonl)、[原始回答](DataFlow/图文结果/vision_step1.jsonl)、[两组筛选判断](DataFlow/图文结果/review.jsonl)、[SFT 样本](DataFlow/图文结果/sft.jsonl)、[空输入批次报错](DataFlow/图文结果/missing_error.txt)、[运行日志](DataFlow/vision-run.log)。

同四张图也用模型默认长边 2048 跑了一遍。黑圆答案变为正确的 `2.`，空白图仍答 `0.`，归一化后 3 条通过。模型、图片、问题和生成参数相同，差异出现在图像预处理尺寸。复跑时传入 `--longest-edge 2048` 即可。[默认预处理原始回答](DataFlow/图文实测/vision_step1.jsonl)

| 图像长边与筛选规则 | 正确保留 | 正确剔除 | 误杀好答案 | 漏筛错答案 |
| --- | ---: | ---: | ---: | ---: |
| 512，逐字匹配 | 0 | 2 | 2 | 0 |
| 512，格式归一后匹配 | 2 | 2 | 0 | 0 |
| 2048，格式归一后匹配 | 3 | 1 | 0 | 0 |

每行分母是该次生成的 4 个回答。对两次导出的 2 行和 3 行逐条检查，用户消息均有问题和一个 `<image>` 标记，对应一张可打开的图片；助手消息均有本题核准的答案。该项验收覆盖训练文件内容和图片引用，模型训练收益留给后续对照实验。[512 导出](DataFlow/图文结果/sft.jsonl) · [2048 导出](DataFlow/图文实测/sft.jsonl)

## DataFlex 基于 loss 的选样

用 8 条[构造的 token 输入](DataFlex/input.json)，其中 2 条标签全部为 `-100`。CPU 上的微型模型以前向算出的 logits 喂给原生 `LossSelector`，由其原生逻辑计算逐样本交叉熵、分桶、抽样和写缓存。配置为 `focus=high`、`focus_weight=100`、分位数 `(0.33, 0.66)`、`score_batch_size=3`、`score_num_workers=0`，选择器默认 seed 为 42，抽样时叠加步号。

| 场景 | 预期 | 实际结果与判定 |
| --- | --- | --- |
| 6 条有效候选，选 2 条 | 重点抽取高 loss 分桶 | 选中索引 `[4, 5]`，loss 分别为 `3.9651`、`5.9485`，这批候选中最高。Good。 |
| 候选池改成 `[0, 1]`，复用同目录和步号 1 | 只从当前候选池选样 | 直接读回 `[4, 5]`，两条都已离开候选池。Bad。候选池不变、换步号 2 的对照得到 `[1, 0]`。 |
| 2 条候选的标签全被掩码 | 数据质量检查应将无监督 token 的样本剔除或标出 | 原生选择器按均匀概率抽样，选回两条，缓存写入 `NaN`。Bad 输入被放行，且严格 JSON 解析器会拒绝这个缓存。 |

实际文件：[评分与选样结果](DataFlex/实测/summary.json)、[全掩码缓存](DataFlex/实测/cache/step_3.json)、[运行日志](DataFlex/run.log)。本次微型模型用固定权重验证选样行为，训练收益留待真实模型的对照实验。

## Prep-Bench 表格工作流

使用官方 `case_001` 的 [输入 CSV](Prep-Bench/实测/inputs/input_01.csv) 和 [澄清后需求](Prep-Bench/实测/query_full.md)。手写 [工作流 JSON](Prep-Bench/workflow.json)，用官方 `execute_workflow.py --trace` 运行，再用官方 `evaluate_submission.py --mode workflow` 批改。输入和输出均为 48 行。本任务的原始数据每组已有一条记录，执行日志记录了聚合节点，结果行数保持 48。

| 工作流 | 预期 | 实际结果与判定 |
| --- | --- | --- |
| 正确汇总 | 先构造月初日期，按月份和经销商汇总，四种颜色都计入总量 | `01/01/2018` 的 A 店总量为 `1549`，官方评测通过。Good。 |
| 构造漏算 | 模拟实现漏掉蓝车，保留原尺寸和列名，检验值错误能否被识别 | 上述总量降至 `1153`，差额 `396` 正好为蓝车数。CSV 正常生成，官方评测报 `VALUE_MISMATCH`。Bad 工作流，评测正确识别。 |
| 官方工作区初始化 | 在 Windows 生成案例工作区 | `prepare_run.py` 建符号链接时报 `WinError 1314`。实测脚本复制输入 CSV 和澄清后需求，再调用原生执行器和评测器。 |

实际文件：[正确 CSV](Prep-Bench/实测/good/workflow/case_001/result/output_01.csv)、[错误 CSV](Prep-Bench/实测/bad_omits_blue/workflow/case_001/result/output_01.csv)、[错误评测详情](Prep-Bench/实测/bad_omits_blue/workflow/evaluation/case_001.summary.json)、[初始化日志](Prep-Bench/实测/prepare_run.log)。官方数据校验输出 `cases=306 input_tables=829 gt_cases=306 solution_cases=306 errors=0`。

## Data-Juicer 图片尺寸筛选

8 条自编图文问答，使用原生 `ImageShapeFilter` 统计宽高和筛选。以每条问答能否凭图答对为人工标准。要求所有图宽高都至少 64 像素时保留 4 条，正确保留、正确剔除、误杀和漏筛各 2 条。门槛降至 32 后保留 6 条，两条可回答的问答恢复，红图标蓝和缺图记录仍被放行。保持 64、改为任意一张达标时也保留 6 条，其中漏筛 3 条。相同的保留数对应不同的质量结果。[输入、原图、判据、环境与复跑命令](Data-Juicer/README.md) · [逐条结果](Data-Juicer/实测/all_64_review.jsonl) · [三组统计](Data-Juicer/实测/summary.jsonl)

## CoSyn 公开数据的标签复核

从论文团队发布的 CoSyn-400K 中取一张折线图和渲染用的 16 行底表，复核 8 道原始问答中的 5 道。2 道答案正确，2 道算错，1 道给出 7 个并列时段中的一个。图上各点缺少数值标注，精确均值题还需考虑读者实际拿到的输入。本例运行的是本项目的底表重算脚本，原图与题目直接取自发布数据。[原始折线图](CoSyn/chart.png) · [五题重算结果](CoSyn/review.json) · [数据来源、许可与离线复跑](CoSyn/README.md)

## 复跑命令

在项目根目录打开 PowerShell。以下三个工程使用已建好的 `.venv`，结果目录用新的名字，保留这次实测证据。Data-Juicer 使用独立环境，CoSyn 使用 Python 标准库，两者的命令见上面各自的案例页。

```powershell
$env:PYTHONUTF8 = '1'
$python = './工程案例/.venv/Scripts/python.exe'
$env:PYTHONPATH = (Resolve-Path '工程代码/DataFlow').Path
& $python '工程案例/DataFlow/run_text.py' '工程案例/DataFlow/文本复跑'
$model = './工程案例/.venv/models/SmolVLM-256M-Instruct'
& $python '工程案例/DataFlow/run_vision.py' '工程案例/DataFlow/图文复跑' $model
& $python '工程案例/DataFlow/run_vision.py' '工程案例/DataFlow/图文复跑2048' $model --longest-edge 2048

$env:PYTHONPATH = (Resolve-Path '工程代码/DataFlex/src').Path
& $python '工程案例/DataFlex/run_selector.py' '工程案例/DataFlex/复跑'

Remove-Item Env:PYTHONPATH
& $python '工程案例/Prep-Bench/run_workflow.py' '工程案例/Prep-Bench/复跑'
```

共用环境为 Python 3.11.16、PyTorch 2.6.0 CPU、Torchvision 0.21.0 CPU、NumPy 1.26.4、Pandas 2.3.3、Transformers 4.57.6 和 Accelerate 1.11.0。DataFlow 的首轮文本产物和 43 项测试使用 Python 3.11.16、Pandas 3.0.6，Prep-Bench 首轮使用 Python 3.12.15、Pandas 3.0.6。
