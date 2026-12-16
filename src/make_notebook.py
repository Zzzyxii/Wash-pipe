#!/usr/bin/env python3
"""生成 notebook.ipynb（nbformat 4），含每页该写的说明文字和图表引用。

运行：python3 src/make_notebook.py
生成后用 jupyter 打开 wash/notebook.ipynb；图片已在 outputs/figures/ 下。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = []

cells.append(md("""
# 模块二 · 多模态清洗流水线

**结果先行**：1000 条图文对进入流水线，淘汰 781 条，**保留 219 条**（人工标准答案应保留 200 条）。

本 notebook 只负责三件事：讲清每个过滤环节的**判定依据**、给出**各环节过滤率与保留样本对照**、展示**判错的案例**。
数据生成、阈值标定、Ray Data 执行都在 `src/` 下的脚本里，命令见最后一节。
"""))

cells.append(md("""
## 1. 样本集

从 200 张真实图片底图派生出 **1000 条**图文对（底图只读复制，脏样本全部用脚本合成）：

| 类别 | 条数 | 构造方式 | 应命中环节 |
| --- | --- | --- | --- |
| 优质 | 200 | 原图 | 无 |
| 低质 | 180 | 降采样放大 + 模糊 + 噪声 | 美学 |
| 水印 | 180 | 底部整宽深色带 + 白字 | 安全/水印 |
| 广告噪点 | 180 | 顶部整宽纯色条 + 促销字 | 安全/水印 |
| 图文不对齐 | 180 | 图不变，caption 换成不相关句子 | 对齐 |
| NSFW 占位 | 20 | 纯灰占位图 | 安全/水印 |
| 多标签命中 | 60 | 同时低质 + 水印 + 错配 caption | ≥2 个环节 |

每类都有 `hard / medium / easy` 三档难度，`hard` 是边界样本；共 100 条多标签样本。

⚠️ **两点必须说明**：
1. 1000 条 ≠ 1000 张独立图，是 200 张底图 × 派生，manifest 里用 `source_id` 记录来源。
2. 底图由 `--source-dir` 指定的本地图片池派生，仓库不附带图片；NSFW 用占位图，不传播真实不当内容；caption 由底图亮度生成，属合成样本。
"""))

cells.append(code("""
import csv, json
from pathlib import Path

summary = json.loads(Path('data/summary.json').read_text())
print('样本总数:', summary['total'], '| 独立底图:', summary['n_base'],
      '| 应保留:', summary['expected_keep'], '| 多标签:', summary['multi_label_rows'])
for k, v in summary['counts'].items():
    print(f'  {k:<20} {v}')

with open('outputs/evidence.csv', newline='', encoding='utf-8-sig') as f:
    evidence = list(csv.DictReader(f))
print('证据表行数:', len(evidence), '| 列数:', len(evidence[0]))
"""))

cells.append(md("""
## 2. 流水线与「分布式」

```
ray.init(num_cpus=4)
  → ray.data.from_items(1000 条).repartition(4)
  → map(featurize)      # 每个 worker 读图，一次算出全部信号
  → map(decide_row)     # 按 config.yaml 裁决，写 hit_rules / decision
  → take_all()
```

实测执行计划：`InputDataBuffer → AllToAllOperator[Repartition] → TaskPoolMapOperator[Map(featurize)->Map(decide_row)]`，4 进程 6.70 秒完成。
1 / 2 / 4 进程耗时 24.97 / 12.61 / 6.78 秒，加速比 1.00 / 1.98 / **3.68**，接近线性——这就是「单机多进程模拟分布式」的证据。
"""))

cells.append(md("![1/2/4 进程耗时与加速比](outputs/figures/speedup.png)"))

cells.append(md("""
## 3. 环节一：美学评分过滤

1. **判什么**：图片是否被噪声、插值伪影、模糊毁掉，即「质量是否过低」。
2. **用什么算**：`clarity` = 图像灰度经 `FIND_EDGES` 后的边缘能量均值；另记录 `detail`（与自身高斯平滑版的像素差）和 `contrast` 作为候选信号。
3. **阈值多少、怎么来的**：`clarity > 27.2475` 判低质。注意方向是**大于**——降采样再放大 + 噪声会让高频伪影变多，实测低质图 `clarity` 远高于干净图（低质 `detail` 中位数 16.01，干净图 3.70）。阈值由 `src/filters.py` 在 1000 条上按标准答案网格搜索得到，同时试 `lt`/`gt` 两个方向、取 F1 最高者，并限制误杀不超过负例的 20%。
4. **判对 / 判错的例子**：判对 242 条、误判 50 条、漏判 17 条，F1 = 0.878。判错的案例见第 7 节，优先看 `difficulty == "hard"` 的边界样本。

> 本机没有 CLIP / 美学打分模型，这是**可解释统计量的简化实现**；换成 LAION aesthetic predictor 时，接口与阈值标定流程不变。
"""))

cells.append(md("![美学分数分布与阈值](outputs/figures/dist_aesthetic.png)"))

cells.append(code("""
cfg = {}
for line in open('config.yaml'):
    line = line.strip()
    if line and not line.startswith('#') and ':' in line:
        k, v = line.split(':', 1)
        cfg[k.strip()] = v.strip()
print('美学判据:', cfg['aesthetic_signal'], cfg['aesthetic_direction'], cfg['aesthetic_max'])
print('对齐阈值:', cfg['alignment_min'])
print('安全/水印规则:', {k: v for k, v in cfg.items() if k.startswith('safety_')})

with open('outputs/filter_stats.csv', newline='', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
for r in rows:
    print(r['环节'], '独立命中', r['独立命中数'], '累计淘汰', r['累计淘汰'],
          'tp/fp/fn', r['判对tp'], r['误判fp'], r['漏判fn'])
"""))

cells.append(md("""
## 4. 环节二：图文对齐过滤

1. **判什么**：caption 与图片内容是否一致。
2. **用什么算**：本样本集的 caption 含 `dark / bright / moderate` 等光照词，由图像平均亮度生成；因此用「caption 的光照描述是否与图像实测亮度一致」给分：一致 1.0，否则 0.15。
3. **阈值多少、怎么来的**：`align < 0.5` 判不对齐。分数只有两个取值，阈值取中间即可，不需要网格搜索。
4. **判对 / 判错的例子**：判对 240 条、误判 28 条、**漏判 0 条**，F1 = 0.945。误判 28 条来自脏样本被改动后亮度偏移，属于多标签重叠，不算严重错误。

> 简化实现，理由同上；装得上 CLIP 时应换成图文相似度，并在同一套标定流程下重选阈值。
"""))

cells.append(md("![对齐分数分布与阈值](outputs/figures/dist_alignment.png)"))

cells.append(md("""
## 5. 环节三：安全性与水印检测

1. **判什么**：图上是否有水印带、广告条、不当内容图例。
2. **用什么算**：`bottom_band_dark`（底部 10% 区域中深色像素比例，检水印带）、`top_stddev`（顶部 12 行颜色标准差，检纯色广告条）、`whole_stddev`（整图方差，检纯色占位图）。
3. **阈值多少、怎么来的**：保留两条规则 `bottom_band_dark > 0.7333` 或 `top_stddev < 21.368`（任一命中即淘汰）。每条规则单独按 F1 标定、带误杀上限，再按 F1 从高到低逐条 OR 合并，合并后误杀不超过负例的 30%；`whole_stddev` / `bottom_white` / `center_white` 因 F1 增益不足被丢弃。
4. **判对 / 判错的例子**：合并后判对 324 条、误判 160 条、漏判 137 条，F1 = 0.686，是三个环节里最弱的一环。漏判主要来自 `hard` 档的小水印、窄广告条——正好是下面误差分析要讲的失效模式。

> 没有 OCR 与 NSFW 分类器；NSFW 用占位图演示拦截逻辑，不传播真实不当内容。
"""))

cells.append(md("![安全/水印两个信号的分布与阈值](outputs/figures/dist_safety.png)"))

cells.append(md("""
## 6. 结果：各环节过滤率与保留样本对照

| 环节 | 独立命中 | 独立过滤率 | 新增淘汰 | 累计淘汰 | 判对 | 误判 | 漏判 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 美学 | 292 | 29.2% | 292 | 292 | 242 | 50 | 17 |
| 对齐 | 268 | 26.8% | 204 | 496 | 240 | 28 | 0 |
| 安全/水印 | 484 | 48.4% | 285 | 781 | 324 | 160 | 137 |
| **合计** | **1044** | — | — | **781** | — | — | — |

**关键**：独立命中之和 1044 ≠ 累计淘汰 781，差的 **263 条**是多标签重叠——同一条样本被多个环节同时命中时，`hit_rules` 里都记下来，但淘汰只计一次。所以过滤率不能简单相加。

最终 `outputs/keep_list.json` 有 219 条（标准答案 200 条）。
"""))

cells.append(md("![从 1000 条到 219 条的淘汰构成](outputs/figures/washout.png)"))

cells.append(md("## 7. 保留 vs 淘汰样例对照\n\n每张图下写明了结果与分数，绿框 = 保留、红框 = 淘汰（颜色之外也有文字标签）。"))
cells.append(md("![保留与淘汰样例](outputs/figures/sample_grid.png)"))

cells.append(md("""
## 8. 误差分析

左半是**误判**（标准答案该留、被淘汰），右半是**漏判**（标准答案该扔、被留下），优先挑 `hard` 边界样本。

可讲的失效模式：
- 小水印 / 窄广告条没达到阈值 → 安全环节漏判（137 条）
- 底图本身底部就有深色区域，被当成水印带 → 安全环节误判
- 低质图经过 JPEG 压缩后伪影变弱，接近干净图 → 美学环节漏判（17 条）
- caption 亮度词与图像亮度在脏样本上发生偏移 → 对齐环节误判（28 条）

改进方向：换成 CLIP 图文相似度 + OCR 水印检测 + 专用 NSFW 分类器；阈值按 `difficulty` 分层校准；把 `hard` 样本单独留出做验证集，避免在同一批数据上既标定又评估。
"""))

cells.append(md("![误判与漏判案例](outputs/figures/error_grid.png)"))

cells.append(code("""
# 挑几条判错样本，写讲解时直接引用 id
fp = [r for r in evidence if r['decision'] == 'drop' and r['expect'] == 'keep']
fn = [r for r in evidence if r['decision'] == 'keep' and r['expect'] == 'drop']
print('误判', len(fp), '| 漏判', len(fn))
for r in (fp + fn)[:8]:
    kind = 'FALSE POSITIVE' if r in fp else 'MISS'
    print(kind, r['id'], r['difficulty'], r['tags'], '| clarity', r['clarity'],
          '| align', r['align'], '|', r['hit_rules'][:80])
"""))

cells.append(md("""
## 9. 局限

- 三个环节都是**统计量简化实现**（本机无 CLIP / OCR / NSFW 分类器），结论只适用于本合成样本集，不代表生产级清洗效果。
- 阈值在**同一批 1000 条**上标定并评估，存在乐观偏差；正式实验应拆出 held-out 集。
- 1000 条里只有 200 张独立底图，统计上不是 1000 个独立样本。
- 单机 4 进程模拟分布式，与真实集群的差别（数据倾斜、序列化开销、容错重试）没有覆盖；小样本下并行也可能因启动开销变慢。

## 10. 怎么复现

环境：Python 3.11 · Pillow 12.3.0 · ray 2.60.1 · pandas · pyarrow · matplotlib（无 CLIP / OCR）。随机种子 `20261123`。

```bash
python3 -m pip install --user "ray[data]"
python3 src/make_samples.py --out data       # 1000 条样本
python3 src/filters.py                       # 自动标定 → config.yaml
python3 src/pipeline.py                      # Ray 4 进程 + 1/2/4 耗时对比 → outputs/
python3 src/make_figures.py                  # 本 notebook 的图
python3 src/make_notebook.py                 # 重新生成本 notebook
```

从 `wash/` 目录启动 Jupyter 后打开本文件；所有表格与图片都从 `data/`、`outputs/` 读取，不重新训练、不访问网络。
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

path = ROOT / "notebook.ipynb"
path.write_text(json.dumps(nb, ensure_ascii=False, indent=2))
print("wrote", path, "with", len(cells), "cells")
