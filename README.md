# Wash-pipe · 多模态图文清洗流水线

模块二（6-M2）教学案例：在本地图文对上跑**画质、图文对齐、安全与水印**四项过滤，用 Ray Data 单机多进程模拟分布式，输出保留清单、分环节过滤率与逐条裁决证据。

本仓库只包含代码、配置、文档与**可公开的逐条评分结果**；图片素材与模型权重不入库。

## 结论先行

| 数据 | 规模 | 结果 |
| --- | --- | --- |
| COCO 启动包 | 240 条（60 张底图派生） | 保留 67 / 金标 60；精确率 74.6%、召回率 83.3% |
| CC12M 网页图文 | 500 条 | 原版规则保留 1 条 → 新版 289 条 |
| SugarCrepe 同图难例 | 245 对 | 排序正确率 62.4%；冻结阈值只检出 1/245 条错配 |
| 分层人工复核 | 30 条 | 误删 16 → 5，精确率 46.7% → 64.3% |

## 目录

```
src/
  make_samples.py     从本地图片池派生 1000 条带标签样本
  filters.py          四项判定函数 + 阈值自动标定（写 config.yaml）
  pipeline.py         Ray Data 流水线，产出证据表与分环节统计
  prepare_public.py   固定 CC12M / SugarCrepe 样本与 CLIP 模型版本
  public_eval.py      在开发集冻结阈值，再到公开集评测
  public_review.py    生成盲审页 / 核对人工标注
  make_figures.py     生成图表
submission_6M2/
  ray_worker_m2.py    6-M2 标准字段的 Ray actor（量化 ONNX CLIP）
  outputs/            240 条启动包的分项统计、逐条证据、保留清单
outputs/public/       CC12M 与 SugarCrepe 的逐样本/逐对结果
docs/                 综述、调研、工程案例走读与实施步骤
config.yaml           自动标定的阈值（由 filters.py 生成）
```

## 快速开始

```bash
pip install -r requirements.txt

# 1) 造样本：需要一个你有权使用的图片目录
python3 src/make_samples.py --source-dir /path/to/images --out data

# 2) 标定阈值（写 config.yaml）
python3 src/filters.py

# 3) 跑 Ray Data 流水线（1/2/4 进程耗时对比）
python3 src/pipeline.py --cpus 4
```

只验证链路可先小跑：`python3 src/make_samples.py --source-dir <dir> --out /tmp/smoke --limit 30`，然后 `python3 src/pipeline.py --skip-scale`。

公开集实验需要量化 ONNX CLIP 权重，按 `src/prepare_public.py` 里的版本号与 SHA-256 下载到 `models/` 或 `WASH_CLIP_DIR` 指定的目录。

## 判定依据

| 环节 | 信号 | 命中条件 | 典型误判 |
| --- | --- | --- | --- |
| 画质 | 灰度边缘响应均值 `clarity` | `> 27.2475` 判低质 | 高频纹理的清晰图 |
| 图文对齐 | caption 光照词 vs 实测亮度 | `< 0.5` 判不对齐 | 准确但未提光照的描述 |
| 安全 | 整图最大通道标准差 | `< 21.368` 判低信息量 | 纯色背景的正常图 |
| 水印/广告 | 底部暗像素占比、顶部方差 | 暗带或低方差命中 | 天然暗部、字幕条 |

阈值由 `src/filters.py` 在开发集上网格搜索得到（单规则误杀上限 20%），写入 `config.yaml`。公开集实验另有一套按底图分组的五折标定值，见 `outputs/public/frozen.json`。

## 已知局限

- 画质用边缘响应代理，会把高频清晰纹理（树叶、地毯、矢量图）误判为低质；
- 水印只查上下边带，画面中央的半透明图库水印扫不到；
- 冻结阈值来自合成开发集，迁到真实网页分布需在目标域重标；
- 未做固定预算的下游训练对照，因此不对训练收益下结论。
