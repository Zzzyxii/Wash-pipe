# data/（不入库）

图片素材与派生样本不入库。按 README 的快速开始用 `src/make_samples.py --source-dir <图片目录>` 在本地生成：

```
data/
  base/           200 张 256×256 干净底图副本
  images/         1000 张派生样本图
  manifest.jsonl  每行的 caption / 标准答案 / 应命中环节
  summary.json    类别配额与运行信息
```

公开集样本由 `src/prepare_public.py cc12m|sugarcrepe|models` 下载到 `data/public/`。
