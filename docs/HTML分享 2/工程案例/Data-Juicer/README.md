# Data-Juicer 图像宽高筛选实测

一张 32×48 的纯蓝图，问“图片是什么颜色？”，答案“蓝色”有清楚的图像依据。要求每张图至少 64×64 时，这条被剔除；把宽和高的下限降至 32 像素，它恢复了。另一条用 128×128 的纯红图、答案却写“蓝色”，两组规则都放行。宽高筛选适合查素材规格，训练问答还需要核对图片和答案。[小蓝图](images/blue_32.png) · [红图](images/red_128.png) · [逐条判定](实测/all_64_review.jsonl)

## 输入与人工判据

2026 年 11 月 22 日在 Windows、Python 3.11.16、CPU 上运行。8 条问答均为专门构造的测试输入，使用 4 张 PNG。逐张查看图片，核对全部 8 条的问答字段和图文内容。判据为图片齐全、问题可从图中回答、所填答案正确，多图问题还要能从每张相关图片取得依据。按此口径有 4 条应留、4 条应剔除。每条输入的编号与人工标签分别保存，算子运行时只读取图像字段。[输入](input.jsonl) · [人工判据](human_review.jsonl) · [全部原图](images)

## 三次实跑

上游 `image_shape_filter` 先解码原图，记录每张图的像素宽高，再用配置决定是否保留整条样本。下限含边界。`all` 要求每张图都达标，`any` 要求至少一张达标。上游对空图片列表直接返回保留。驱动脚本调用同一份上游算子的 `compute_stats` 和 `process`，每组都从原始 8 条重新运行。下表按人工判据统计，缺图和错答在本图文任务中都应剔除。[官方算子源码](https://github.com/datajuicer/data-juicer/blob/5ac35f40ddad2d6d35a6df01d96b8b64084572bf/data_juicer/ops/filter/image_shape_filter.py) · [筛选前的原生统计](实测/stats.jsonl)

| 宽、高下限和策略 | 保留 | 正确保留 | 正确剔除 | 误杀 | 漏筛 | 输出 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 64，全部图片 | 4/8 | 2 | 2 | 2 | 2 | [判定](实测/all_64_review.jsonl) · [保留样本](实测/all_64_retained.jsonl) |
| 32，全部图片 | 6/8 | 4 | 2 | 0 | 2 | [判定](实测/all_32_review.jsonl) · [保留样本](实测/all_32_retained.jsonl) |
| 64，任一图片 | 6/8 | 3 | 1 | 1 | 3 | [判定](实测/any_64_review.jsonl) · [保留样本](实测/any_64_retained.jsonl) |

- **正确保留与剔除。** 64×64 的蓝图刚好达到下限，三次都留下。1×1 的白图配“图中有猫”三次都被剔除。触发筛除的是单像素尺寸。查动物是否存在需要内容核对。[边界蓝图](images/blue_64.png) · [白色单像素](images/white_1.png)
- **误杀。** 64 像素的 `all` 策略同时剔除了 32×48 的蓝图和包含该图的正确双图问答。将下限降为 32 后，两条均保留。
- **漏筛。** 三组都保留了“红图写蓝”和完全缺图的颜色题。缺图记录的宽、高统计都是空数组。双图“红色方块＋白色单像素”回答“红色、猫”，64 像素 `all` 将它剔除，改用 `any` 后仅凭第一张图达标就留下了整条。

可以复用宽高统计定位不合规格的素材。用于图文问答时，应另外核实图片存在且能打开，再依题目核对答案。32 与 64 用来观察这些构造样本的去留；生产阈值需要在目标数据上按任务选择。[汇总结果](实测/summary.jsonl)

## 复现

使用官方默认分支的浅克隆。2026 年 11 月 22 日核对的本地与远端 HEAD 均为 `5ac35f40ddad2d6d35a6df01d96b8b64084572bf`，源码版本为 1.6.2。解码、尺寸统计、判断和多图策略来自上游；本地脚本负责生成色块、构造输入批次、对照人工判据并落盘。运行范围为单个宽高算子，使用 Hugging Face Dataset 的批量 map/filter 接口、单进程、无模型。[上游版本](https://github.com/datajuicer/data-juicer/tree/5ac35f40ddad2d6d35a6df01d96b8b64084572bf) · [本地源码](https://github.com/datajuicer/data-juicer/tree/5ac35f40ddad2d6d35a6df01d96b8b64084572bf) · [运行脚本](run_filter.py)

从项目根目录运行。现有独立环境可直接执行最后两行。新环境使用 Python 3.11，依赖清单固定本次使用的上游基础包、图像读取启动依赖及 Arrow 版本。当前环境含 datasets 5.2.0、Pillow 12.3.0、pyarrow 26.0.1、NumPy 2.4.6。[依赖清单](requirements.txt) · [实际运行日志](实测/run.log)

```powershell
py -3.11 -m venv "工程案例/Data-Juicer/.venv"
& "工程案例/Data-Juicer/.venv/Scripts/python.exe" -m pip install -r "工程案例/Data-Juicer/requirements.txt"
$env:PYTHONUTF8 = "1"
& "工程案例/Data-Juicer/.venv/Scripts/python.exe" "工程案例/Data-Juicer/run_filter.py"
```
