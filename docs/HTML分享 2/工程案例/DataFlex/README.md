# DataFlex 训练期动态选样 / 领域配比 / 多模态加权重测

**实测日期**：2026 年 11 月 22 日  
**上游仓库与锁定版本**：[OpenDCAI/DataFlex](https://github.com/OpenDCAI/DataFlex/tree/9893aa8)（本地目录 [工程代码/DataFlex](https://github.com/OpenDCAI/DataFlex/tree/9893aa8736fdd8fbe4ae836adfab74f89ef1a193)，commit `9893aa8`，v1.1.0）  
**运行脚本与汇总产物**：[run_full_suite.py](run_full_suite.py) · [summary_all.json](重测结果/summary_all.json)（首轮最小选样验证保留在 [run_selector.py](run_selector.py) 与 [summary.json](实测/summary.json)）  
**使用数据**：全部源自仓库内置官方 Demo 数据（`alpaca_en_demo.json`、`alpaca_zh_demo.json`、`c4_demo.jsonl`、`wiki_demo.jsonl`、`mmfinereason_sft_demo.json` + `figures/`）及受控噪声对照。

---

## 四大原生组件 Good / Bad Case 实测汇总

### ① `LossSelector` vs `DeltaLossSelector`（真实梯度更新对照）
结果文件：[exp1_loss_vs_delta/result.json](重测结果/exp1_loss_vs_delta/result.json)

用可训练微型因果语言模型在 12 条样本（4 条简单模板 + 4 条官方 `alpaca_en_demo` 可学中等样本 + 4 条故意打乱目标标签的错标噪声）上先预热简单样本，再执行 10 步真实梯度更新并对比两种原生选择器：

- **实际 Loss 演化**：
  - `easy`（idx 0–3）：`delta_loss = -0.37`（已学会，无下降空间）
  - `learnable_medium`（idx 4–7）：`loss` 从 `9.52~10.74` 骤降至 `1.20~1.89`，**`delta_loss = +8.15 ~ +9.00`（稳居前 4）**
  - `mislabeled_noise`（idx 8–11）：`loss` 仍高居 `5.17~7.66`，`delta_loss = +2.90 ~ +5.88`（排第 5–8）
- **Good Case**：`DeltaLossSelector` 在早期窗口（`1/10`）精准选中 `[4, 5, 7, 6]`（**4/4 全部为真实可学样本**）。
- **Bad Cases（3 个实测边界）**：
  1. **`LossSelector(focus="high")` 被脏标签劫持**：直接选中 `[9, 10, 11, 8]`（**4/4 全部是错标噪声**），验证了静态高 Loss 选样容易反复学习脏标注。
  2. **`DeltaLossSelector` 滑动窗口漂移边界**：上游内置 sigmoid 滑动窗口在中后期（`2/3`）向右滑离排序头部、落入 `[3, 8)` 区间，反而选出 `[6, 9, 8, 0]`（含 **2/4 错标噪声 + 1 条简单样本**），说明该算法对 `window_size` 与训练总更新次数高度敏感。
  3. **缓存串池与全 `-100` 掩码（复现首轮结果）**：换候选池复用同 `step_id` 缓存返回越界旧索引；全掩码标签输出非法 JSON `NaN`。

### ② `ODMMixer`（多臂老虎机在线动态领域配比）
结果文件：[exp2_odm_mixer/result.json](重测结果/exp2_odm_mixer/result.json)

以官方 4 域（`wiki_demo`、`c4_demo`、`alpaca_en_demo`、`alpaca_zh_demo`）初始均匀 `[0.25, 0.25, 0.25, 0.25]` 跑 24 步在线更新：

- **Good Case（4 个正常收敛域）**：随高收益域逐步收敛，配比平滑调整至 `{'wiki_demo': 0.1266, 'c4_demo': 0.2305, 'alpaca_en_demo': 0.3399, 'alpaca_zh_demo': 0.3030}`，且探索下限防止低 Loss 域彻底饿死。
- **Bad Case（垃圾域劫持配比）**：将第 4 域替换为不可学乱码（Loss 恒定 `8.5`）后，`ODMMixer` 源码（`reward = batch_loss * reward_scale`）把持续高 Loss 当成高奖励，最终将 **62.2% 的总配比权重**倾斜给了这个垃圾域！说明使用 ODM 前必须先完成上游噪声清洗。

### ③ `tsds_Selector`（多样性概率抽样）
结果文件：[exp3_tsds_selector/result.json](重测结果/exp3_tsds_selector/result.json)

- **Good Case**：在“5 条同主题重复簇 + 5 条独立主题”的 `alpaca_en_demo` 池中，TSDS 降权重复簇后抽出的 4 条 `[6, 9, 8, 7]` 覆盖 **4/4 不同主题**。
- **Bad Cases**：`probs` 长度与数据集不匹配直接抛 `ValueError`；当非零概率样本数少于 `num_samples` 时直接抛 `ValueError: Fewer non-zero entries in p than size`（无平滑回退）。

### ④ `MultimodalDeltalossWeighter`（仓库新合入多模态视觉依赖重加权）
结果文件：[exp4_multimodal_deltaloss/result.json](重测结果/exp4_multimodal_deltaloss/result.json)

使用本地真实 **`SmolVLM-256M-Instruct`** 模型，在 2 条官方 **`mmfinereason_sft_demo.json`** 视觉推理样本 + 4 条对照样本上运行原生 `_refresh()`（计算 `delta = L(R|Q) - L(R|Q, I)`）：

| 样本 ID | 类别 | `L(Q, I)` | `L(Q)` 无图 | `delta` | 分配权重 | 判定 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `mmfinereason_0_geom` | 官方多模态几何推理 | `2.9014` | `3.0138` | `+0.1124` | `1.1447` | **Good**（看图降低 Loss，获上权） |
| `mmfinereason_1_science` | 官方多模态科学推理 | `2.2864` | `2.6359` | `+0.3495` | `1.1447` | **Good**（看图显著降低 Loss，获上权） |
| `visual_color_match` | 红图→`red` 强视觉题 | `8.6832` | `9.0559` | `+0.3727` | `1.1447` | **Good**（正 delta 最高） |
| `text_only_irrelevant_img` | 法国首都→`Paris` 配无关红图 | `5.7764` | `5.9532` | `+0.1767` | **`1.1447`** | **Bad（饱和压平）**：见下方说明 |
| `mismatched_label_noise` | 蓝图却错标 `red` | `11.6670` | `9.0559` | **`-2.6110`** | **`0.4211`** | **Good（精准降权！）**：加图后反而更矛盾，权重自动砍到 `0.42` |
| `all_masked_labels` | 标签全 `-100` | `None` | `None` | `None` | `1.0000` | 混在有效池里回退 1.0；**全池皆 NaN 时抛 `RuntimeError`** |

- **关键算法边界发现**：
  1. **极端负离群值导致正样本区分度被 `linupper` 压平**：由于 `mismatched_label_noise` 的 `delta = -2.611` 极大拉宽了 `hi - lo`，归一化后所有正 `delta` 样本全被 `min(x + delta, delta)` 顶到同一天花板 `1.1447`，导致视觉依赖很强的 `visual_color_match`（`+0.3727`）和图文无关的 `text_only_irrelevant_img`（`+0.1767`）拿到了完全一样的权重。生产环境需配合非零 `clip_quantile`（如默认 `0.01`）截断极端负值。
  2. **全掩码批次崩溃**：若某轮打分全为 `NaN`，`_score_to_weight` 调用 `torch.quantile(s[valid], ...)` 会直接抛出 `RuntimeError: quantile() input tensor must be non-empty`。

---

## 一键复跑命令

```powershell
& ".\工程案例\.venv\Scripts\python.exe" -X utf8 "工程案例\DataFlex\run_full_suite.py"
```
