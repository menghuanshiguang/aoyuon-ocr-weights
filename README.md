# Aoyuon-OCR 权重 v0.4

[李大霄视频日报](https://github.com/menghuanshiguang/lidaxiao-monitor) 使用的 OCR 识别模型权重。

**本仓库只发布权重与评测产物。推理代码、训练脚本、训练数据、评测脚本均不公开。**
评测数据见 [`EVAL.md`](EVAL.md) 与 `evidence/`。

## 文件清单

| 文件 | 大小 | 用途 |
|---|---|---|
| `model/model.onnx` | 19,935,906 B | int8 量化 ONNX 模型（CRNN + CTC），整帧输入，模型自带检测分行 |
| `model/charset.txt` | 11,396 B | 字符表，2890 行；**行序即类别索引 1..2890**（索引 0 是 CTC blank） |
| `model/config.json` | 81 B | `{"height": 48, "max_width": 640, "charset_size": 2890, "blank": 0}` |
| `model/VERSION` | 3 B | 版本号 `0.4` |

## 输入输出

- **输入**：`float32`，形状 `(1, 1, 48, W)` —— batch 1、1 通道灰度、高固定 48、宽动态
  （`W = round(w * 48 / h)`，夹在 8..640，并补齐到 8 的倍数）。
  IR 里第一维也是符号维（导出为 `batch`），上面按单张推理写成 `1`；通常每次喂一张即可。
  预处理：灰度 `p / 255`，再 `(x - 0.5) / 0.5`，值域 `[-1, 1]`。
- **输出**：`float32`，导出形状 `(T, 1, 2891)`；按 batch 取出后是 `(T, 2891)`，
  每步 2890 个字符类 + 1 个 blank。
- **解码**：CTC 贪心 —— 沿 T 取 argmax，去掉 blank（索引 0）与相邻重复，
  索引 `i` 查 `charset.txt` 的第 `i` 行（即 `charset[i - 1]`）。
- **精度**（v0.4 自测，口径是 **test 分片 8,346 行 / 87 视频**，不是全部 114,302 个样本）：
  行级完全命中 **93.33%**、CER **0.90%**；整帧端到端 93.36%。逐项数字与口径见 [`EVAL.md`](EVAL.md)。

## 加载示例

```python
import onnxruntime as ort, numpy as np
sess = ort.InferenceSession("model/model.onnx", providers=["CPUExecutionProvider"])
charset = open("model/charset.txt", encoding="utf-8").read().splitlines()   # 2890 行
img = np.zeros((1, 1, 48, 640), dtype=np.float32)   # 预处理后的灰度单行, 值域 [-1,1]
logits = sess.run(None, {sess.get_inputs()[0].name: img})[0][:, 0, :]       # (T, 2891)
ids = logits.argmax(-1)
keep = [i for j, i in enumerate(ids) if i != 0 and (j == 0 or i != ids[j - 1])]  # CTC 贪心
print("".join(charset[i - 1] for i in keep))        # blank = 0, 字符索引 = 行序 + 1
```

## 评测数据

- [`EVAL.md`](EVAL.md) —— 评估报告：0.1 → 0.4 各版本对照、口径说明、误差结构、未验证项、复现命令。
- `evidence/` —— 28 个逐项证据 JSON（`eval_all.json`、`eval_e2e_test.json`、`golden_test.jsonl`、
  `v10_error_breakdown.json`、`lat_affinity.json` 等），与评估报告各节引用一一对应。

报告数字均为**本机重新执行**得到，不是论文或第三方转引值。行级命中口径为 test 分片
（8,346 行 / 87 视频，与 0.3 逐字节相同，`md5 3e00318b…`），训练集与验证集不参与该指标。

## 来源

本权重由 **Xiaomi-OCR-0**（0.87B 视觉语言模型）蒸馏训练得到。

## 许可

MIT，见 [LICENSE](LICENSE)。
