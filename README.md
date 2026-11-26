# Aoyuon-OCR 权重 v0.4

[李大霄视频日报](https://github.com/menghuanshiguang/lidaxiao-monitor) 使用的 OCR 识别模型权重。

**本仓库只发布权重。推理代码、训练脚本、训练数据与评测材料均不公开。**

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
  预处理：灰度 `p / 255`，再 `(x - 0.5) / 0.5`，值域 `[-1, 1]`。
- **输出**：`float32`，导出形状 `(T, 1, 2891)`；按 batch 取出后是 `(T, 2891)`，
  每步 2890 个字符类 + 1 个 blank。
- **解码**：CTC 贪心 —— 沿 T 取 argmax，去掉 blank（索引 0）与相邻重复，
  索引 `i` 查 `charset.txt` 的第 `i` 行（即 `charset[i - 1]`）。
- **精度**（上游评测值，本仓库不含评测脚本）：行级准确率 **93.33%**，CER **0.90%**。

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

## 来源

本权重由 **Xiaomi-OCR-0**（0.87B 视觉语言模型）蒸馏训练得到。

## 许可

MIT，见 [LICENSE](LICENSE)。
