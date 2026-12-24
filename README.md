# magika-mbt

用 MoonBit 识别文件类型：不看扩展名，读文件开头和结尾的内容来判断。移植自 Google 的 [Magika](https://github.com/google/magika)（模型 `standard_v3_3`）。

**状态：刚开始，MoonBit 代码还没写。**

## 要做到什么

- 一个 MoonBit 库和一个命令行工具，纯 MoonBit 推理，不依赖 ONNX Runtime。
- 同一批文件，结果和官方版逐个比，差异全部列出来。

## 怎么验证

`tools/reference.py` 用 NumPy 重写了一遍推理，并和官方 ONNX 模型逐个文件比对。它是写 MoonBit 版时的对照：每一层的结果都可以拿来比。

```bash
mkdir -p model
```

```bash
curl -L -o model/model.onnx https://raw.githubusercontent.com/google/magika/main/assets/models/standard_v3_3/model.onnx
```

```bash
curl -L -o model/config.min.json https://raw.githubusercontent.com/google/magika/main/assets/models/standard_v3_3/config.min.json
```

```bash
uv run --no-project --with onnx --with onnxruntime --with numpy python tools/reference.py --model model 文件或目录…
```

它只比模型的原始输出。官方版还有最低置信度、小文件和空文件等规则，这一层还没有比。

## 许可证

Apache-2.0。模型、标签和原始算法来自 Google Magika，同为 Apache-2.0。这不是 Google 的官方项目。
