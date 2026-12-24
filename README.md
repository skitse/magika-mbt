# magika-mbt

用 MoonBit 识别文件类型：不看扩展名，读文件开头和结尾的内容来判断。移植自 Google 的 [Magika](https://github.com/google/magika)（模型 `standard_v3_3`）。

**状态：Python 对照版已和官方标准答案对上，MoonBit 代码还没写。**

## 要做到什么

- 一个 MoonBit 库和一个命令行工具，纯 MoonBit 推理，不依赖 ONNX Runtime。
- 对照版本固定为官方 Python 包 magika 1.0.3（模型 `standard_v3_3`）。2.0 的预发布版在模型之外加了很多原生规则，不在本项目范围内。

## 验收条件

1. 取特征：官方仓库里的 9261 条样例，逐个字节一致。
2. 识别结果：官方仓库里 `standard_v3_3` 的标准答案（按内容、按路径两组，三种置信度模式）类别和改写原因全部一致，分数差不超过 0.0001。
3. 边角内容（空文件、不足 8 字节、大段空白、不是 UTF-8）：随机生成，和官方包比，类别和改写原因一致。
4. 别人能照本页在干净环境里装好、跑通。
5. 写明加载模型和识别一个文件各要多久、在什么机器上量的。

## 怎么验证

`tools/reference.py` 用 NumPy 重写了完整的识别流程，是写 MoonBit 版时的对照。目前只有这个 Python 对照版，MoonBit 代码还没写。

先下载模型和官方仓库的对应版本：

```bash
mkdir -p model
```

```bash
curl -L -o model/model.onnx https://raw.githubusercontent.com/google/magika/python-v1.0.3/assets/models/standard_v3_3/model.onnx
```

```bash
curl -L -o model/config.min.json https://raw.githubusercontent.com/google/magika/python-v1.0.3/assets/models/standard_v3_3/config.min.json
```

```bash
curl -L -o model/content_types_kb.min.json https://raw.githubusercontent.com/google/magika/python-v1.0.3/assets/content_types_kb.min.json
```

```bash
git clone --depth 1 --branch python-v1.0.3 https://github.com/google/magika ../magika-1.0.3
```

和官方标准答案比：

```bash
uv run --no-project --with onnx --with numpy python tools/reference.py --model model --golden ../magika-1.0.3
```

模型原始输出和官方 ONNX 模型比：

```bash
uv run --no-project --with onnx --with onnxruntime --with numpy python tools/reference.py --model model 文件或目录…
```

随机边角内容和官方包比：

```bash
uv run --no-project --with magika==1.0.3 --with onnx --with numpy python tools/fuzz_official.py --model model
```

## 已知差异

内容高度重复时（比如一长串同一两个符号），模型第一层归一化的方差很小，分数受浮点运算顺序影响：

- 三组随机比对（种子 0、7、123，各 6000 条）里，最大分数差 0.0015。
- 有 1 条类别不同（种子 123，第 1201 条）：官方模型给 `javabytecode` 和 `twig` 的分数到小数点后五位都是 0.13291，两边排出的第一名不一样。
- 分数正好贴着阈值的文件，理论上可能判得不一样。

所以验收条件第 3 条目前是 18000 条里 17999 条一致。

## 许可证

Apache-2.0。模型、标签和原始算法来自 Google Magika，同为 Apache-2.0。这不是 Google 的官方项目。
