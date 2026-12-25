# magika-mbt

用 MoonBit 识别文件类型：不看扩展名，只读内容，认 214 类（代码、文档、图片、压缩包、可执行文件等）。移植自 Google 的 [Magika](https://github.com/google/magika)，模型和结果对齐官方 Python 包 magika 1.0.3（`standard_v3_3`）。

模型推理是纯 MoonBit 写的，权重编在包里：不需要 ONNX Runtime，不需要另外下载模型，装好就是一个约 4.6 MB 的程序。

它解决的问题：上传的文件没有扩展名或扩展名是错的，要按内容决定交给哪个解析器、高亮规则或安全检查。靠文件头的办法认不出源代码、配置、日志这类纯文本。

## 安装

要先装好 [MoonBit 工具链](https://www.moonbitlang.com/download/) 和 C 编译器。

```bash
git clone https://github.com/skitse/magika-mbt
cd magika-mbt
moon update
moon install ./cmd/magika
```

程序装到 `~/.moon/bin/magika`。官方 Magika 的命令也叫 `magika`，两个都装时注意顺序。

## 用法

```bash
magika 文件或目录…
magika -r 目录            # 递归识别目录里的文件
cat 文件 | magika -       # 读标准输入
magika --jsonl 文件…      # 机器可读
```

真实输出（在本仓库里跑）：

```console
$ magika -s README.md LICENSE tools/reference.py magika.mbt .github/workflows/ci.yml nn
README.md: Markdown document (text) 99%
LICENSE: Generic text document (text) 99%
tools/reference.py: Python source (code) 99%
magika.mbt: Rust source (code) 66%
.github/workflows/ci.yml: YAML source (code) 98%
nn: A directory (inode) 100%
$ magika -r -l feature/internal
feature/internal/window/moon.pkg: txt
feature/internal/window/pkg.generated.mbti: txt [Low-confidence model best-guess: Rust source (code), score=0.345]
feature/internal/window/window.mbt: rust
$ magika --jsonl tools/ci.sh
{"path":"tools/ci.sh","result":{"status":"ok","value":{"dl":{"description":"Shell script","extensions":["sh"],"group":"code","is_text":true,"label":"shell","mime_type":"text/x-shellscript"},"output":{"description":"Shell script","extensions":["sh"],"group":"code","is_text":true,"label":"shell","mime_type":"text/x-shellscript"},"score":0.9990000128746033}}}
```

`magika.mbt` 被认成 Rust：模型的 214 类里没有 MoonBit，官方也给同样的结果。

## 当库用

只有一个函数：

```moonbit
let result = @magika.identify(content) // content 是 BytesView
result.output.label       // "shell"
result.output.description // "Shell script"
result.score              // Float
```

- 只用到开头和结尾各 4096 字节。超过 8192 字节的文件，把这两块接起来传入，结果不变。
- `mode=` 可选 `HighConfidence`（默认）、`MediumConfidence`、`BestGuess`，含义同官方。
- `result.dl` 是模型原本给的类别，`result.output` 是过了阈值和改写规则之后该报给用户的类别。

可以直接运行的示例在 [`examples/identify`](examples/identify/main.mbt)：

```console
$ moon run --release examples/identify
python: python, Python source, score 0.9997634
json: json, JSON document, score 0.8023029
shell: shell, Shell script, score 0.9996865
png header: png, PNG image, score 0.81262267
empty: empty, Empty file, score 1
```

还没发布到 mooncakes.io。在自己的工程里用，先把本仓库克隆到工程旁边（目录名 `magika`），用工作区引进来：`app/moon.mod` 里 `import { "skitse/magika@0.1.0" }`，`app/moon.pkg` 里 `import { "skitse/magika" }`，然后

```bash
moon work init magika app
moon run --release --target native app
```

## 和官方命令行的对应

| 有 | 说明 |
|---|---|
| 文件、目录、`-` | 目录不加 `-r` 时报“目录”；`-` 只能出现一次 |
| `-r`、`--no-dereference` | 顺序和官方一样 |
| `-i`、`-l`、`-s`、`--format` | 占位符 `%p %l %d %g %m %e %s %S %b %%` 全部支持 |
| `--json`、`--jsonl` | 字段、键顺序、缩进和官方一样 |
| `--colors`、`--no-colors` | 认 `NO_COLOR`、`CLICOLOR`、`CLICOLOR_FORCE`、`COLORTERM` |
| 退出码 | 有读不了的文件是 1，用法错误是 2 |

和官方不一样的：

- 多了 `--prediction-mode high_confidence|medium_confidence|best_guess`，官方命令行没有这个参数。
- `--help`、`--version` 和用法错误的提示文字不同。
- 没做官方隐藏的性能参数（`--batch-size`、`--num-tasks`、`--intra-threads` 等）。
- 管道、设备、套接字直接按空文件报，不打开。官方打开管道时会一直等写入方。

读不了的文件和官方一样单独报错，不影响其余文件：

```text
missing: No such file or directory (os error 2) (error)
```

## 和官方比对过什么

下面都在 CI 里跑，官方数据现场下载，对照版本是 magika 1.0.3。

| 比什么 | 条数 | 结果 |
|---|---|---|
| 官方取特征样例 | 9261 | 全部一致 |
| 官方标准答案，走命令行程序（按路径 207、按内容 141，含三种置信模式） | 348 | 类别、改写原因全部一致，分数在三位小数上一致 |
| 真实文件（两个仓库、Python 库、`/usr` 下抽样），对官方命令行和 Python 包 | 468 | 类别全部一致；个别文件分数在第三位小数上差 1 |
| 目录、软链接、权限、管道、3 GB 大文件、各种参数组合 | 64 项 | 一致；个别文件分数在第三位小数上差 1 |
| 每一类在阈值两侧、并列最大 | 2126 | 全部一致 |
| 随机边角内容（取特征和小文件规则） | 3046 | 全部一致 |

第三位小数的差别来自浮点运算顺序：分数截到三位小数输出，恰好压在截断线上时末位会差 1。压线的是哪个文件，随运行机器的处理器略有不同。

检查本身也查过：CI 每次故意改坏若干处代码（读错结尾块、置信模式没传下去、阈值改错等），确认比对会报错。

自己跑：装好 MoonBit 和 Python 3 后，用普通用户运行 `bash tools/ci.sh`。`tools/reference.py` 是用 NumPy 写的对照版。

## 速度

GitHub Actions 的 `ubuntu-latest`（4 核虚拟机），release 构建。处理器每次不固定，所以是范围。

| | 本项目 | 官方命令行 1.0.3 |
|---|---|---|
| 识别一个小文件（含启动和装权重） | 0.12–0.19 s | 0.04–0.05 s |
| 一次识别 468 个文件 | 54–86 s | 0.9–2.4 s |

官方用 ONNX Runtime 并用上全部核心，批量时比本项目快几十倍。本项目单线程，每个进模型的文件约 0.12–0.18 s，时间几乎都在卷积上。识别 3 GB 的文件内存峰值约 88 MB。

## 已知限制

- 批量慢，见上。成千上万个文件的目录不适合用它。
- 内容高度重复时（一长串同一两个符号），分数受浮点运算顺序影响更大。用 NumPy 对照版和官方做 1.8 万条随机边角内容比对，分数最大差 0.0015，有 1 条两类几乎并列、判得不同。MoonBit 版没做过这么大规模的随机比对。
- 只在 Linux x86-64 上测过。命令行工具只支持 native；`identify` 只在 native 上测过（单独的推理包 `nn` 另外在 wasm-gc、js 上比过）。
- 文件名不是合法 UTF-8 的情况没处理，也没测。
- 模型只认它训练过的 214 类。

## 代码在哪

| 目录 | 内容 |
|---|---|
| `magika.mbt` | 对外的 `identify` |
| `feature/` | 取特征、阈值和改写规则；`types_gen.mbt` 由官方配置生成 |
| `nn/` | 模型推理和权重，见 [nn/README.mbt.md](nn/README.mbt.md) |
| `cmd/magika/`、`internal/report/` | 命令行工具：读文件、排输出 |
| `tools/` | 生成脚本和比对检查 |

依赖：`moonbitlang/core`，命令行工具另用官方的 [`moonbitlang/async`](https://github.com/moonbitlang/async)（读文件和目录）。

## 许可证和出处

Apache-2.0。模型权重、类别表、取特征和判定规则来自 Google Magika（Apache-2.0，Copyright Google LLC）；命令行的参数、输出格式和颜色照它的 `rust/cli`。代码是用 MoonBit 重写的。这不是 Google 的官方项目。
