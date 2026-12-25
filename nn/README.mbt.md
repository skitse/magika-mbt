# nn：模型推理

纯 MoonBit 跑 Magika 的 `standard_v3_3` 模型，32 位浮点。权重编在包里，装上就能用，不用另外下载模型。

## 接口

| 名字 | 说明 |
|---|---|
| `INPUT_LEN` | 2048，输入的编号个数 |
| `CLASS_COUNT` | 214，输出的类别个数 |
| `Model::load()` | 装载内置权重。装一次，反复用 |
| `Model::predict(tokens)` | 每一类的概率 |

- `tokens` 是 `ArrayView[Int]`，`Array[Int]` 和 `FixedArray[Int]` 都能直接传：开头 1024 个接结尾 1024 个，每个是 0 到 255 的字节值，256 表示补位。长度或取值不对直接中止。
- 返回的 `Array[Float]` 长 214，下标对应官方 `config.min.json` 里的 `target_labels_space`。
- 这个包只管算。取特征、类别名、阈值、空文件和小文件的处理都不在这里。

```mbt check
///|
test "example" {
  let model = @nn.Model::load()
  let tokens = Array::make(@nn.INPUT_LEN, 256)
  tokens[0] = 35
  tokens[1] = 33
  let probabilities = model.predict(tokens)
  assert_eq(probabilities.length(), @nn.CLASS_COUNT)
}
```

## 权重怎么打包的

`weights.mbt` 由 `tools/nn_gen.py` 从官方 `model.onnx` 生成，写成 `Bytes` 字面量，不要手改。检查时会重新生成一遍，逐字节比。

用约 3.1 MB 的同量数据试过四种写法（GitHub Actions，moonc v1.0.0-rc3，2026-12-24）：

| 写法 | 源码 | 源码压缩后 | native release 编译 | 编译内存峰值 | 装载 | 备注 |
|---|---|---|---|---|---|---|
| `Bytes` 字面量 | 12.6 MB | 4.0 MB | 6.8 s | 0.9 GB | 8 ms | 选它 |
| base64 字符串 | 4.4 MB | 3.2 MB | 11.1 s | 1.6 GB | 43 ms | 产物大一倍多 |
| `UInt` 数组字面量 | 9.6 MB | 4.0 MB | 5.7 s | 0.6 GB | 3 ms | wasm-gc 产物加载失败 |
| `Byte` 数组字面量 | 19.4 MB | 4.5 MB | 9.3 s | 1.1 GB | 4 ms | `moon check` 要 1.6 GB 内存 |

`Bytes` 字面量的 `moon check` 和调试构建分别只要 0.7 s 和 1.4 s（约 0.16 GB 内存），日常开发感觉不到它；三个后端都能用。

## 耗时

GitHub Actions 的 `ubuntu-latest`（4 核，虚拟机），release 构建，单线程。不同批次分到的处理器不同，推理时间能差四成。

| 后端 | 装载 | 推理一个文件 | 处理器 |
|---|---|---|---|
| native | 10 ms | 175 ms（最慢 220 ms） | AMD EPYC 7763 |
| native | — | 125 ms | AMD EPYC 9V45 |
| wasm-gc | 9 ms | 135 ms | AMD EPYC 7763 |
| js | 320 ms | 500 ms | AMD EPYC 7763 |
| native | 7 ms | 178 ms（最慢 219 ms） | Intel Xeon Platinum 8573C |

打包后的整个模块（`moon package`）约 4.3 MB。mooncakes.io 的包大小上限没查到。检查里会把这个包解开，在一个没有模型文件的独立工程里编译运行一次。

时间几乎都花在卷积上（约 3.3 亿次乘加）。还没用 SIMD：`moonbitlang/core/simd` 目前标着实验性。调试构建没有量过。

## 对不对

`tools/nn_check.py` 拿 253 条输入（官方仓库 `tests_data/basic`、`mitra` 里的文件，加上按固定种子生成的内容）和 `tools/reference.py`、官方 ONNX 模型各比一遍，要求类别一致、214 个概率的最大差不超过 0.0001。native 跑全部，wasm-gc 和 js 抽一部分。

- 和 `reference.py`：全部通过，最大概率差 1.1e-5。
- 和官方 ONNX：类别全部一致；有 1 条内容高度重复的输入概率差约 0.0001，略超线。原因见根目录 README 的“已知限制”。
