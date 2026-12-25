///|
/// 模型推理：输入 2048 个取特征得到的编号，输出每一类的概率。
/// 只管算，不认识文件，也不管阈值和类别名。
///
/// 模型是 Magika 的 standard_v3_3，全程 32 位浮点，步骤和 tools/reference.py 一一对应。

///|
/// 输入的编号个数。
pub const INPUT_LEN : Int32 = 2048

///|
/// 输出的类别个数。
pub const CLASS_COUNT : Int32 = 214

///|
/// 编号的种数：256 个字节值，加一个补位用的 256。
const TOKENS : Int32 = 257

///|
/// 查表向量的宽度。
const EMBED : Int32 = 64

///|
/// 卷积沿着走的长度：2048 个向量每 4 个并成一行。
const STEPS : Int32 = 512

///|
/// 每一行的通道数，等于 4 × EMBED。
const CHANNELS : Int32 = 256

///|
/// 一个卷积核覆盖的数：宽 5 × 256 通道。
const WINDOW : Int32 = 1280

///|
/// 卷积核个数。
const FILTERS : Int32 = 512

///|
/// 解好的权重。只读，一个进程里装一次、反复用。
struct Model {
  // 查表、加偏置、过激活函数的结果。只有 257 种编号，装载时一次算完
  table : FixedArray[Float]
  norm0_scale : FixedArray[Float]
  norm0_bias : FixedArray[Float]
  conv : FixedArray[Float]
  conv_bias : FixedArray[Float]
  norm1_scale : FixedArray[Float]
  norm1_bias : FixedArray[Float]
  dense : FixedArray[Float]
  dense_bias : FixedArray[Float]
}

///|
/// 把小端 32 位浮点的分块字节解成数组。每块长度是 4 的倍数。
fn decode(chunks : Array[Bytes]) -> FixedArray[Float] {
  let mut total = 0
  for chunk in chunks {
    total += chunk.length() / 4
  }
  let out : FixedArray[Float] = FixedArray::make(total, 0.0)
  let mut n = 0
  for chunk in chunks {
    for i = 0; i < chunk.length(); i = i + 4 {
      let bits = chunk[i].to_uint() |
        (chunk[i + 1].to_uint() << 8) |
        (chunk[i + 2].to_uint() << 16) |
        (chunk[i + 3].to_uint() << 24)
      out[n] = Float::reinterpret_from_uint(bits)
      n += 1
    }
  }
  out
}

///|
/// GELU 的 tanh 近似，常数取自模型文件。
fn gelu(x : Float) -> Float {
  let inner : Float = x + (0.044715 : Float) * (x * x * x)
  x * 0.5 * (1.0 + @math.tanhf((0.7978846 : Float) * inner))
}

///|
/// 装载内置权重。
pub fn Model::load() -> Model {
  let embed = decode(weights_embed)
  let embed_bias = decode(weights_embed_bias)
  let table : FixedArray[Float] = FixedArray::makei(TOKENS * EMBED, i => {
    gelu(embed[i] + embed_bias[i % EMBED])
  })
  {
    table,
    norm0_scale: decode(weights_norm0_scale),
    norm0_bias: decode(weights_norm0_bias),
    conv: decode(weights_conv),
    conv_bias: decode(weights_conv_bias),
    norm1_scale: decode(weights_norm1_scale),
    norm1_bias: decode(weights_norm1_bias),
    dense: decode(weights_dense),
    dense_bias: decode(weights_dense_bias),
  }
}

///|
/// 对 x 里从 start 起、每隔 stride 取一个的 count 个数做归一化，
/// 再乘 scale、加 bias。scale 和 bias 按取数的序号对应。
fn normalize(
  x : FixedArray[Float],
  start : Int32,
  stride : Int32,
  count : Int32,
  scale : FixedArray[Float],
  bias : FixedArray[Float],
) -> Unit {
  let mut sum : Float = 0.0
  let mut square : Float = 0.0
  for i in 0..<count {
    let v = x[start + i * stride]
    sum += v
    square += v * v
  }
  let n = Float::from_int(count)
  let mean = sum / n
  let diff = square / n - mean * mean
  let variance : Float = if diff > 0.0 { diff } else { 0.0 }
  let deviation = (variance + (1.0e-6 : Float)).sqrt()
  for i in 0..<count {
    let j = start + i * stride
    x[j] = (x[j] - mean) / deviation * scale[i] + bias[i]
  }
}

///|
/// 宽 5 的一维卷积，过激活函数后每个卷积核取整条上的最大值。
/// 一次算 4 个卷积核：四条累加链互不相干，处理器能并着做。
fn Model::convolve(self : Model, h : FixedArray[Float]) -> FixedArray[Float] {
  let k = self.conv
  let best : FixedArray[Float] = FixedArray::make(FILTERS, -1.0e30)
  for t in 0..<=(STEPS - 5) {
    let base = t * CHANNELS
    for f = 0; f < FILTERS; f = f + 4 {
      let k0 = f * WINDOW
      let k1 = k0 + WINDOW
      let k2 = k1 + WINDOW
      let k3 = k2 + WINDOW
      let mut s0 : Float = 0.0
      let mut s1 : Float = 0.0
      let mut s2 : Float = 0.0
      let mut s3 : Float = 0.0
      for i in 0..<WINDOW {
        let v = h[base + i]
        s0 += k[k0 + i] * v
        s1 += k[k1 + i] * v
        s2 += k[k2 + i] * v
        s3 += k[k3 + i] * v
      }
      let a0 = gelu(s0 + self.conv_bias[f])
      let a1 = gelu(s1 + self.conv_bias[f + 1])
      let a2 = gelu(s2 + self.conv_bias[f + 2])
      let a3 = gelu(s3 + self.conv_bias[f + 3])
      if a0 > best[f] {
        best[f] = a0
      }
      if a1 > best[f + 1] {
        best[f + 1] = a1
      }
      if a2 > best[f + 2] {
        best[f + 2] = a2
      }
      if a3 > best[f + 3] {
        best[f + 3] = a3
      }
    }
  }
  best
}

///|
/// 输出层和 softmax。
fn Model::classify(self : Model, x : FixedArray[Float]) -> Array[Float] {
  let z : Array[Float] = Array::make(CLASS_COUNT, 0.0)
  let mut top : Float = -1.0e30
  for c in 0..<CLASS_COUNT {
    let row = c * FILTERS
    let mut s : Float = 0.0
    for i in 0..<FILTERS {
      s += x[i] * self.dense[row + i]
    }
    z[c] = s + self.dense_bias[c]
    if z[c] > top {
      top = z[c]
    }
  }
  let mut total : Float = 0.0
  for c in 0..<CLASS_COUNT {
    z[c] = @math.expf(z[c] - top)
    total += z[c]
  }
  for c in 0..<CLASS_COUNT {
    z[c] = z[c] / total
  }
  z
}

///|
/// 算出每一类的概率。
///
/// `tokens` 是取特征的结果：开头 1024 个接结尾 1024 个，每个在 0 到 256 之间，
/// 256 表示补位。返回长度 `CLASS_COUNT` 的数组，下标对应官方
/// `config.min.json` 里的 `target_labels_space`。
///
/// 长度或取值不对是调用方的错，直接中止。
pub fn Model::predict(self : Model, tokens : ArrayView[Int32]) -> Array[Float] {
  guard tokens.length() == INPUT_LEN else {
    abort("predict: tokens length must be 2048")
  }
  let h : FixedArray[Float] = FixedArray::make(STEPS * CHANNELS, 0.0)
  for i in 0..<INPUT_LEN {
    let token = tokens[i]
    guard token >= 0 && token < TOKENS else {
      abort("predict: token out of range 0..256")
    }
    self.table.blit_to(
      h,
      len=EMBED,
      src_offset=token * EMBED,
      dst_offset=i * EMBED,
    )
  }
  for c in 0..<CHANNELS {
    normalize(h, c, CHANNELS, STEPS, self.norm0_scale, self.norm0_bias)
  }
  let pooled = self.convolve(h)
  normalize(pooled, 0, 1, FILTERS, self.norm1_scale, self.norm1_bias)
  self.classify(pooled)
}
