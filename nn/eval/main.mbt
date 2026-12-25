///|
/// 对照检查和计时用的小程序，不是给用户的命令行工具。
///
/// 每个参数是一条输入：2048 个编号，每个写成 3 位十六进制。
/// 每条输出一行 `R 耗时微秒 214 个概率的二进制位`。
fn main {
  let start = @bench.monotonic_clock_start()
  let model = @nn.Model::load()
  println("L \{@bench.monotonic_clock_end(start)}")
  let width = @nn.INPUT_LEN * 3
  for arg in @env.args() {
    if arg.length() != width {
      continue
    }
    let tokens = Array::makei(@nn.INPUT_LEN, i => {
      hex(arg, i * 3) * 256 + hex(arg, i * 3 + 1) * 16 + hex(arg, i * 3 + 2)
    })
    let begin = @bench.monotonic_clock_start()
    let p = model.predict(tokens)
    let us = @bench.monotonic_clock_end(begin)
    let line = StringBuilder()
    line.write_string("R \{us}")
    for v in p {
      line.write_string(" \{v.reinterpret_as_uint()}")
    }
    println(line.to_string())
  }
}

///|
fn hex(s : String, i : Int32) -> Int32 {
  let c = s[i].to_int()
  if c <= '9' {
    c - '0'
  } else {
    c - 'a' + 10
  }
}
