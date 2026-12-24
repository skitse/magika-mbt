"""试验：把 nn 包的推理分段计时，看时间花在哪。只在试验分支用。"""
import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent

MAIN = """
fn clock(name : String, rounds : Int32, f : () -> Unit) -> Unit {
  let start = @bench.monotonic_clock_start()
  for _ in 0..<rounds {
    f()
  }
  println("\\{name}: \\{@bench.monotonic_clock_end(start) / Float::from_int(rounds).to_double() / 1000.0} ms")
}

fn main {
  let m = Model::load()
  for kind in 0..<2 {
    println(if kind == 0 { "-- 编号递增" } else { "-- 文本样子" })
    let tokens = Array::makei(INPUT_LEN, i => if kind == 0 { i % 257 } else { 97 + i * i % 26 })
    let h : FixedArray[Float] = FixedArray::make(STEPS * CHANNELS, 0.0)
    clock("查表", 20, () => for i in 0..<INPUT_LEN {
      m.table.blit_to(h, len=EMBED, src_offset=tokens[i] * EMBED, dst_offset=i * EMBED)
    })
    for c in 0..<CHANNELS {
      normalize(h, c, CHANNELS, STEPS, m.norm0_scale, m.norm0_bias)
    }
    let mut pooled = m.convolve(h)
    clock("卷积", 5, () => pooled = m.convolve(h))
    clock("不过激活、带下标检查", 5, () => ignore(conv_plain(m.conv, m.conv_bias, h)))
    clock("不过激活、无检查", 5, () => ignore(conv_nogelu_unsafe(m.conv, m.conv_bias, h)))
    clock("过激活、无检查", 5, () => ignore(conv_gelu_unsafe(m.conv, m.conv_bias, h)))
    clock("gelu 26 万次", 5, () => {
      let mut x : Float = -3.0
      let mut sum : Float = 0.0
      for _ in 0..<260096 {
        sum += gelu(x)
        x += 0.000023
      }
      if sum == 12345.0 {
        println("")
      }
    })
    clock("输出层", 20, () => ignore(m.classify(pooled)))
    clock("整个 predict", 5, () => ignore(m.predict(tokens)))
  }
}
"""


VARIANT = """
fn NAME(k : FixedArray[Float], bias : FixedArray[Float], h : FixedArray[Float]) -> FixedArray[Float] {
  let best : FixedArray[Float] = FixedArray::make(512, -1.0e30)
  for t in 0..<=507 {
    let base = t * 256
    for f = 0; f < 512; f = f + 4 {
      let k0 = f * 1280
      let k1 = k0 + 1280
      let k2 = k1 + 1280
      let k3 = k2 + 1280
      let mut s0 : Float = 0.0
      let mut s1 : Float = 0.0
      let mut s2 : Float = 0.0
      let mut s3 : Float = 0.0
      for i in 0..<1280 {
        let v = GET(h, base + i)
        s0 += GET(k, k0 + i) * v
        s1 += GET(k, k1 + i) * v
        s2 += GET(k, k2 + i) * v
        s3 += GET(k, k3 + i) * v
      }
      let a0 = ACT(s0 + bias[f])
      let a1 = ACT(s1 + bias[f + 1])
      let a2 = ACT(s2 + bias[f + 2])
      let a3 = ACT(s3 + bias[f + 3])
      if a0 > best[f] { best[f] = a0 }
      if a1 > best[f + 1] { best[f + 1] = a1 }
      if a2 > best[f + 2] { best[f + 2] = a2 }
      if a3 > best[f + 3] { best[f + 3] = a3 }
    }
  }
  best
}
"""


def variants():
    import re
    out = []
    for name, safe, act in [("conv_plain", True, ""), ("conv_nogelu_unsafe", False, ""), ("conv_gelu_unsafe", False, "gelu")]:
        body = VARIANT.replace("NAME", name).replace("ACT", act)
        body = re.sub(r"GET\((\w), ([^)]*)\)", r"\1[\2]" if safe else r"\1.unsafe_get(\2)", body)
        out.append(body)
    return "".join(out)


def main():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "moon.mod").write_text('name = "bench/w"\n\nversion = "0.1.0"\n')
    (d / "moon.pkg").write_text('import {\n  "moonbitlang/core/bench",\n  "moonbitlang/core/math",\n}\n\npkgtype(kind: "executable")\n')
    for f in ("nn.mbt", "weights.mbt"):
        shutil.copy(ROOT / "nn" / f, d / f)
    (d / "main.mbt").write_text(MAIN + variants())
    print(subprocess.run("lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout)
    for target in ("native", "wasm-gc"):
        print(f"### {target}", flush=True)
        r = subprocess.run(["timeout", "600", "moon", "run", "--release", "--target", target, "."],
                           cwd=d, capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:], f"exit {r.returncode}", flush=True)


main()
