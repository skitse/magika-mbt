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
    clock("输出层", 20, () => ignore(m.classify(pooled)))
    clock("整个 predict", 5, () => ignore(m.predict(tokens)))
  }
}
"""


def main():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "moon.mod").write_text('name = "bench/w"\n\nversion = "0.1.0"\n')
    (d / "moon.pkg").write_text('import {\n  "moonbitlang/core/bench",\n  "moonbitlang/core/math",\n}\n\npkgtype(kind: "executable")\n')
    for f in ("nn.mbt", "weights.mbt"):
        shutil.copy(ROOT / "nn" / f, d / f)
    (d / "main.mbt").write_text(MAIN)
    for target in ("native", "wasm-gc"):
        print(f"### {target}", flush=True)
        r = subprocess.run(["timeout", "600", "moon", "run", "--release", "--target", target, "."],
                           cwd=d, capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:], f"exit {r.returncode}", flush=True)


main()
