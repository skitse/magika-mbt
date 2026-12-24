"""试验：卷积那一层的几种写法各要多久、结果差多少。只在试验分支用。"""
import pathlib
import subprocess
import tempfile


def quad(get, width):
    decl = "\n".join(f"      let k{j} = k0 + {j} * 1280\n      let mut s{j} : Float = 0.0" if j else "      let mut s0 : Float = 0.0" for j in range(width))
    body = "\n".join(f"        s{j} += {get('k', f'k{j} + i')} * v" for j in range(width))
    tail = "\n".join(f"      out[f + {j}] = max(out[f + {j}], s{j})" for j in range(width))
    return f"""
  for t in 0..<508 {{
    let base = t * 256
    for f = 0; f < 512; f = f + {width} {{
      let k0 = f * 1280
{decl}
      for i in 0..<1280 {{
        let v = {get('h', 'base + i')}
{body}
      }}
{tail}
    }}
  }}
"""


def safe(a, i):
    return f"{a}[{i}]"


def unsafe(a, i):
    return f"{a}.unsafe_get({i})"


def axpy(get):
    return f"""
  let acc : FixedArray[Float] = FixedArray::make(512, 0.0)
  for t in 0..<508 {{
    let base = t * 256
    acc.fill(0.0)
    for i in 0..<1280 {{
      let v = {get('h', 'base + i')}
      let row = i * 512
      for f in 0..<512 {{
        acc.unsafe_set(f, {get('acc', 'f')} + {get('k', 'row + f')} * v)
      }}
    }}
    for f in 0..<512 {{
      out[f] = max(out[f], acc[f])
    }}
  }}
"""


VARIANTS = [("下标 4路", quad(safe, 4)), ("unsafe 4路", quad(unsafe, 4)), ("unsafe 8路", quad(unsafe, 8)),
            ("unsafe 按输入摊开", axpy(unsafe))]


def main():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "moon.mod").write_text('name = "bench/w"\n\nversion = "0.1.0"\n')
    (d / "moon.pkg").write_text('import {\n  "moonbitlang/core/bench",\n}\n\npkgtype(kind: "executable")\n')
    funcs = "".join(f"fn v{n}(k : FixedArray[Float], h : FixedArray[Float], out : FixedArray[Float]) -> Unit {{{body}}}\n\n"
                    for n, (_, body) in enumerate(VARIANTS))
    funcs += "fn max(a : Float, b : Float) -> Float {\n  if b > a { b } else { a }\n}\n\n"
    calls = "".join(f"""  {{
    let out : FixedArray[Float] = FixedArray::make(512, -1.0e30)
    let start = @bench.monotonic_clock_start()
    for _ in 0..<5 {{
      v{n}(k, h, out)
    }}
    let us = @bench.monotonic_clock_end(start)
    let mut sum : Float = 0.0
    for x in out {{
      sum += x
    }}
    println("{name}: \\{{us / 5000.0}} ms sum=\\{{sum}}")
  }}
""" for n, (name, _) in enumerate(VARIANTS))
    main_fn = """fn main {
  let k : FixedArray[Float] = FixedArray::makei(512 * 1280, i => Float::from_int(i % 1009 - 504) / 1000.0)
  let h : FixedArray[Float] = FixedArray::makei(512 * 256, i => Float::from_int(i % 997 - 498) / 500.0)
""" + calls + "}\n"
    (d / "main.mbt").write_text(funcs + main_fn)
    for target in ("native", "wasm-gc", "js"):
        print(f"### {target}", flush=True)
        r = subprocess.run(["timeout", "600", "moon", "run", "--release", "--target", target, "."],
                           cwd=d, capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:], f"exit {r.returncode}", flush=True)
    print(subprocess.run("cc --version | head -1; grep -ao -m1 'cc .*O[0-9g].*' _build/native/release/build/build.moon_db 2>/dev/null; "
                         "grep -rho -m3 '^ *command = .*cc.*' _build/native 2>/dev/null | cut -c1-400",
                         shell=True, cwd=d, capture_output=True, text=True).stdout)


main()
