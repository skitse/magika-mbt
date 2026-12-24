"""试验：几种把权重写进 MoonBit 源码的办法，各量编译、运行、内存和体积。只在试验分支用。"""
import base64
import pathlib
import subprocess
import tempfile
import urllib.request
import zlib

URL = "https://raw.githubusercontent.com/google/magika/python-v1.0.3/assets/models/standard_v3_3/model.onnx"


def lines(items, per):
    return "\n".join("  " + " ".join(items[i:i + per]) for i in range(0, len(items), per))


def array_literal(d):
    return "let data : Bytes = [\n" + lines([f"0x{b:02x}," for b in d], 12) + "\n]\n", "data"


def bytes_literal(d):
    chunks = ['b"' + "".join(f"\\x{b:02x}" for b in d[i:i + 4096]) + '",' for i in range(0, len(d), 4096)]
    return "let chunks : Array[Bytes] = [\n" + lines(chunks, 1) + "\n]\n", "join(chunks)"


def base64_string(d):
    s = base64.b64encode(d).decode()
    body = "\n".join("  #|" + s[i:i + 100] for i in range(0, len(s), 100))
    return "let text : String =\n" + body + "\n", "@base64.decode_lossy(text, ignore_whitespace=true)"


def uint_array(d):
    w = [f"0x{int.from_bytes(d[i:i + 4], 'little'):08x}," for i in range(0, len(d), 4)]
    return "let words : FixedArray[UInt] = [\n" + lines(w, 8) + "\n]\n", ""


COMMON = """
fn word(d : Bytes, i : Int) -> UInt {
  d[i].to_uint() | (d[i + 1].to_uint() << 8) | (d[i + 2].to_uint() << 16) | (d[i + 3].to_uint() << 24)
}

fn join(chunks : Array[Bytes]) -> Bytes {
  let buf = @buffer.Buffer()
  for c in chunks {
    buf.write_bytes(c)
  }
  buf.to_bytes()
}

fn main {
  let start = @bench.monotonic_clock_start()
  let weights : FixedArray[Float] = LOAD
  let us = @bench.monotonic_clock_end(start)
  let mut sum = 0U
  for w in weights {
    sum = sum + w.reinterpret_as_uint()
  }
  println("n=\\{weights.length()} sum=\\{sum} load_us=\\{us}")
}
"""


def sh(cmd, cwd, limit=300):
    r = subprocess.run(["/usr/bin/time", "-f", "TIME %es %MkB", "timeout", str(limit), *cmd],
                       cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    t = next((l[5:] for l in reversed(out) if l.startswith("TIME ")), "?")
    return r.returncode, t, out


def main():
    onnx = urllib.request.urlopen(URL).read()
    # 试验只要字节量和数值分布接近：取 onnx 末尾对齐到 4 字节的这么多
    data = onnx[-784519 * 4:]
    print(f"权重样本 {len(data)} 字节，zlib 后 {len(zlib.compress(data, 9))}", flush=True)
    expect = sum(int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)) & 0xFFFFFFFF
    print("应有 sum =", expect)
    for name, gen in [("base64", base64_string), ("bytes", bytes_literal), ("uint", uint_array), ("array", array_literal)]:
        src, expr = gen(data)
        if name == "uint":
            load = "FixedArray::makei(words.length(), i => Float::reinterpret_from_uint(words[i]))"
        else:
            load = "{\n    let d = " + expr + "\n    FixedArray::makei(d.length() / 4, i => Float::reinterpret_from_uint(word(d, i * 4)))\n  }"
        d = pathlib.Path(tempfile.mkdtemp())
        (d / "moon.mod").write_text('name = "bench/w"\n\nversion = "0.1.0"\n')
        (d / "moon.pkg").write_text('import {\n  "moonbitlang/core/bench",\n  "moonbitlang/core/buffer",\n'
                                    '  "moonbitlang/core/float",\n  "moonbitlang/core/encoding/base64",\n}\n\n'
                                    'pkgtype(kind: "executable")\n')
        (d / "data.mbt").write_text(src)
        (d / "main.mbt").write_text(COMMON.replace("LOAD", load))
        print(f"\n### {name}: 源码 {len(src)} 字节，zlib 后 {len(zlib.compress(src.encode(), 9))}", flush=True)
        for label, cmd in [("check", ["moon", "check"]),
                           ("build native release", ["moon", "build", "--release", "--target", "native"]),
                           ("build native debug", ["moon", "build", "--target", "native"]),
                           ("build wasm-gc release", ["moon", "build", "--release", "--target", "wasm-gc"]),
                           ("build js release", ["moon", "build", "--release", "--target", "js"])]:
            code, t, out = sh(cmd, d)
            print(f"{label}: exit {code}, {t}", flush=True)
            if code:
                print("\n".join(out[:30]), flush=True)
        for f in sorted((d / "_build").rglob("w.*")):
            if f.suffix in (".exe", ".wasm", ".js"):
                print("产物", f.relative_to(d), f.stat().st_size)
        for target in ("native", "wasm-gc", "js"):
            for f in (d / "_build" / target / "release").rglob("w.*"):
                run = {".exe": [str(f)], ".wasm": ["moonrun", str(f)], ".js": ["node", str(f)]}.get(f.suffix)
                if run:
                    code, t, out = sh(run, d, 60)
                    print(f"run {target}: exit {code}, {t}, {out[:3]}", flush=True)


main()
