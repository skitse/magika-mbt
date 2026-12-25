"""MoonBit 的模型推理和对照版、官方 ONNX 逐个比。

    nn_check.py --model 模型目录 --repo google/magika 目录 [--target native] [--limit N]

输入：官方仓库 tests_data 里的文件，加上按固定种子生成的边角内容和随机编号。
通过条件：类别全部一致，214 个概率里差得最大的那个也不超过 0.0001。
退出码：0 通过，1 不一致，2 没跑起来。
"""
import argparse
import pathlib
import subprocess
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference import Magika  # noqa: E402

TOLERANCE = 1e-4
BATCH = 16
ROOT = pathlib.Path(__file__).resolve().parent.parent


def cases(m, repo):
    """(名字, 2048 个编号) 列表。"""
    out = []
    files = sorted(f for d in ("basic", "mitra") for f in (repo / "tests_data" / d).rglob("*") if f.is_file())
    for f in files:
        data = f.read_bytes()
        if data:
            out.append((str(f.relative_to(repo)), m.features(data)))
    if not out:
        sys.exit("官方仓库里没找到测试文件")
    rng = np.random.default_rng(20261224)
    for i in range(32):
        out.append((f"随机编号 {i}", rng.integers(0, 257, 2048, dtype=np.int32)))
    for i in range(32):
        data = rng.integers(0, 256, int(rng.integers(8, 5000)), dtype=np.uint8).tobytes()
        out.append((f"随机字节 {i}", m.features(data)))
    for i in range(32):
        alphabet = rng.integers(32, 127, int(rng.integers(2, 12)), dtype=np.uint8)
        data = rng.choice(alphabet, int(rng.integers(8, 5000))).tobytes()
        out.append((f"少数几种字符 {i}", m.features(data)))
    for name, data in [("全是 a", b"a" * 4096), ("全是 0 字节", bytes(4096)), ("ab 重复", b"ab" * 3000),
                       ("8 个字节", b"12345678"), ("全是 0xff", b"\xff" * 2048)]:
        out.append((name, m.features(data)))
    return out


def run(target, batch):
    """跑 nn/eval，返回 (装载微秒, [(推理微秒, 概率)])。"""
    args = ["".join(f"{t:03x}" for t in x) for _, x in batch]
    if target == "native":
        cmd = [str(next((ROOT / "_build" / "native" / "release" / "build").rglob("eval.exe"))), *args]
    else:
        cmd = ["moon", "run", "--release", "--target", target, "nn/eval", "--", *args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:], sep="\n")
        sys.exit(2)
    load, rows = None, []
    for line in r.stdout.splitlines():
        kind, *rest = line.split()
        if kind == "L":
            load = float(rest[0])
        elif kind == "R":
            bits = np.array([int(v) for v in rest[1:]], np.uint32)
            rows.append((float(rest[0]), bits.view(np.float32)))
    if load is None or len(rows) != len(batch):
        print(f"输出条数不对：要 {len(batch)} 条，拿到 {len(rows)} 条")
        sys.exit(2)
    return load, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--repo", type=pathlib.Path, required=True)
    ap.add_argument("--target", default="native", choices=["native", "wasm-gc", "js"])
    ap.add_argument("--limit", type=int, help="只跑均匀抽出的这么多条")
    a = ap.parse_args()
    m = Magika(a.model)
    official = ort.InferenceSession(str(a.model / "model.onnx"), providers=["CPUExecutionProvider"])
    todo = cases(m, a.repo)
    if a.limit:
        todo = todo[::max(1, len(todo) // a.limit)]
    loads, times, failed = [], [], 0
    worst = {"对照版": (0.0, ""), "官方 ONNX": (0.0, "")}
    wrong = {"对照版": 0, "官方 ONNX": 0}
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        load, rows = run(a.target, batch)
        loads.append(load)
        for (name, x), (us, got) in zip(batch, rows):
            times.append(us)
            for who, want in (("对照版", m.scores(x)), ("官方 ONNX", official.run(None, {"bytes": x[None]})[0][0])):
                diff = float(np.abs(want - got).max())
                if not diff <= worst[who][0]:  # NaN 也算进来
                    worst[who] = (diff, name)
                if want.argmax() != got.argmax() or not diff <= TOLERANCE:
                    wrong[who] += 1
                    failed += who == "对照版"
                    print(f"和{who}不一致 {name}：类别 {want.argmax()} / {got.argmax()}，最大概率差 {diff:.2g}")
    for who, (diff, name) in worst.items():
        print(f"{a.target}：和{who}比 {len(todo)} 条，不一致 {wrong[who]} 条，最大概率差 {diff:.2g}（{name}）")
    print(f"{a.target}：装载中位数 {np.median(loads) / 1000:.1f} ms（{len(loads)} 次），"
          f"单条推理中位数 {np.median(times) / 1000:.1f} ms，最慢 {max(times) / 1000:.1f} ms")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
