"""拿官方 magika 1.0.3 当裁判，用随机造的边角内容比对 reference.py 的完整结果。

    fuzz_official.py --model 模型目录 [--count 3000] [--seed 0]

需要安装 magika==1.0.3。退出码：0 类别和改写原因全部一致（分数差只统计、不算失败），1 有不一致。
"""
import argparse
import random
import sys

from magika import Magika as Official
from magika import PredictionMode

from reference import MODES, TOLERANCE, Magika

# 长度集中在规则的分界点上：最小长度、取样长度、读块长度
LENGTHS = [0, 1, 7, 8, 9, 1023, 1024, 1025, 4095, 4096, 4097, 8192, 9000]
PIECES = [b" ", b"\t", b"\n", b"\r", b"\x0b", b"\x0c", b"\x00", b"a", b"{", b"#", b"<", b"\xff", "中".encode()]


def sample(rng):
    n = rng.choice(LENGTHS + [rng.randrange(0, 40)])
    if rng.random() < 0.15:
        return rng.randbytes(n)
    kinds = rng.sample(PIECES, rng.randrange(1, 4))
    body = b"".join(rng.choice(kinds) for _ in range(n))[:n]
    if rng.random() < 0.5:  # 前后加一长串空白
        body = (b" " * rng.choice(LENGTHS) + body + b"\n" * rng.choice(LENGTHS))
    return body


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model")
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng, m = random.Random(a.seed), Magika(a.model)
    official = {mode: Official(prediction_mode=PredictionMode(mode)) for mode in MODES}
    wrong, off, worst, ran_model = 0, 0, 0.0, 0
    for i in range(a.count):
        data, mode = sample(rng), MODES[i % len(MODES)]
        r, got = official[mode].identify_bytes(data).prediction, m.identify(data, mode)
        want = {"dl": str(r.dl.label), "output": str(r.output.label), "overwrite_reason": str(r.overwrite_reason)}
        diff = abs(r.score - got["score"])
        worst, ran_model = max(worst, diff), ran_model + (want["dl"] != "undefined")
        off += diff > TOLERANCE
        if any(want[k] != got[k] for k in want):
            wrong += 1
            print(f"不一致 第 {i} 条（{mode}，{len(data)} 字节）{data[:40]!r}：官方 {want} {r.score}，这里 {got}")
    print(f"{a.count} 条，其中进模型 {ran_model} 条；类别或原因不一致 {wrong} 条；"
          f"分数差超过 {TOLERANCE:g} 的 {off} 条，最大 {worst:.2g}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
