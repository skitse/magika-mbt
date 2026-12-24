"""MoonBit 的 feature 包和官方样例、reference.py 逐项比对。

    check_feature.py --model 模型目录 --golden 仓库 [--break]

模型目录和仓库同 reference.py。需要安装 magika==1.0.3。MoonBit 那边由 feature/check 这个程序代答。
--break 故意弄坏几条规则，确认每一种都查得出来。
退出码：0 通过，1 有不一致（--break 时是有弄坏了却没查出来的）。
"""
import argparse
import base64
import io
import pathlib
import random
import subprocess
import sys

import numpy as np
from magika import Magika as Official
from magika.types.seekable import Seekable

from reference import MODES, TOLERANCE, Magika, load_golden

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUN = ["moon", "run", "--release", "--target", "native", "feature/check"]
BUILD = ["moon", "build", "--release", "--target", "native", "feature/check"]
SPACES = [b" ", b"\t", b"\n", b"\r", b"\x0b", b"\x0c"]
PIECES = SPACES + [b"\x00", b"\x1c", b"\x85", b"\xa0", b"a", b"{", b"\xff", "中".encode(), "😀".encode()]
# 合法和不合法的 UTF-8 边界
UTF8 = [b"\xc0\xaf", b"\xc1\xbf", b"\xc2\x80", b"\xe0\x80\x80", b"\xe0\xa0\x80", b"\xed\x9f\xbf", b"\xed\xa0\x80",
        b"\xee\x80\x80", b"\xf0\x80\x80\x80", b"\xf0\x90\x80\x80", b"\xf4\x8f\xbf\xbf", b"\xf4\x90\x80\x80",
        b"\xf5\x80\x80\x80", b"\x80", b"\xc2", b"\xe4\xb8", b"\xf0\x9f\x98", b"\xef\xbb\xbf"]
LENGTHS = [0, 1, 2, 3, 6, 7, 8, 9, 1023, 1024, 1025, 4095, 4096, 4097, 8192, 9000]

# 名称、文件、原文、改成什么。每一种都应该让比对失败
BREAKS = [
    ("去掉单类阈值", "feature/feature.mbt",
     "HighConfidence => high_confidence_threshold(dl.label)", "HighConfidence => medium_confidence_threshold"),
    ("去掉类别改写", "feature/feature.mbt", "let renamed = overwrite(dl)", "let renamed = dl"),
    ("阈值改成大于", "feature/feature.mbt", "score.to_double() >= threshold", "score.to_double() > threshold"),
    ("阈值按单精度比", "feature/feature.mbt",
     "score.to_double() >= threshold", "score >= Float::from_double(threshold)"),
    ("跳过空白后的长度判断", "feature/feature.mbt",
     "if ids[min_file_size_for_dl - 1] != padding_token {", "if true {"),
    ("UTF-8 只看前 1024 字节", "feature/feature.mbt",
     "content[:end]) catch", "content[:if end > 1024 { 1024 } else { end }]) catch"),
    ("不去开头空白", "feature/internal/window/window.mbt",
     "while start < block && is_space(content[start]) {", "while start < 0 {"),
    ("垂直制表符不算空白", "feature/internal/window/window.mbt",
     r"b'\x09'..<=b'\x0d' | b' ' => true", r"b'\x09'..<=b'\x0a' | b'\x0c'..<=b'\x0d' | b' ' => true"),
    ("结尾从整个内容里找", "feature/internal/window/window.mbt",
     "let lower = length - block", "let lower = 0"),
]


def content_request(data):
    return "x " + data.hex()


def scores_request(mode, p):
    return f"r {mode} " + p.astype(">f4").tobytes().hex()


def bits(score):
    return str(int(np.float32(score).view(np.uint32)))


class Checker:
    """攒一批请求和对应的期望，一次跑完。"""

    def __init__(self, model):
        self.m = model
        self.official = Official()  # 名称、说明和编号直接问官方包
        self.kb = self.official._cts_infos
        self.requests, self.checks = [], []

    def add(self, group, request, check):
        """check 收到回答，一致返回 None，否则返回说明。"""
        self.requests.append(request)
        self.checks.append((group, check))

    def info(self, label):
        i = self.kb[label]
        return [label, i.mime_type, i.group, i.description, ",".join(i.extensions), "true" if i.is_text else "false"]

    def prediction(self, dl, output, score, reason):
        return [*self.info(dl), *self.info(output), bits(score), reason]

    def expect(self, group, request, want, what):
        self.add(group, request, lambda got: None if got == want else f"{what}：应为 {want[:200]!r}，得到 {got[:200]!r}")

    def ready(self, group, data, want):
        """不进模型的内容：类别、名称说明、分数、原因整行一致。"""
        line = "\t".join(["R", *self.prediction(want["dl"], want["output"], want["score"], want["overwrite_reason"])])
        self.expect(group, content_request(data), line, f"{len(data)} 字节 {data[:40]!r}")

    def ids(self, group, data):
        f = Official._extract_features_from_seekable(
            Seekable(io.BytesIO(data)), self.m.beg, 0, self.m.end, self.m.pad, self.m.block, False)
        line = "M\t" + ",".join(map(str, f.beg + f.end))
        self.expect(group, content_request(data), line, f"{len(data)} 字节 {data[:40]!r}")

    def resolve(self, group, mode, p, want, what):
        line = "\t".join(self.prediction(want["dl"], want["output"], want["score"], want["overwrite_reason"]))
        self.expect(group, scores_request(mode, p), line, what)

    def run(self):
        """返回 {组名: (条数, [不一致的说明])}。"""
        out = subprocess.run(RUN, cwd=ROOT, input="".join(r + "\n" for r in self.requests),
                             capture_output=True, encoding="utf-8")
        replies = out.stdout.split("\n")[:-1]
        if out.returncode or len(replies) != len(self.requests):
            sys.exit(f"feature/check 没有答完：退出码 {out.returncode}，"
                     f"{len(replies)}/{len(self.requests)} 行\n{out.stderr[-3000:]}")
        result = {}
        for (group, check), reply in zip(self.checks, replies):
            count, bad = result.setdefault(group, (0, []))
            message = check(reply)
            result[group] = count + 1, bad + [message] if message else bad
        return result


def add_feature_examples(c, repo):
    for case in load_golden(repo, "features_extraction_examples"):
        a = case["args"]
        data = base64.b64decode(case["content_base64"])
        request = f"w {a['beg_size']} {a['end_size']} {a['block_size']} {a['padding_token']} {data.hex()}"
        want = ",".join(map(str, case["features"]["beg"] + case["features"]["end"]))
        c.expect("官方取特征样例", request, want, case.get("metadata", ""))


def add_golden(c, repo):
    """官方标准答案：编号和 reference.py 比，概率用 reference.py 算的，类别和原因和官方比。"""
    for kind in ("by_content", "by_path"):
        for case in load_golden(repo, f"standard_v3_3-inference_examples_{kind}"):
            data = base64.b64decode(case["content_base64"]) if kind == "by_content" else (repo / case["path"]).read_bytes()
            want, mode = case["prediction"], case["prediction_mode"]
            if want["dl"] == "undefined":
                c.ready("官方标准答案（不进模型）", data, want)
                continue
            c.ids("官方标准答案（编号）", data)
            p = np.asarray(c.m.scores(c.m.features(data)), np.float32)
            score = float(p.max())
            line = "\t".join(c.prediction(want["dl"], want["output"], score, want["overwrite_reason"]))
            diff = abs(score - want["score"])

            def check(got, line=line, diff=diff, what=case.get("path", kind)):
                if diff > TOLERANCE:
                    return f"{what}：分数和官方差 {diff:.2g}"
                return None if got == line else f"{what}：应为 {line!r}，得到 {got!r}"

            c.add("官方标准答案（进模型）", scores_request(mode, p), check)


def sample(rng):
    """空内容、很短、大段空白、不是 UTF-8。"""
    n = rng.choice(LENGTHS + [rng.randrange(0, 40)])
    if rng.random() < 0.1:
        return rng.randbytes(n)
    kinds = rng.sample(PIECES, rng.randrange(1, 4))
    body = b"".join(rng.choice(kinds) for _ in range(n))[:n]
    if rng.random() < 0.3:  # 插进一段 UTF-8 边界情况
        at = rng.randrange(len(body) + 1)
        body = body[:at] + rng.choice(UTF8) + body[at:]
    if rng.random() < 0.5:  # 前后加一长串空白
        space = rng.choice(SPACES)
        body = space * rng.choice(LENGTHS) + body + rng.choice(SPACES) * rng.choice(LENGTHS)
    return body


def add_random(c, count, seed):
    rng = random.Random(seed)
    # 固定的边界：每个 UTF-8 片段单独出现，以及被 4096 字节的块边界从中间切开
    fixed = [b""] + UTF8 + [b"abcdefghij" + u for u in UTF8]
    fixed += [b" " * (4096 - k) + "😀abcdefgh".encode() for k in range(1, 5)]
    fixed += [b"abcd" + b" " * (4092 - k) + "中".encode() for k in range(1, 4)]
    fixed += [b"a" * 2000 + b"\xff", b"abc" + b" " * 4000 + b"\xff"]
    real, c.m.scores = c.m.scores, lambda x: np.eye(len(c.m.labels), dtype=np.float32)[0]  # 只想知道进不进模型
    try:
        for data in fixed + [sample(rng) for _ in range(count)]:
            want = c.m.identify(data)
            r = c.official.identify_bytes(data).prediction  # 进不进模型、不进时报什么，对照版要和官方包一样
            ran = want["dl"] != "undefined"
            if ran != (str(r.dl.label) != "undefined") or not ran and str(r.output.label) != want["output"]:
                sys.exit(f"reference.py 和官方包不一致：{len(data)} 字节 {data[:40]!r}")
            if want["dl"] == "undefined":
                c.ready("随机内容（不进模型）", data, want)
            else:
                c.ids("随机内容（编号）", data)
    finally:
        c.m.scores = real


def add_rules(c):
    """每一类、每种模式，分数取在阈值上和两边紧挨着的单精度数。"""
    n = len(c.m.labels)
    for i, label in enumerate(c.m.labels):
        for mode in MODES:
            t = np.float32({"high_confidence": c.m.thresholds.get(label, c.m.medium),
                            "medium_confidence": c.m.medium, "best_guess": 0.001}[mode])
            for score in (np.nextafter(t, np.float32(0)), t, np.nextafter(t, np.float32(1))):
                p = np.zeros(n, np.float32)
                p[i] = score
                output, reason = c.m.decide(label, float(score), mode)
                want = {"dl": label, "output": output, "score": score, "overwrite_reason": reason}
                c.resolve("阈值两侧", mode, p, want, f"{label} {mode} {score!r}")
    rng = random.Random(0)
    for _ in range(200):  # 并列最大时取第一个
        p = np.zeros(n, np.float32)
        a, b = sorted(rng.sample(range(n), 2))
        p[a] = p[b] = 0.5
        output, reason = c.m.decide(c.m.labels[a], 0.5, "best_guess")
        want = {"dl": c.m.labels[a], "output": output, "score": 0.5, "overwrite_reason": reason}
        c.resolve("并列最大", "best_guess", p, want, f"下标 {a} 和 {b}")


def build():
    subprocess.run(BUILD, cwd=ROOT, check=True, capture_output=True)


def check_breaks(c):
    missed = 0
    for name, path, old, new in BREAKS:
        file = ROOT / path
        source = file.read_text(encoding="utf-8")
        if source.count(old) != 1:
            sys.exit(f"弄坏规则“{name}”：{path} 里找不到唯一的原文，BREAKS 要跟着改")
        try:
            file.write_text(source.replace(old, new), encoding="utf-8")
            build()  # 改坏后必须还能编译，否则什么都没证明
            found = {group: len(bad) for group, (_, bad) in c.run().items() if bad}
        finally:
            file.write_text(source, encoding="utf-8")
        missed += not found
        print(f"{name}：" + (f"查出来了，不一致 {found}" if found else "没查出来"))
    build()
    return missed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model")
    ap.add_argument("--golden", type=pathlib.Path, required=True)
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--break", dest="breaks", action="store_true")
    a = ap.parse_args()
    m = Magika(a.model)
    c = Checker(m)
    add_feature_examples(c, a.golden)
    add_golden(c, a.golden)
    add_random(c, a.count, seed=0)
    add_rules(c)
    build()
    if a.breaks:
        return int(check_breaks(c) > 0)
    total = 0
    for group, (count, bad) in c.run().items():
        print(f"{group}：{count} 条，不一致 {len(bad)} 条")
        for message in bad[:5]:
            print("  " + message)
        total += len(bad)
    return int(total > 0)


if __name__ == "__main__":
    sys.exit(main())
