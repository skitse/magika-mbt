"""命令行工具端到端检查：官方标准答案、真实文件、各种边角情况，都走编好的程序。

    check_cli.py --cli 本项目的程序 --official 官方的 magika 程序 --repo google/magika 目录 [--break]

需要安装 magika==1.0.3（官方命令行随它一起装好）。要用普通用户跑，root 看不出权限问题。
--break 故意弄坏几处接缝，确认每一处都查得出来。
退出码：0 通过，1 有不一致（--break 时是有弄坏了却没查出来的）。
"""
import argparse
import base64
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import sysconfig
import tempfile
import time

import numpy as np
from magika import Magika

from reference import MODES, TOLERANCE, load_golden

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ["moon", "build", "--release", "--target", "native", "cmd/magika"]
ENV = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "/tmp"), "LANG": "C.UTF-8"}
LOW = " [Low-confidence model best-guess"


class Run:
    def __init__(self, a):
        self.cli, self.official = str(a.cli.resolve()), str(a.official.resolve())
        self.repo = a.repo.resolve()

    def call(self, program, args, cwd, stdin=b"", env=None):
        r = subprocess.run([program, *args], cwd=cwd, input=stdin, capture_output=True,
                           env=ENV | (env or {}), timeout=600)
        return r.returncode, r.stdout, r.stderr

    def lines(self, program, args, cwd, count, **kw):
        """一个文件一行的输出。条数不对直接停：后面没法对齐。"""
        code, out, err = self.call(program, args, cwd, **kw)
        lines = out.decode().split("\n")[:-1]
        if len(lines) != count:
            sys.exit(f"{program} {args[:4]}：要 {count} 行，得到 {len(lines)} 行，退出码 {code}\n{err[-2000:]!r}")
        return lines


def trunc3(score):
    return float(np.float32(np.trunc(np.float32(score) * np.float32(1000))) / np.float32(1000))


SCORE = re.compile(rb'"score": ?([0-9.e-]+)')


def last_digit(ours, theirs):
    """两个分数是否只差在截断线上：这里的值确实截到了三位小数，和官方最多差一格。

    模型输出有 1e-5 以内的浮点误差（加法顺序不同），正好跨过截断线时末位会差 1。
    """
    return abs(ours - trunc3(ours)) < 1e-9 and abs(ours - theirs) <= 0.001 + 1e-6


def same_output(ours, theirs):
    """(除分数末位外是否逐字节一致, 末位不同的分数个数)。"""
    if SCORE.sub(b"#", ours) != SCORE.sub(b"#", theirs):
        return False, 0
    pairs = [(float(x), float(y)) for x, y in zip(SCORE.findall(ours), SCORE.findall(theirs)) if x != y]
    return all(last_digit(x, y) for x, y in pairs), len(pairs)


def answers(run, paths, mode, cwd):
    """(dl, output, score, reason) 列表。命令行的 JSON 里没有改写原因，从 %b 看是不是把握不够。"""
    flags = ["--prediction-mode", mode]
    entries = [json.loads(s) for s in run.lines(run.cli, [*flags, "--jsonl", *paths], cwd, len(paths))]
    marks = run.lines(run.cli, [*flags, "--format", "%b|", *paths], cwd, len(paths))
    out = []
    for entry, mark in zip(entries, marks):
        if entry["result"]["status"] != "ok":
            sys.exit(f"读不了 {entry['path']}：{entry['result']['status']}")
        v = entry["result"]["value"]
        dl, output = v["dl"]["label"], v["output"]["label"]
        reason = "low_confidence" if mark.startswith(LOW) else "none" if dl in ("undefined", output) else "overwrite_map"
        out.append((dl, output, v["score"], reason))
    return out


def compare_golden(cases, got, names):
    bad = []
    for case, (dl, output, score, reason), name in zip(cases, got, names):
        want = case["prediction"]
        low, high = trunc3(want["score"] - TOLERANCE), trunc3(want["score"] + TOLERANCE)
        if (dl, output, reason) != (want["dl"], want["output"], want["overwrite_reason"]) or not (
                low - 1e-6 <= score <= high + 1e-6):
            bad.append(f"{name}（{case['prediction_mode']}）：官方 {want}，这里 {(dl, output, score, reason)}")
    return bad


def golden(run, report=print, stop_early=False):
    """官方标准答案全部走命令行：按路径的直接给路径，按内容的写成文件。"""
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ("by_path", "by_content"):
            cases = load_golden(run.repo, f"standard_v3_3-inference_examples_{kind}")
            total = 0
            for mode in MODES:
                todo = [c for c in cases if c["prediction_mode"] == mode]
                if kind == "by_path":
                    cwd, paths = run.repo, [c["path"] for c in todo]
                else:
                    cwd, paths = tmp, [f"{mode}-{i}" for i in range(len(todo))]
                    for name, case in zip(paths, todo):
                        pathlib.Path(tmp, name).write_bytes(base64.b64decode(case["content_base64"]))
                wrong = compare_golden(todo, answers(run, paths, mode, cwd), paths)
                bad += wrong
                total += len(todo)
                if bad and stop_early:
                    return bad
            if total != len(cases):
                sys.exit(f"{kind}：有没见过的置信模式")
            report(f"官方标准答案 {kind}：{total} 条（三种置信模式），累计不一致 {len(bad)} 条")
    return bad


def corpus(run):
    """真实文件：两个仓库里的文件，加上系统里装着的脚本、程序、文档。固定种子抽样。"""
    rng = random.Random(0)

    def usable(p):
        try:
            str(p).encode()
            return p.is_file() and not p.is_symlink() and os.access(p, os.R_OK) and p.stat().st_size < 30_000_000
        except (OSError, UnicodeEncodeError):
            return False

    def sample(folder, count):
        found = sorted(p for p in pathlib.Path(folder).rglob("*") if usable(p))
        return rng.sample(found, min(count, len(found)))

    ours = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [ROOT / p for p in ours if p and usable(ROOT / p)]
    files += sorted(p for p in (run.repo / "tests_data").rglob("*") if usable(p))
    files += sample(run.repo / "website", 40)
    files += sample(sysconfig.get_paths()["stdlib"], 60)
    files += sample(sysconfig.get_paths()["purelib"], 60)
    files += sample("/usr/share", 80)
    files += sample("/usr/bin", 20)
    return [str(p) for p in files]


def differences(ours, theirs):
    """除了分数以外必须完全一样。返回 (是否一致, 分数差)。"""
    a, b = json.loads(ours), json.loads(theirs)
    x = y = 0.0
    if a["result"]["status"] == b["result"]["status"] == "ok":
        x, y = a["result"]["value"].pop("score"), b["result"]["value"].pop("score")
    return a == b, abs(x - y)


def real(run, files, report=print, api=True):
    bad = []
    start = time.monotonic()
    ours = run.lines(run.cli, ["--jsonl", *files], ROOT, len(files))
    middle = time.monotonic()
    theirs = run.lines(run.official, ["--jsonl", *files], ROOT, len(files))
    end = time.monotonic()
    off = []
    for path, a, b in zip(files, ours, theirs):
        same, gap = differences(a, b)
        if gap:
            off.append(gap)
        if not same or (gap and not last_digit(json.loads(a)["result"]["value"]["score"],
                                               json.loads(b)["result"]["value"]["score"])):
            bad.append(f"{path}：官方 {b[-300:]}，这里 {a[-300:]}")
    report(f"真实文件和官方命令行比：{len(files)} 个，不一致 {len(bad)} 个，分数末位不同 {len(off)} 个")
    if api:
        python = Magika()
        got = answers(run, files, "high_confidence", ROOT)
        wrong = 0
        for path, (dl, output, score, reason) in zip(files, got):
            r = python.identify_path(pathlib.Path(path))
            p = r.prediction
            want = (str(p.dl.label), str(p.output.label), str(p.overwrite_reason))
            if (dl, output, reason) != want or abs(score - trunc3(p.score)) > 0.001 + 1e-6:
                wrong += 1
                bad.append(f"{path}：Python 包 {want} {p.score}，这里 {(dl, output, reason, score)}")
        report(f"真实文件和官方 Python 包比：{len(files)} 个，不一致 {wrong} 个")
        report(f"耗时：本项目 {middle - start:.1f} s，官方命令行 {end - middle:.1f} s（{len(files)} 个文件，一次调用）")
    return bad


def build_tree(tmp):
    """目录、软链接、读不了的、空的、名字古怪的。返回给命令行的路径。"""
    t = pathlib.Path(tmp)
    (t / "a.md").write_text("# hi\n\nsome *markdown* text\n")
    (t / "empty").write_bytes(b"")
    (t / "tiny").write_bytes(b"ab")
    (t / "bytes").write_bytes(b"\xff\x00")
    (t / "code.py").write_text("import os\nimport sys\n\ndef main():\n    print(os.listdir(sys.argv[1]))\n")
    (t / "low").write_bytes(b"hello world this is some text")
    (t / "with space").write_text("#!/bin/sh\nset -e\necho done\n")
    (t / 'qu"ote\\name').write_text("key: value\nlist:\n  - a\n  - b\n")
    (t / "d/sub").mkdir(parents=True)
    # 按长度排和按字节排结果不同的名字，还有 UTF-16 顺序和码点顺序不同的一对
    for name in ["x.py", ".hidden", "B", "a", "aa", "b", "Z9", "é", "中", "\ufb00", "\U0001d11e", "sub/y", "sub/z z"]:
        (t / "d" / name).write_text(f"name {name}\n")
    os.symlink("a.md", t / "link")
    os.symlink("nope", t / "broken")
    os.symlink("d", t / "dlink")
    os.symlink("loop", t / "loop")
    (t / "noperm").write_text("secret text here")
    (t / "noperm").chmod(0)
    (t / "nodir").mkdir()
    (t / "nodir").chmod(0)
    return ["a.md", "empty", "tiny", "bytes", "code.py", "low", "with space", 'qu"ote\\name', "d", "link", "broken",
            "dlink", "loop", "missing", "noperm", "nodir", "nodir/x", "a.md/x", "./a.md"]


def big_content():
    """开头、结尾各不相同，中间是零：读错位置或丢掉结尾都会变。"""
    head = b"#include <stdio.h>\n#include <stdlib.h>\n\nstatic int table[256];\n\n" * 120
    tail = b"<div class=\"row\">\n  <p><a href=\"/index.html\">home</a></p>\n</div>\n</body>\n</html>\n" * 120
    return head, tail


def behaviour(run, report=print, stop_early=False):
    bad = []
    count = 0
    rounded = 0

    def same(args, cwd, stdin=b"", env=None, only_code=False):
        nonlocal count, rounded
        if stop_early and bad:
            return
        count += 1
        a = run.call(run.cli, args, cwd, stdin, env)
        b = run.call(run.official, args, cwd, stdin, env)
        matched, off = (True, 0) if only_code else same_output(a[1], b[1])
        rounded += off
        if a[0] != b[0] or not matched:
            # 从第一处不同的地方往后打印
            at = len(os.path.commonprefix([a[1], b[1]]))
            near = slice(max(at - 80, 0), at + 160)
            bad.append(f"{args[:8]} {env or ''}：官方 {b[0]} {b[1][near]!r}，这里 {a[0]} {a[1][near]!r} {a[2][-300:]!r}")

    with tempfile.TemporaryDirectory() as tmp:
        paths = build_tree(tmp)
        try:
            for flags in ([], ["-r"], ["--no-dereference"], ["--no-dereference", "-r"]):
                for style in ([], ["--json"], ["--jsonl"]):
                    same([*flags, *style, *paths], tmp)
            for style in (["-i"], ["-l"], ["-s"], ["-s", "-i"], ["-l", "-s"], ["-rs"],
                          ["--format", "%p|%l|%d|%g|%m|%e|%s|%S|%b|%%|%q|%"], ["--format=%l"]):
                same([*style, *paths], tmp)
            same(["-r", "d/", "./d", "dlink/"], tmp)
            same(["--json"], tmp)
            same(["a.md", "--", "tiny"], tmp)
            basic = str(run.repo / "tests_data" / "basic")
            for env in (None, {"COLORTERM": "truecolor"}, {"NO_COLOR": "1"}):
                same(["--colors", "-r", basic, *paths], tmp, env=env)
                same(["--colors", "--format", "%l", *paths], tmp, env=env)
            same(["-r", basic], tmp, env={"CLICOLOR_FORCE": "1"})
            same(["--no-colors", *paths], tmp, env={"CLICOLOR_FORCE": "1"})
            same(["--colors", "--jsonl", *paths], tmp)

            # 标准输入
            head, tail = big_content()
            inputs = [b"", b"a", b"hello world text", head, (head * 2)[:8192], (head * 2)[:8193],
                      head + bytes(3_000_000) + tail, (head + bytes(70_000) + tail)[:131_072 + 5]]
            for data in inputs:
                same(["--jsonl", "-"], tmp, stdin=data)
                same(["-s", "-"], tmp, stdin=data)
            same(["a.md", "-", "code.py"], tmp, stdin=head)

            # 大文件：3 GB 的稀疏文件，只应该读两头
            with open(pathlib.Path(tmp, "huge"), "wb") as f:
                f.write(head)
                f.seek(3 << 30)
                f.write(tail)
            same(["--jsonl", "huge"], tmp)
            child = subprocess.Popen([run.cli, "huge"], cwd=tmp, env=ENV, stdout=subprocess.DEVNULL)
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            count += 1
            report(f"识别 3 GB 文件的内存峰值 {usage.ru_maxrss / 1024:.0f} MB")
            if child.returncode or usage.ru_maxrss > 300 * 1024:
                bad.append(f"大文件：退出码 {child.returncode}，内存 {usage.ru_maxrss} KB")

            # 用法错误只比退出码，报错的话术不同
            for args in ([], ["--bogus"], ["-i", "-l", "a.md"], ["--json", "-l", "a.md"], ["--json", "-s", "a.md"],
                         ["--jsonl", "-i", "a.md"], ["--json", "--jsonl", "a.md"], ["--format", "x", "--json", "a.md"],
                         ["--colors", "--no-colors", "a.md"], ["-", "-"]):
                same(args, tmp, only_code=True)
            count += 1
            if run.call(run.cli, ["--prediction-mode", "sure", "a.md"], tmp)[0] != 2:
                bad.append("错的 --prediction-mode 应该退出 2")

            # 管道没有写的一端：官方会一直等，这里直接按空文件报（故意不同）
            os.mkfifo(pathlib.Path(tmp, "pipe"))
            count += 1
            r = subprocess.run([run.cli, "-l", "pipe"], cwd=tmp, env=ENV, capture_output=True, timeout=20)
            if (r.returncode, r.stdout) != (0, b"pipe: empty\n"):
                bad.append(f"管道：{r.returncode} {r.stdout!r}")

            # 读端提前关掉不报错
            count += 1
            p = subprocess.Popen([run.cli, "-r", basic], cwd=tmp, env=ENV, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE)
            p.stdout.readline()
            p.stdout.close()
            err = p.stderr.read()
            if p.wait(timeout=600) not in (0, -13) or b"Error" in err:
                bad.append(f"读端关掉：退出码 {p.returncode} {err[-300:]!r}")
        finally:
            for name in ("noperm", "nodir"):
                pathlib.Path(tmp, name).chmod(0o700)
    report(f"边角情况：{count} 项，不一致 {len(bad)} 项；输出里分数末位不同的有 {rounded} 处")
    return bad


# 名称、文件、原文、改成什么、哪一组检查应该报错
BREAKS = [
    ("结尾那块读错位置", "cmd/magika/input.mbt",
     "read_block(file, size - BLOCK.to_int64(), BLOCK)", "read_block(file, BLOCK.to_int64(), BLOCK)", "large"),
    ("标准输入丢掉结尾", "cmd/magika/input.mbt",
     "all[all.length() - BLOCK:].to_owned()", "all[BLOCK:2 * BLOCK].to_owned()", "behaviour"),
    ("置信模式没从命令行传下去", "cmd/magika/main.mbt",
     "read_ends(path), mode=flags.mode)", "read_ends(path))", "golden"),
    ("库函数忽略置信模式", "magika.mbt", "predict(ids), mode~)", "predict(ids))", "golden"),
    ("把握不够时不标出来", "internal/report/report.mbt",
     "p.overwrite_reason is LowConfidence", "p.overwrite_reason is OverwriteMap", "golden"),
    ("不理 --no-dereference", "cmd/magika/main.mbt",
     "follow_symlink=flags.follow", "follow_symlink=true", "behaviour"),
    ("目录项用自带的字符串顺序", "cmd/magika/main.mbt",
     "names.sort_by(by_name)", "names.sort()", "behaviour"),
    ("JSON 分数不截断", "internal/report/report.mbt",
     "thousandths.trunc()", "thousandths", "behaviour"),
]


def build():
    subprocess.run(BUILD, cwd=ROOT, check=True, capture_output=True)


def check_breaks(run):
    large = [p for p in map(str, sorted((run.repo / "tests_data").rglob("*")))
             if os.path.isfile(p) and os.path.getsize(p) > 8192]
    groups = {
        "golden": lambda: golden(run, report=lambda _: None, stop_early=True),
        "behaviour": lambda: behaviour(run, report=lambda _: None, stop_early=True),
        "large": lambda: real(run, large, report=lambda _: None, api=False),
    }
    missed = 0
    for name, path, old, new, group in BREAKS:
        file = ROOT / path
        source = file.read_text(encoding="utf-8")
        if source.count(old) != 1:
            sys.exit(f"弄坏“{name}”：{path} 里找不到唯一的原文，BREAKS 要跟着改")
        try:
            file.write_text(source.replace(old, new), encoding="utf-8")
            build()  # 改坏后必须还能编译，否则什么都没证明
            found = len(groups[group]())
        finally:
            file.write_text(source, encoding="utf-8")
        missed += not found
        print(f"{name}：" + (f"查出来了（{group}）" if found else "没查出来"), flush=True)
    build()
    return missed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", type=pathlib.Path, required=True)
    ap.add_argument("--official", type=pathlib.Path, required=True)
    ap.add_argument("--repo", type=pathlib.Path, required=True)
    ap.add_argument("--break", dest="breaks", action="store_true")
    a = ap.parse_args()
    if os.geteuid() == 0:
        sys.exit("不要用 root 跑：权限那几项会比不出来")
    run = Run(a)
    if a.breaks:
        return int(check_breaks(run) > 0)
    bad = golden(run) + behaviour(run) + real(run, corpus(run))
    for message in bad[:40]:
        print("  " + message)
    print(f"命令行检查：不一致 {len(bad)} 处")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
