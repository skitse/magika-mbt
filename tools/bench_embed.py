"""试验：nn 和 feature 两个包接起来，和官方标准答案（按内容）比。只在试验分支用。"""
import base64
import gzip
import json
import pathlib
import struct
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODES = ("high_confidence", "medium_confidence", "best_guess")


def main():
    repo = pathlib.Path(tempfile.mkdtemp()) / "repo"
    subprocess.run(f"git clone -q --depth 1 --filter=blob:none --sparse --branch python-v1.0.3 https://github.com/google/magika {repo} && "
                   f"git -C {repo} sparse-checkout set tests_data/reference", shell=True, check=True)
    with gzip.open(repo / "tests_data/reference/standard_v3_3-inference_examples_by_content.json.gz") as f:
        cases = json.load(f)
    subprocess.run(["moon", "build", "--release", "--target", "native", "smoke"], cwd=ROOT, check=True)
    exe = next((ROOT / "_build/native/release/build/smoke").glob("*.exe"))
    bad, total, skipped, worst = 0, 0, 0, 0.0
    for c in cases:
        data = base64.b64decode(c["content_base64"])
        if len(data) > 60000:  # 命令行参数放不下
            skipped += 1
            continue
        r = subprocess.run([str(exe), "x:" + data.hex()], capture_output=True, text=True, check=True)
        rows = [l.split() for l in r.stdout.splitlines() if l.startswith("R ")]
        got = rows[MODES.index(c["prediction_mode"])]
        score = struct.unpack("<f", struct.pack("<I", int(got[3])))[0]
        want = c["prediction"]
        diff = abs(want["score"] - score)
        worst = max(worst, diff)
        total += 1
        if (got[1], got[2]) != (want["dl"], want["output"]) or diff > 1e-4:
            bad += 1
            print("不一致", c["prediction_mode"], want, got)
    print(f"按内容的标准答案：比了 {total} 条，跳过 {skipped} 条，不一致 {bad} 条，最大分数差 {worst:.2g}")
    if bad:
        raise SystemExit(1)


main()
