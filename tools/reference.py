"""官方 Magika 1.0.3（模型 standard_v3_3）识别流程的 NumPy 重写，是 MoonBit 版的对照。

    reference.py --model 模型目录 文件或目录…      模型原始输出和官方 ONNX 比
    reference.py --model 模型目录 --golden 仓库    完整结果和官方仓库里的标准答案比

模型目录放 model.onnx、config.min.json、content_types_kb.min.json。
仓库是 google/magika 在 python-v1.0.3 这个标签上的代码。
退出码：0 全部一致，1 有不一致，2 没有可比的东西。
"""
import argparse
import base64
import gzip
import json
import pathlib
import sys

import numpy as np
import onnx
from onnx import numpy_helper

MODES = ("high_confidence", "medium_confidence", "best_guess")
TOLERANCE = 1e-4  # 和标准答案比分数时允许的差


def features(data, beg_size, end_size, block_size, pad):
    """开头去掉前面的空白、结尾去掉后面的空白，各取一段，不够的补 pad。"""
    head = data[:block_size].lstrip()[:beg_size]
    tail = data[-block_size:].rstrip()[-end_size:]
    return [*head, *[pad] * (beg_size - len(head))], [*[pad] * (end_size - len(tail)), *tail]


class Magika:
    def __init__(self, folder):
        path = pathlib.Path(folder)
        self.w = [numpy_helper.to_array(i) for i in onnx.load(path / "model.onnx").graph.initializer]
        c = json.loads((path / "config.min.json").read_text(encoding="utf-8"))
        self.beg, self.end, self.block, self.pad = c["beg_size"], c["end_size"], c["block_size"], c["padding_token"]
        self.min_size, self.labels = c["min_file_size_for_dl"], c["target_labels_space"]
        self.medium, self.thresholds, self.renames = c["medium_confidence_threshold"], c["thresholds"], c["overwrite_map"]
        kb = json.loads((path / "content_types_kb.min.json").read_text(encoding="utf-8"))
        self.is_text = {name: info["is_text"] for name, info in kb.items()}

    def features(self, data):
        head, tail = features(data, self.beg, self.end, self.block, self.pad)
        return np.array(head + tail, np.int32)

    def gelu(self, x):
        return x * 0.5 * (1 + np.tanh(self.w[18] * (x + self.w[16] * x**3)))

    def norm(self, x, scale, bias, axis):
        mean = x.mean(axis, keepdims=True)
        var = np.maximum((x * x).mean(axis, keepdims=True) - mean * mean, 0)
        return (x - mean) / np.sqrt(var + self.w[15]) * scale + bias

    def scores(self, x):
        w = self.w
        h = self.gelu(w[19][x] + w[8][0]).reshape(512, 256)  # 查表，每 4 个字节并成一行
        h = self.norm(h, w[6][0], w[5][0], 0)
        windows = np.lib.stride_tricks.sliding_window_view(h, 5, axis=0)
        h = np.einsum("tcw,ocw->to", windows, w[9][..., 0], optimize=True) + w[23][0, :, 0]  # 宽 5 的一维卷积
        h = self.gelu(h).max(0)[None]  # 每个通道取最大
        z = (self.norm(h, w[4], w[3], 1) @ w[14] + w[7])[0]
        z = np.exp(z - z.max())
        return z / z.sum()

    def decide(self, dl, score, mode):
        """模型给出的类别和分数，变成最后报给用户的类别和改写原因。"""
        output = self.renames.get(dl, dl)
        threshold = {"high_confidence": self.thresholds.get(dl, self.medium),
                     "medium_confidence": self.medium, "best_guess": 0.0}[mode]
        if score >= threshold:
            return output, "none" if output == dl else "overwrite_map"
        output = "txt" if self.is_text[output] else "unknown"
        return output, "none" if output == dl else "low_confidence"

    def identify(self, data, mode="high_confidence"):
        if not data:
            return {"dl": "undefined", "output": "empty", "score": 1.0, "overwrite_reason": "none"}
        if len(data) >= self.min_size:
            x = self.features(data)
            # 去掉空白后，开头不足 min_size 个字节的，也不进模型
            if x[self.min_size - 1] != self.pad:
                p = self.scores(x)
                i = int(p.argmax())
                output, reason = self.decide(self.labels[i], float(p[i]), mode)
                return {"dl": self.labels[i], "output": output, "score": float(p[i]), "overwrite_reason": reason}
        try:
            data[: self.block].decode("utf-8")
            output = "txt"
        except UnicodeDecodeError:
            output = "unknown"
        return {"dl": "undefined", "output": output, "score": 1.0, "overwrite_reason": "none"}


def load_golden(repo, name):
    with gzip.open(repo / "tests_data" / "reference" / f"{name}.json.gz") as f:
        return json.load(f)


def check_golden(m, repo):
    """逐条和官方标准答案比，返回不一致的条数。"""
    bad = 0
    cases = load_golden(repo, "features_extraction_examples")
    wrong = 0
    for c in cases:
        a = c["args"]
        head, tail = features(base64.b64decode(c["content_base64"]), a["beg_size"], a["end_size"], a["block_size"], a["padding_token"])
        wrong += head != c["features"]["beg"] or tail != c["features"]["end"]
    print(f"取特征：{len(cases)} 条，不一致 {wrong} 条")
    bad += wrong
    for kind in ("by_content", "by_path"):
        cases = load_golden(repo, f"standard_v3_3-inference_examples_{kind}")
        wrong, worst = 0, 0.0
        for c in cases:
            data = base64.b64decode(c["content_base64"]) if kind == "by_content" else (repo / c["path"]).read_bytes()
            want, got = c["prediction"], m.identify(data, c["prediction_mode"])
            diff = abs(want["score"] - got["score"])
            worst = max(worst, diff)
            if diff > TOLERANCE or any(want[k] != got[k] for k in ("dl", "output", "overwrite_reason")):
                wrong += 1
                print(f"不一致 {c.get('path', c.get('content_base64', '')[:40])}（{c['prediction_mode']}）：官方 {want}，这里 {got}")
        print(f"识别结果 {kind}：{len(cases)} 条，不一致 {wrong} 条，最大分数差 {worst:.2g}")
        bad += wrong
    return bad


def check_onnx(m, model, paths):
    import onnxruntime as ort

    official = ort.InferenceSession(str(pathlib.Path(model) / "model.onnx"), providers=["CPUExecutionProvider"])
    files = sorted({f for p in paths for f in (p.rglob("*") if p.is_dir() else [p]) if f.is_file() and f.stat().st_size})
    if not files:
        print("没有可比的文件", file=sys.stderr)
        return 2
    wrong, worst = 0, 0.0
    for f in files:
        x = m.features(f.read_bytes())
        want, got = official.run(None, {"bytes": x[None]})[0][0], m.scores(x)
        worst = max(worst, float(abs(want - got).max()))
        if want.argmax() != got.argmax():
            wrong += 1
            print(f"不一致 {f}：官方 {m.labels[want.argmax()]}，这里 {m.labels[got.argmax()]}")
    print(f"{len(files)} 个文件，类别不一致 {wrong} 个，最大概率差 {worst:.2g}")
    return 1 if wrong else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model")
    ap.add_argument("--golden", type=pathlib.Path, help="python-v1.0.3 的 google/magika 目录")
    ap.add_argument("paths", nargs="*", type=pathlib.Path)
    a = ap.parse_args()
    if not a.golden and not a.paths:
        ap.error("给出文件，或者用 --golden")
    m = Magika(a.model)
    code = int(check_golden(m, a.golden) > 0) if a.golden else 0
    return max(code, check_onnx(m, a.model, a.paths)) if a.paths else code


if __name__ == "__main__":
    sys.exit(main())
