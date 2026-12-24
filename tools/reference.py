"""用 NumPy 重写 Magika standard_v3_3 的推理，并和官方 ONNX 模型逐个文件比对。

    reference.py --model 模型目录 文件或目录…

退出码：0 类别全部一致，1 有不一致，2 没有可比的文件。
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


class Magika:
    def __init__(self, folder):
        path = pathlib.Path(folder)
        self.w = [numpy_helper.to_array(i) for i in onnx.load(path / "model.onnx").graph.initializer]
        c = json.loads((path / "config.min.json").read_text(encoding="utf-8"))
        self.beg, self.end, self.block = c["beg_size"], c["end_size"], c["block_size"]
        self.pad, self.labels = c["padding_token"], c["target_labels_space"]

    def features(self, data):
        """开头去掉前面的空白、结尾去掉后面的空白，各取一段，不够的补 pad。"""
        head = data[: self.block].lstrip()[: self.beg]
        tail = data[-self.block:].rstrip()[-self.end:]
        return np.array([*head, *[self.pad] * (self.beg - len(head)), *[self.pad] * (self.end - len(tail)), *tail], np.int32)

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="model")
    ap.add_argument("paths", nargs="+", type=pathlib.Path)
    a = ap.parse_args()
    m = Magika(a.model)
    official = ort.InferenceSession(str(pathlib.Path(a.model) / "model.onnx"), providers=["CPUExecutionProvider"])
    files = sorted({f for p in a.paths for f in (p.rglob("*") if p.is_dir() else [p]) if f.is_file() and f.stat().st_size})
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


if __name__ == "__main__":
    sys.exit(main())
