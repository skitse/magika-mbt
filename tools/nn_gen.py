"""从官方 model.onnx 生成 nn/weights.mbt。

    nn_gen.py 模型目录 [输出文件]

权重按推理时的读法重排，一个张量一组 Bytes 字面量（小端 32 位浮点）。
"""
import hashlib
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reference import Magika  # noqa: E402  张量下标只写在对照版里一处

SHA256 = "fe2d2eb49c5f88a9e0a6c048e15d6ffdf86235519c2afc535044de433169ec8c"
CHUNK = 4096  # 每个字面量的字节数，必须是 4 的倍数


def tensors(w):
    yield "embed", "字节查表，257 行 × 64", w[19]
    yield "embed_bias", "64", w[8]
    yield "norm0_scale", "512", w[6]
    yield "norm0_bias", "512", w[5]
    # 原形状 (输出 512, 输入 256, 宽 5, 1)，改成 (输出, 宽, 输入)，和特征图的内存顺序一致
    yield "conv", "卷积核，512 行 × (5 × 256)", w[9][..., 0].transpose(0, 2, 1)
    yield "conv_bias", "512", w[23]
    yield "norm1_scale", "512", w[4]
    yield "norm1_bias", "512", w[3]
    yield "dense", "输出层，214 行 × 512", w[14].T
    yield "dense_bias", "214", w[7]


def literal(name, note, a):
    data = np.ascontiguousarray(a, "<f4").tobytes()
    out = [f"///|\n/// {note}。\nlet weights_{name} : Array[Bytes] = [\n"]
    for i in range(0, len(data), CHUNK):
        out.append('  b"' + "".join(f"\\x{b:02x}" for b in data[i:i + CHUNK]) + '",\n')
    out.append("]\n\n")
    return "".join(out)


def main():
    model = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parent.parent / "nn" / "weights.mbt"
    got = hashlib.sha256((model / "model.onnx").read_bytes()).hexdigest()
    if got != SHA256:
        sys.exit(f"model.onnx 的 sha256 是 {got}，不是固定版本 {SHA256}")
    head = ("// 由 tools/nn_gen.py 生成，不要手改。\n"
            "// 权重来自 Google Magika 的模型 standard_v3_3（Apache-2.0），\n"
            "// https://github.com/google/magika/tree/python-v1.0.3/assets/models/standard_v3_3\n\n")
    body = "".join(literal(*t) for t in tensors(Magika(model).w))
    out.write_text(head + body.rstrip("\n") + "\n", encoding="utf-8", newline="\n")
    print(f"写好 {out}：{out.stat().st_size} 字节")


if __name__ == "__main__":
    main()
