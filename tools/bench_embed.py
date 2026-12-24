"""试验：故意弄坏权重或算式，看 nn 包的检查报不报错。只在试验分支用。"""
import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def flip_sign(src, tensor, index):
    """把某个张量第 index 个数（在第一块里）的符号位翻过来。"""
    at = src.index('b"', src.index(f"let weights_{tensor} ")) + 2 + (index * 4 + 3) * 4
    assert src[at:at + 2] == "\\x"
    return src[:at + 2] + f"{int(src[at + 2:at + 4], 16) ^ 0x80:02x}" + src[at + 4:]


def replace(old, new):
    def apply(src):
        assert src.count(old) == 1, old
        return src.replace(old, new)
    return apply


MUTATIONS = [
    ("权重：第二个归一化的 1 个缩放值变号", "weights.mbt", lambda s: flip_sign(s, "norm1_scale", 0)),
    ("权重：655360 个卷积权重里 1 个变号", "weights.mbt", lambda s: flip_sign(s, "conv", 0)),
    ("算式：GELU 常数 0.044715 改成 0.0447", "nn.mbt", replace("0.044715", "0.0447")),
    ("算式：归一化防除零常数 1e-6 改成 1e-5", "nn.mbt", replace("1.0e-6", "1.0e-5")),
    ("算式：卷积少走最后一个位置", "nn.mbt", replace("(STEPS - 5)", "(STEPS - 6)")),
]


def sh(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=600)


def main():
    tmp = pathlib.Path(tempfile.mkdtemp())
    base = "https://raw.githubusercontent.com/google/magika/python-v1.0.3/assets"
    (tmp / "model").mkdir()
    for f in ("models/standard_v3_3/model.onnx", "models/standard_v3_3/config.min.json", "content_types_kb.min.json"):
        sh(f"curl -fsSL -o {tmp}/model/{f.split('/')[-1]} {base}/{f}", tmp).check_returncode()
    sh(f"git clone -q --depth 1 --filter=blob:none --sparse --branch python-v1.0.3 https://github.com/google/magika repo && "
       "git -C repo sparse-checkout set tests_data/basic tests_data/mitra && "
       "python3 -m venv venv && venv/bin/pip install -q numpy onnx onnxruntime", tmp).check_returncode()
    for name, file, change in MUTATIONS:
        work = tmp / "work"
        shutil.rmtree(work, ignore_errors=True)
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("_build", ".git"))
        path = work / "nn" / file
        path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"\n### {name}", flush=True)
        if file == "weights.mbt":
            sh(f"{tmp}/venv/bin/python tools/nn_gen.py {tmp}/model {tmp}/weights.mbt", work).check_returncode()
            print("和重新生成的权重文件比：cmp 退出码", sh(f"cmp {tmp}/weights.mbt nn/weights.mbt", work).returncode)
        sh("moon build --release --target native nn/eval", work).check_returncode()
        r = sh(f"{tmp}/venv/bin/python tools/nn_check.py --model {tmp}/model --repo {tmp}/repo", work)
        print("\n".join(r.stdout.strip().splitlines()[-3:]))
        print("nn_check 退出码", r.returncode, flush=True)


main()
