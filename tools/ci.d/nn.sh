#!/usr/bin/env bash
# nn 包的检查：权重文件和官方模型对得上，推理结果和对照版对得上。
set -euo pipefail
cd "$(dirname "$0")/../.."

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=https://raw.githubusercontent.com/google/magika/python-v1.0.3/assets
mkdir "$tmp/model"
for f in models/standard_v3_3/model.onnx models/standard_v3_3/config.min.json content_types_kb.min.json; do
  curl -fsSL --retry 5 --retry-all-errors -o "$tmp/model/$(basename "$f")" "$base/$f"
done
git clone -q --depth 1 --filter=blob:none --sparse --branch python-v1.0.3 https://github.com/google/magika "$tmp/repo"
git -C "$tmp/repo" sparse-checkout set tests_data/basic tests_data/mitra

python3 -m venv "$tmp/venv"
"$tmp/venv/bin/pip" install -q numpy onnx onnxruntime
py="$tmp/venv/bin/python"

"$py" tools/nn_gen.py "$tmp/model" "$tmp/weights.mbt"
cmp "$tmp/weights.mbt" nn/weights.mbt

echo "机器：$(lscpu | sed -n 's/^Model name: *//p')，$(nproc) 核，$(free -g | awk '/^Mem:/{print $2}') GB 内存"
moon build --release --target native nn/eval
"$py" tools/nn_check.py --model "$tmp/model" --repo "$tmp/repo" --target native
"$py" tools/nn_check.py --model "$tmp/model" --repo "$tmp/repo" --target wasm-gc --limit 24
"$py" tools/nn_check.py --model "$tmp/model" --repo "$tmp/repo" --target js --limit 8

# 打包后在一个没有模型文件的独立工程里用一次
rm -rf _build/publish
moon package >/dev/null
zip=$(find _build/publish -name '*.zip' | head -1)
echo "打包后 $(stat -c %s "$zip") 字节"
mkdir -p "$tmp/ws/app"
unzip -q "$zip" -d "$tmp/ws/magika"
printf 'name = "consumer/app"\n\nversion = "0.1.0"\n\nimport {\n  "skitse/magika@0.1.0",\n}\n' > "$tmp/ws/app/moon.mod"
printf 'import {\n  "skitse/magika",\n  "skitse/magika/nn",\n}\n\npkgtype(kind: "executable")\n' > "$tmp/ws/app/moon.pkg"
cat > "$tmp/ws/app/main.mbt" <<'MBT'
///|
fn main {
  let model = @nn.Model::load()
  let probabilities = model.predict(Array::make(@nn.INPUT_LEN, 256))
  let result = @magika.identify(b"#!/bin/sh\necho hi\n")
  println("consumer ok \{probabilities.length()} \{result.output.label}")
}
MBT
(cd "$tmp/ws" && moon work init magika app && moon run --release --target native app)
