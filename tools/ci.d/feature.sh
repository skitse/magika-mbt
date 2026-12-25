#!/usr/bin/env bash
# feature 包和官方 magika 1.0.3 比对。官方数据现场下载，不进仓库。
set -euo pipefail
cd "$(dirname "$0")/../.."

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
raw=https://raw.githubusercontent.com/google/magika/python-v1.0.3/assets
mkdir "$work/model"
for f in models/standard_v3_3/model.onnx models/standard_v3_3/config.min.json content_types_kb.min.json; do
  curl -fsSL --retry 5 --retry-all-errors -o "$work/model/${f##*/}" "$raw/$f"
done
git -c advice.detachedHead=false clone -q --depth 1 --branch python-v1.0.3 https://github.com/google/magika "$work/magika"
python3 -m venv "$work/venv"
"$work/venv/bin/pip" install -q numpy onnx magika==1.0.3
python=$work/venv/bin/python

# 提交进仓库的类别表必须就是生成脚本的产物
"$python" tools/gen_types.py --model "$work/model"
moon fmt
git diff --exit-code

"$python" tools/check_feature.py --model "$work/model" --golden "$work/magika"
"$python" tools/check_feature.py --model "$work/model" --golden "$work/magika" --break
git diff --exit-code
