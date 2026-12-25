#!/usr/bin/env bash
# 命令行工具：装一次，再和官方 magika 1.0.3 端到端比对。官方数据现场下载。
set -euo pipefail
cd "$(dirname "$0")/../.."

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -c advice.detachedHead=false clone -q --depth 1 --branch python-v1.0.3 https://github.com/google/magika "$work/magika"
python3 -m venv "$work/venv"
"$work/venv/bin/pip" install -q numpy onnx magika==1.0.3

# README 里写的装法
moon install ./cmd/magika --bin "$work/bin"
cli="$work/bin/magika"
"$cli" --version
"$cli" --help
echo "程序大小 $(stat -c %s "$cli") 字节"
TIMEFORMAT='识别一个小文件（含启动、装权重）%3R s'
time "$cli" tools/ci.sh
TIMEFORMAT='官方命令行识别同一个文件 %3R s'
time "$work/venv/bin/magika" tools/ci.sh
TIMEFORMAT='只启动、不跑模型 %3R s'
time "$cli" /dev/null

echo "README 里引用的输出："
"$cli" -s README.md LICENSE moon.mod tools/reference.py magika.mbt .github/workflows/ci.yml nn
"$cli" -r -l feature/internal
printf '#!/bin/sh\necho hi\n' | "$cli" -
"$cli" --jsonl tools/ci.sh
echo "示例："
moon run --release --target native examples/identify

build=(moon build --release --target native cmd/magika)
"${build[@]}"
built=_build/native/release/build/cmd/magika/magika.exe
check=("$work/venv/bin/python" tools/check_cli.py --cli "$built" --official "$work/venv/bin/magika" --repo "$work/magika")
"${check[@]}"
"${check[@]}" --break
git diff --exit-code
