#!/usr/bin/env bash
# 持续集成跑的就是这一份。装了 MoonBit 的机器上也能直接跑。
set -euo pipefail
cd "$(dirname "$0")/.."

moon version --all

moon update
moon check --deny-warn
moon fmt && git diff --exit-code
moon build --release
moon test --release

# 各部分自己的检查，一个文件一件事，互不依赖
for f in tools/ci.d/*.sh; do
  [ -e "$f" ] || continue
  echo "== $f"
  bash "$f"
done
