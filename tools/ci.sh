#!/usr/bin/env bash
# 持续集成跑的就是这一份。装了 MoonBit 的机器上也能直接跑。
set -euo pipefail
cd "$(dirname "$0")/.."

moon version --all

if [ ! -f moon.mod.json ] && [ ! -f moon.mod ]; then
  # 还没有 MoonBit 代码时，打印官方模板，写第一版时照着它的格式
  tmp=$(mktemp -d)
  (cd "$tmp" && moon new probe && cd probe && find . -type f -not -path './.git/*' -print -exec sed 's/^/    /' {} \; && moon check && moon test)
  exit 0
fi

moon update
moon check --deny-warn
moon build --release
moon test --release
