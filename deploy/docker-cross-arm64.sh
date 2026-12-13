#!/usr/bin/env bash
# Container-side cross-compile script producing a linux/arm64 binary compatible with glibc >= 2.31 (Debian Bullseye+).
set -euo pipefail

ZIG_VER="0.13.0"
ZIG_DIR="/opt/zig-linux-x86_64-${ZIG_VER}"

if [ ! -x "${ZIG_DIR}/zig" ]; then
  apt-get update
  apt-get install -y --no-install-recommends xz-utils curl ca-certificates
  mkdir -p /opt
  curl -fL "https://ziglang.org/download/${ZIG_VER}/zig-linux-x86_64-${ZIG_VER}.tar.xz" -o /tmp/zig.tar.xz
  tar -xJf /tmp/zig.tar.xz -C /opt
  rm -f /tmp/zig.tar.xz
fi

mkdir -p dist
export CC="${ZIG_DIR}/zig cc -target aarch64-linux-gnu.2.31"
export CXX="${ZIG_DIR}/zig c++ -target aarch64-linux-gnu.2.31"
export CGO_ENABLED=1
export GOOS=linux
export GOARCH=arm64

go build -ldflags="-s -w" -o dist/light-object-detect-go ./cmd/server

echo "=== Binary Info ==="
ls -lh dist/light-object-detect-go
readelf -h dist/light-object-detect-go | grep -E "Class|Machine"
echo "=== GLIBC Versions Required ==="
objdump -T dist/light-object-detect-go | grep -oE "GLIBC_[0-9.]+" | sort -Vu

