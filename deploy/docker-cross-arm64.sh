#!/usr/bin/env bash
# Container-side cross-compile script producing a linux/arm64 binary compatible with Debian Bullseye (glibc 2.31).
set -euo pipefail

# Install cross-compiler + Debian Bullseye glibc 2.31 sysroot only if not already baked into the builder image.
if ! command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 || [ "$(readlink /usr/aarch64-linux-gnu/lib/libc.so.6 || true)" != "libc-2.31.so" ]; then
  apt-get update
  apt-get install -y --no-install-recommends gcc-aarch64-linux-gnu libc6-dev-arm64-cross
  echo "deb http://deb.debian.org/debian bullseye main" > /etc/apt/sources.list.d/bullseye.list
  apt-get update
  mkdir -p /tmp/bs
  (
    cd /tmp/bs
    apt-get download libc6-arm64-cross/bullseye libc6-dev-arm64-cross/bullseye linux-libc-dev-arm64-cross/bullseye
    for d in *.deb; do
      dpkg -x "$d" /
    done
  )
  rm -rf /tmp/bs
fi

mkdir -p dist
export CC="aarch64-linux-gnu-gcc"
export CGO_ENABLED=1
export GOOS=linux
export GOARCH=arm64

go build -trimpath -o dist/light-object-detect-go ./cmd/server
aarch64-linux-gnu-strip dist/light-object-detect-go

echo "=== Binary Info ==="
ls -lh dist/light-object-detect-go
readelf -h dist/light-object-detect-go | grep -E "Class|Machine"
echo "=== GLIBC Versions Required ==="
objdump -T dist/light-object-detect-go | grep -oE "GLIBC_[0-9.]+" | sort -Vu

