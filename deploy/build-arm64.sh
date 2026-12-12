#!/usr/bin/env bash
# Build linux/arm64 binary natively on Armbian STB (HG680P / HG860P) or ARM64 Linux.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

mkdir -p dist

if ! command -v gcc >/dev/null 2>&1; then
  echo "Error: gcc not found. Install build tools: sudo apt update && sudo apt install -y build-essential libsqlite3-dev" >&2
  exit 1
fi

echo "[1/3] Formatting and vetting Go packages..."
go fmt ./...
CGO_ENABLED=1 go vet ./...

echo "[2/3] Running unit tests..."
CGO_ENABLED=1 go test ./...

echo "[3/3] Building linux/arm64 release binary (-ldflags=\"-s -w\")..."
CGO_ENABLED=1 GOOS=linux GOARCH=arm64 go build -ldflags="-s -w" -o dist/light-object-detect-go ./cmd/server

echo "Build complete: ${PROJECT_DIR}/dist/light-object-detect-go"
echo "Reminder: ensure libonnxruntime.so (linux-aarch64) is in /usr/local/lib and run 'sudo ldconfig'."

