@echo off
REM Build linux/arm64 binary with CGO_ENABLED=1 via Docker from Windows cmd.exe.
setlocal

set "PROJECT_DIR=%~dp0.."
pushd "%PROJECT_DIR%" || exit /b 1

if not exist dist mkdir dist

echo [1/2] Running go vet ./... on host...
go vet ./... || goto :fail

echo [2/2] Cross-building linux/arm64 binary via Docker (CGO_ENABLED=1)...
docker run --rm --platform linux/arm64 -v "%cd%":/app -w /app golang:bookworm bash -c "apt-get update && apt-get install -y --no-install-recommends libsqlite3-dev && CGO_ENABLED=1 GOOS=linux GOARCH=arm64 go build -ldflags=\"-s -w\" -o dist/light-object-detect-go ./cmd/server" || goto :fail

echo Build succeeded: dist\light-object-detect-go
popd
exit /b 0

:fail
echo Build failed with errorlevel %errorlevel%.
popd
exit /b 1

