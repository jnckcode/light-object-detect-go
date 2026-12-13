@echo off
REM Build linux/arm64 binary with CGO_ENABLED=1 via Docker from Windows cmd.exe.
setlocal

set "DOCKER_BIN=docker"
where docker >nul 2>&1
if errorlevel 1 (
    if exist "%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin\docker.exe" (
        set "PATH=%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin;%PATH%"
        set "DOCKER_BIN=%LOCALAPPDATA%\Programs\DockerDesktop\resources\bin\docker.exe"
    ) else if exist "%ProgramFiles%\Docker\Docker\resources\bin\docker.exe" (
        set "PATH=%ProgramFiles%\Docker\Docker\resources\bin;%PATH%"
        set "DOCKER_BIN=%ProgramFiles%\Docker\Docker\resources\bin\docker.exe"
    ) else (
        echo Error: docker.exe not found in PATH or standard Docker Desktop locations.
        exit /b 1
    )
)

set "PROJECT_DIR=%~dp0.."
pushd "%PROJECT_DIR%" || exit /b 1

if not exist dist mkdir dist

echo [1/2] Running go vet ./... on host...
go vet ./... || goto :fail

echo [2/2] Cross-building linux/arm64 binary via Docker (native amd64 + gcc-aarch64-linux-gnu, CGO_ENABLED=1)...
"%DOCKER_BIN%" run --rm --platform linux/amd64 -v "%cd%":/app -w /app golang:bookworm bash -c "apt-get update && apt-get install -y --no-install-recommends gcc-aarch64-linux-gnu libc6-dev-arm64-cross && CC=aarch64-linux-gnu-gcc CGO_ENABLED=1 GOOS=linux GOARCH=arm64 go build -ldflags=\"-s -w\" -o dist/light-object-detect-go ./cmd/server" || goto :fail

echo Build succeeded: dist\light-object-detect-go
popd
exit /b 0

:fail
echo Build failed with errorlevel %errorlevel%.
popd
exit /b 1

