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

echo [2/2] Cross-building linux/arm64 binary via Docker (glibc 2.31 compatible, CGO_ENABLED=1)...
"%DOCKER_BIN%" info >nul 2>&1
if errorlevel 1 (
    echo Error: Docker daemon is not running. Start Docker Desktop and retry.
    goto :fail
)

set "BUILDER_IMG=light-object-detect-arm64:bullseye"
"%DOCKER_BIN%" image inspect "%BUILDER_IMG%" >nul 2>&1
if errorlevel 1 (
    echo Cached image %BUILDER_IMG% not found; using golang:bookworm fallback...
    set "BUILDER_IMG=golang:bookworm"
)

set "GOMODCACHE_DIR=%USERPROFILE%\go\pkg\mod"
for /f "delims=" %%i in ('go env GOMODCACHE 2^>nul') do set "GOMODCACHE_DIR=%%i"

"%DOCKER_BIN%" run --rm --platform linux/amd64 -v "%cd%":/app -v "%GOMODCACHE_DIR%":/go/pkg/mod -v light_detect_gocache:/root/.cache/go-build -w /app "%BUILDER_IMG%" bash /app/deploy/docker-cross-arm64.sh || goto :fail

echo Build succeeded: dist\light-object-detect-go
popd
exit /b 0

:fail
echo Build failed with errorlevel %errorlevel%.
popd
exit /b 1

