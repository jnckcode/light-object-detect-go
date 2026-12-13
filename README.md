# Light Object Detect Go

[![Go](https://img.shields.io/badge/Go-1.22%2B-00ADD8?logo=go&logoColor=white)](https://go.dev/)
[![Target](https://img.shields.io/badge/Target-linux%2Farm64%20(S905X)-2563EB)](#hardware--resource-budget)
[![Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20(CGo)-0F766E)](#dual-model-onnx-engine)
[![Drop--in](https://img.shields.io/badge/lightNVR-Drop--in%20Compatible-E60028)](#lightnvr-integration)
[![Upstream](https://img.shields.io/badge/Rewrite%20of-opensensor%2Flight--object--detect-181717?logo=github)](https://github.com/opensensor/light-object-detect)

> [!NOTE]
> **Unofficial Go Rewrite of [`opensensor/light-object-detect`](https://github.com/opensensor/light-object-detect)**  
> Repositori ini adalah **rewrite penuh dalam bahasa Go** dari proyek resmi **[https://github.com/opensensor/light-object-detect](https://github.com/opensensor/light-object-detect)** (Python / FastAPI / Uvicorn, berlisensi GPL-3.0). Proyek ini dirancang sebagai *drop-in sidecar replacement* yang kompatibel dengan protokol **lightNVR**, sekaligus memangkas konsumsi RAM dan overhead runtime agar berjalan stabil di perangkat ARM64 ber-RAM terbatas (**STB HG680P / HG860P, Amlogic S905X, 2 GB RAM, Armbian Linux**).

---

## Upstream Attribution & Comparison

Seluruh kontrak utama endpoint **lightNVR**, daftar 80 kelas COCO, serta algoritma *fixed-budget tiled detection* (`tiles`, `min_object_px`, `tile_period`) diadaptasi dari repositori resmi [`opensensor/light-object-detect`](https://github.com/opensensor/light-object-detect).

| Aspect | Official Python Repo (`opensensor/light-object-detect`) | This Go Rewrite (`light-object-detect-go`) |
| :--- | :--- | :--- |
| **Upstream URL** | [`github.com/opensensor/light-object-detect`](https://github.com/opensensor/light-object-detect) | Single-binary Go rewrite (`net/http` + `onnxruntime_go`) |
| **Runtime Stack** | Python 3.14 + FastAPI + Uvicorn + Pillow + NumPy | Static Go binary + `image/jpeg` + `x/image/draw` + `sync.Pool` |
| **Target Hardware** | General x86_64 / Docker / GPU / EdgeTPU / OpenVINO | Embedded `linux/arm64` (STB S905X, 2 GB DDR3, eMMC/SD) |
| **Config & State** | `.env` file (`pydantic-settings`) | Zero-config Web UI + SQLite WAL (`atomic.Pointer` RAM cache) |
| **Models Supported** | ONNX (`yolo26`, `yolov8`, `yolo11`), TFLite, EdgeTPU, OpenCV, Moondream | ONNX Dual-Model (`yolo26n` NMS-free & `yolov8n` Pure Go NMS) with hot-swap |
| **Monitoring UI** | API-only | Embedded Modern Soft UI (~37 KB) + live WebSocket `/ws` & sandbox |

---

## Highlights

- **Drop-In lightNVR Compatible:** Exposes `POST /api/v1/detect` (`multipart/form-data`), `GET /health`, and `GET /api/v1/backends` with query/form parameter support (`stream`, `filter_classes`, `tiles`, `min_object_px`, `tile_period`, `confidence_threshold`, `backend`) and silently ignores unrecognized parameters.
- **Zero-Disk Request Pipeline:** Decodes JPEG/PNG directly in RAM, crops tiles via zero-copy `image.SubImage`, and recycles letterbox `RGBA` and `float32` NCHW buffers using `sync.Pool`—no OpenCV/GoCV and no temp files written to disk or `/dev/shm`.
- **Dual-Model Auto-Detection & Hot-Swap:** Inspects ONNX tensor shapes at load time to route between **YOLO26n** (`[1, 300, 6]` NMS-free default) and **YOLOv8n / YOLO11n** (`[1, 84, N]` + Pure Go class-aware NMS). Hot-swaps models via Web UI under `sync.RWMutex`, calling `Destroy()` on the old CGo session before loading the new one.
- **Fixed-Budget Tiled Detection:** Resolves small/distant objects (e.g., 60 px persons on 1080p feeds) with aspect-matched crops, clock-aligned `tile_period` rotation per `stream`, and cross-tile NMS that prefers intact boxes over edge-clipped fragments.
- **Flash-Friendly SQLite WAL Store:** Stores default settings in SQLite (`journal_mode=WAL`, `synchronous=NORMAL`, `temp_store=MEMORY`), serves per-frame reads from an `atomic.Pointer` RAM cache, and flushes aggregated stream stats every 60 seconds.
- **Embedded Modern Soft UI:** Zero-build-tool Vanilla HTML5/CSS3/ES6 dashboard (~37 KB embedded via `//go:embed`) with live `/ws` WebSocket telemetry, bounding box & tile grid canvas overlay, interactive sandbox, and zero-config settings drawer.

---

## Architecture

```mermaid
flowchart LR
    NVR["lightNVR / Browser"] -->|"POST /api/v1/detect"| HTTP["net/http Router (RAM Multipart)"]
    HTTP -->|"Lock-free Defaults"| CACHE["store.Repository (SQLite WAL + RAM Cache)"]
    HTTP -->|"Zero-Copy SubImage"| TILER["internal/tiler (PlanTiles + NextTiles)"]
    TILER -->|"Pooled NCHW float32"| ORT["internal/inference (yalue/onnxruntime_go 1-Thread)"]
    ORT -->|"[1, 300, 6]"| Y26["DecodeYOLO26 (NMS-Free)"]
    ORT -->|"[1, 84, N]"| Y8["DecodeYOLOv8 + ApplyNMS"]
    Y26 --> MERGE["RemapBoxes + MergeTileDetections"]
    Y8 --> MERGE
    MERGE -->|"HTTP 200 JSON (bbox + bbox_norm)"| NVR
    MERGE -->|"Drop-if-Full Preview"| WS["Hub /ws -> Modern Soft UI"]
```

### Hardware & Resource Budget

Target device: **STB HG680P / HG860P** (Amlogic S905X, 4x Cortex-A53 @ 1.5 GHz, 2048 MB DDR3, eMMC/MicroSD).

| Component | Target RAM | Notes |
| :--- | :---: | :--- |
| **OS Armbian + lightNVR** | ~550 MB | Co-located or running over LAN |
| **Go Binary + HTTP/WS** | ~28 MB | Single binary with embedded `web/` assets |
| **ONNX Runtime (`libonnxruntime.so`)** | ~95 MB | 1 active model session, `IntraOpNumThreads=1`, `InterOpNumThreads=1` |
| **`sync.Pool` Buffers** | ~12 MB | Reused letterbox RGBA and `float32` NCHW tensor slices |
| **Total `light-object-detect-go`** | **~135 MB** | Protected by `MemoryMax=300M` in `systemd` |

---

## Dual-Model ONNX Engine

Place `.onnx` model files inside the `models/` directory (models are intentionally not embedded so you can swap them without recompiling).

| Characteristic | YOLO26n (Default) | YOLOv8n / YOLO11n |
| :--- | :--- | :--- |
| **Example File** | `models/yolo26n_int8_416x256.onnx` | `models/yolov8n_int8_416x256.onnx` |
| **Input Tensor** | `float32[1, 3, H, W]` (RGB `0.0–1.0`) | `float32[1, 3, H, W]` (RGB `0.0–1.0`) |
| **Output Tensor** | `float32[1, 300, 6]` | `float32[1, 84, N]` |
| **Post-Processing** | Direct score filter (**NMS-Free**) | In-place transpose + **Pure Go NMS** |
| **Typical S905X Latency** | ~45–60 ms / inference | ~65–85 ms / inference |

---

## API Reference

### `POST /api/v1/detect`

Accepts `multipart/form-data` with field `file` (JPEG/PNG). Parameters can be passed via URL query string or form fields (query string takes precedence; omitted values fall back to the cached SQLite settings).

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `stream` | `string` | `"default"` | Camera/stream ID; isolates tile rotation state and telemetry stats |
| `backend` | `string` | `"onnx"` | Inference backend (`onnx`; `tflite` is accepted as an alias) |
| `confidence_threshold` | `float` | `0.35` | Minimum confidence score (`0.01–1.0`, UI default `0.35`) |
| `filter_classes` | `string` | `""` | Comma-separated COCO labels (e.g., `person,car,motorcycle`) |
| `tiles` | `int` | `1` | Fixed inference budget per frame (`1` disables tiling; max `32`) |
| `min_object_px` | `int` | `60` | Minimum target object size in source frame pixels |
| `tile_period` | `float` | `1.0` | Rotation period in seconds (match your lightNVR call interval) |
| `tile_overlap` | `float` | `0.25` | Fractional overlap between adjacent crop tiles (`0.0–0.99`) |

**Example Request:**

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/detect?stream=driveway&filter_classes=person,car&tiles=4&min_object_px=60&tile_period=1" \
  -F "file=@frame.jpg"
```

**Example Response (`200 OK`):**

```json
{
  "success": true,
  "backend": "onnx",
  "filename": "frame.jpg",
  "model": "yolo26n",
  "stream": "driveway",
  "process_time_ms": 52,
  "inference_time_ms": 52.4,
  "image_width": 1920,
  "image_height": 1080,
  "tile_info": {
    "enabled": true,
    "total_tiles": 4,
    "active_tile_index": 2,
    "selected_tiles": [0, 2, 3, 1],
    "grid_boxes": [
      [0, 0, 0.562, 1],
      [0.438, 0, 1, 1]
    ]
  },
  "detections": [
    {
      "label": "person",
      "confidence": 0.884,
      "bounding_box": {
        "x_min": 0.2145,
        "y_min": 0.1833,
        "x_max": 0.276,
        "y_max": 0.4583
      },
      "class_id": 0,
      "class_name": "person",
      "bbox": [412, 198, 530, 495],
      "bbox_norm": [0.2145, 0.1833, 0.276, 0.4583]
    }
  ]
}
```

### Supporting & Web UI Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Serves Modern Soft UI HTML when `Accept` includes `text/html`; otherwise returns API JSON metadata |
| `GET /health` | Returns `{"status":"healthy","backend":"onnx","model":"...","uptime_sec":...}` |
| `GET /api/v1/backends` | Lists available ONNX backend status and discovered `.onnx` files under `models/` |
| `GET /api/ui/state` | Returns cached settings, discovered models, host telemetry, stream stats, and recent logs |
| `PUT /api/ui/settings` | Updates SQLite WAL settings cache and triggers `SwapModel()` if the active model changed |
| `GET /ws` | WebSocket stream pushing 2s STB telemetry and live detection preview frames |

---

## Build & Deployment

### CLI Flags (Zero-Config Defaults)

No `.env` file is required. All options work out-of-the-box and can be overridden via flags:

```text
-addr     HTTP listen address (default ":8000")
-db       SQLite WAL database path (default "data/lightdetect.db")
-models   Directory containing .onnx files (default "models")
-ort-lib  Optional explicit path to libonnxruntime.so or onnxruntime.dll
```

### Option A: Native Build on Armbian STB (`linux/arm64`)

1. Install C toolchain and SQLite development headers:

   ```bash
   sudo apt update && sudo apt install -y build-essential libsqlite3-dev
   ```

2. Install `libonnxruntime.so` for `linux-aarch64` into `/usr/local/lib/` and refresh the linker cache:

   ```bash
   sudo ldconfig
   ```

3. Build the release binary:

   ```bash
   bash deploy/build-arm64.sh
   ```

   *(Output: `dist/light-object-detect-go` built with `CGO_ENABLED=1 GOOS=linux GOARCH=arm64 -ldflags="-s -w"`).*

### Option B: Cross-Build via Docker on Windows (`cmd.exe`)

To avoid wearing down the STB's eMMC/SD card during compilation, cross-compile from Windows using Docker:

```cmd
deploy\build-arm64.cmd
```

### Installing as a `systemd` Service on Armbian

1. Copy the binary and models to `/opt/light-object-detect-go/`:

   ```bash
   sudo mkdir -p /opt/light-object-detect-go/models /opt/light-object-detect-go/data
   sudo cp dist/light-object-detect-go /opt/light-object-detect-go/
   sudo cp models/*.onnx /opt/light-object-detect-go/models/
   sudo chmod +x /opt/light-object-detect-go/light-object-detect-go
   ```

2. Install and start the unit file from [`deploy/light-object-detect-go.service`](deploy/light-object-detect-go.service):

   ```bash
   sudo cp deploy/light-object-detect-go.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now light-object-detect-go
   ```

3. Check logs in RAM journald:

   ```bash
   sudo journalctl -u light-object-detect-go -f
   ```

---

## lightNVR Integration

Point your **lightNVR** camera detector URL to the Go sidecar endpoint:

```text
http://127.0.0.1:8000/api/v1/detect?stream=driveway&filter_classes=person,car&tiles=4&min_object_px=60&tile_period=1
```

> [!TIP]
> **Preventing Tile Aliasing Blind Spots:** Set `tile_period` to match the effective interval at which lightNVR actually sends frames for that camera (e.g., if keyframe-gated detection fires every 2 seconds, pass `tile_period=2`).

Open `http://<stb-ip>:8000/` in a browser to monitor live STB RAM/CPU/SoC temperature, inspect per-stream tile overlays, test images in the sandbox, or hot-swap `.onnx` models without restarting the service.

---

## Local Development & Testing (Windows `cmd.exe`)

On Windows hosts without `gcc` / `libonnxruntime.dll`, CGo-dependent wrappers degrade cleanly via `!cgo` build tags and injected interfaces so all pure-Go logic, HTTP handlers, tiling geometry, and decoders can be verified locally:

```cmd
go fmt ./...
go vet ./...
go test -v ./...
```

---

## Project Structure

```text
light-object-detect-go/
├── cmd/server/main.go              # Entrypoint, CLI flags, dependency wiring, graceful shutdown
├── deploy/
│   ├── build-arm64.cmd             # Windows cmd.exe Docker cross-build script (linux/arm64)
│   ├── build-arm64.sh              # Native Armbian/Linux ARM64 build script
│   └── light-object-detect-go.service  # systemd unit with MemoryMax=300M & stdout journal
├── internal/
│   ├── inference/                  # ONNX Runtime wrapper, YOLO26n & YOLOv8n decoders, NMS, sync.Pool
│   ├── tiler/                      # Fixed-budget crop planner, per-stream scheduler, SubImage & remap
│   ├── store/                      # SQLite WAL connection, atomic.Pointer cache & 60s stat flush
│   └── server/                     # net/http router, POST /api/v1/detect, /ws Hub & STB telemetry
├── web/                            # Embedded Modern Soft UI (HTML5 + CSS3 + ES6 Modules)
├── models/                         # External .onnx model files (not embedded)
├── go.mod
└── go.sum
```
