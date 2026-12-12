// File: internal/server/router.go
// Module: server — HTTP router wiring API v1 (/detect, /backends, /health), /ws, and Web UI.
// Inputs: store.Repository, Detector/ModelSwapper, tiler.Scheduler, Hub, and embedded web FS.
// Outputs: http.Handler serving all API endpoints, WebSocket stream, and embedded UI assets.
// Dependencies: net/http, io/fs, internal/inference, internal/store, internal/tiler.

package server

import (
	"encoding/json"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"light-object-detect-go/internal/store"
	"light-object-detect-go/internal/tiler"
)

// ModelSwapper abstracts inference.Engine hot-swap for clean handler testing.
type ModelSwapper interface {
	SwapModel(modelPath string) error
}

// RouterConfig configures dependencies for the HTTP server mux.
type RouterConfig struct {
	Repo      *store.Repository
	Detector  Detector
	Swapper   ModelSwapper
	Scheduler *tiler.Scheduler
	Hub       *Hub
	WebFS     fs.FS
	ModelsDir string
	Telemetry *TelemetryReader
	Version   string
}

// ModelInfo describes a discovered ONNX model file in the models directory.
type ModelInfo struct {
	Name      string `json:"name"`
	Family    string `json:"family"`
	Path      string `json:"path"`
	SizeBytes int64  `json:"size_bytes"`
	Active    bool   `json:"active"`
}

// Router handles core HTTP API v1 routes, WebSocket upgrades, and embedded Web UI assets.
type Router struct {
	repo      *store.Repository
	detector  Detector
	swapper   ModelSwapper
	hub       *Hub
	detect    *DetectHandler
	webFS     fs.FS
	modelsDir string
	telemetry *TelemetryReader
	version   string
}

// NewRouter constructs the HTTP handler with Go 1.22+ method/path routing.
func NewRouter(cfg RouterConfig) http.Handler {
	if cfg.ModelsDir == "" {
		cfg.ModelsDir = "models"
	}
	if cfg.Telemetry == nil {
		cfg.Telemetry = NewTelemetryReader()
	}
	if cfg.Version == "" {
		cfg.Version = "0.1.0"
	}
	if cfg.Hub == nil {
		cfg.Hub = NewHub()
	}

	detect := NewDetectHandler(cfg.Repo, cfg.Detector, cfg.Scheduler, cfg.Hub, cfg.Telemetry)

	rt := &Router{
		repo:      cfg.Repo,
		detector:  cfg.Detector,
		swapper:   cfg.Swapper,
		hub:       cfg.Hub,
		detect:    detect,
		webFS:     cfg.WebFS,
		modelsDir: cfg.ModelsDir,
		telemetry: cfg.Telemetry,
		version:   cfg.Version,
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", rt.handleRoot)
	mux.HandleFunc("GET /health", rt.handleHealth)
	mux.HandleFunc("GET /api/v1/backends", rt.handleBackends)
	mux.HandleFunc("POST /api/v1/detect", rt.detect.HandleDetect)
	mux.HandleFunc("GET /api/ui/state", rt.handleUIState)
	mux.HandleFunc("PUT /api/ui/settings", rt.handleUpdateSettings)
	mux.HandleFunc("GET /ws", rt.hub.HandleWS)

	if cfg.WebFS != nil {
		staticFS := http.FileServerFS(cfg.WebFS)
		mux.Handle("GET /css/", staticFS)
		mux.Handle("GET /js/", staticFS)
	}

	return withMiddleware(mux)
}

func (rt *Router) handleRoot(w http.ResponseWriter, r *http.Request) {
	accept := r.Header.Get("Accept")
	if strings.Contains(accept, "text/html") && rt.webFS != nil {
		data, err := fs.ReadFile(rt.webFS, "index.html")
		if err != nil {
			slog.Error("server: read embedded index.html failed", "err", err)
			http.Error(w, "UI asset unavailable", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(data)
		return
	}

	settings := rt.repo.GetSettings()
	writeJSON(w, http.StatusOK, map[string]any{
		"name":               "Light Object Detection API",
		"version":            rt.version,
		"default_backend":    "onnx",
		"active_model":       settings.ActiveModel,
		"available_backends": []string{"onnx"},
	})
}

func (rt *Router) handleHealth(w http.ResponseWriter, _ *http.Request) {
	settings := rt.repo.GetSettings()
	model := settings.ActiveModel
	if rt.detector != nil {
		if meta, ok := rt.detector.Metadata(); ok && meta.Family != "" {
			model = meta.Family
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":     "healthy",
		"backend":    "onnx",
		"model":      model,
		"uptime_sec": rt.telemetry.UptimeSec(),
	})
}

func (rt *Router) handleBackends(w http.ResponseWriter, _ *http.Request) {
	settings := rt.repo.GetSettings()
	models := rt.discoverModels(settings.ActiveModel)
	status := "available"
	if len(models) == 0 {
		status = "no_models_found"
	}

	info := map[string]any{
		"status":     status,
		"models_dir": rt.modelsDir,
		"models":     models,
	}
	if rt.detector != nil {
		if meta, ok := rt.detector.Metadata(); ok {
			info["model_info"] = meta
		}
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"default_backend": "onnx",
		"active_model":    settings.ActiveModel,
		"backends": map[string]any{
			"onnx": info,
		},
	})
}

func (rt *Router) handleUIState(w http.ResponseWriter, _ *http.Request) {
	settings := rt.repo.GetSettings()
	models := rt.discoverModels(settings.ActiveModel)
	stats := rt.repo.GetStatsSnapshot()
	tele := rt.telemetry.Snapshot()

	payload := map[string]any{
		"settings":    settings,
		"models":      models,
		"stats":       stats,
		"telemetry":   tele,
		"recent_logs": rt.telemetry.RecentLogs(25),
	}
	if rt.detector != nil {
		if meta, ok := rt.detector.Metadata(); ok {
			payload["model_meta"] = meta
		}
	}

	writeJSON(w, http.StatusOK, payload)
}

func (rt *Router) handleUpdateSettings(w http.ResponseWriter, r *http.Request) {
	var incoming store.ServerSettings
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64*1024)).Decode(&incoming); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"error": "invalid JSON payload",
		})
		return
	}

	prev := rt.repo.GetSettings()
	var swapWarning string
	if rt.swapper != nil && incoming.ActiveModel != "" {
		if targetPath, ok := rt.resolveModelPath(incoming.ActiveModel); ok {
			alreadyLoaded := false
			if rt.detector != nil {
				if meta, loaded := rt.detector.Metadata(); loaded && filepath.Clean(meta.ModelPath) == filepath.Clean(targetPath) {
					alreadyLoaded = true
				}
			}
			if !alreadyLoaded || !strings.EqualFold(prev.ActiveModel, incoming.ActiveModel) {
				if err := rt.swapper.SwapModel(targetPath); err != nil {
					slog.Error("server: hot-swap model failed", "target", targetPath, "err", err)
					writeJSON(w, http.StatusInternalServerError, map[string]any{
						"error": "failed to hot-swap ONNX model: " + err.Error(),
					})
					return
				}
			}
		} else {
			swapWarning = "model file not found in models/; setting saved"
		}
	}

	updated, err := rt.repo.UpdateSettings(r.Context(), incoming)
	if err != nil {
		slog.Error("server: update settings failed", "err", err)
		writeJSON(w, http.StatusInternalServerError, map[string]any{
			"error": "failed to persist settings",
		})
		return
	}

	resp := map[string]any{
		"status":   "updated",
		"settings": updated,
	}
	if swapWarning != "" {
		resp["warning"] = swapWarning
	}
	writeJSON(w, http.StatusOK, resp)
}

func (rt *Router) resolveModelPath(selection string) (string, bool) {
	models := rt.discoverModels(selection)
	for _, m := range models {
		if strings.EqualFold(m.Name, selection) {
			return filepath.Join(rt.modelsDir, m.Name), true
		}
	}
	for _, m := range models {
		if strings.EqualFold(m.Family, selection) || strings.Contains(strings.ToLower(m.Name), strings.ToLower(selection)) {
			return filepath.Join(rt.modelsDir, m.Name), true
		}
	}
	return "", false
}

func (rt *Router) discoverModels(activeModel string) []ModelInfo {
	entries, err := os.ReadDir(rt.modelsDir)
	if err != nil {
		return []ModelInfo{}
	}

	var out []ModelInfo
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".onnx") {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		name := entry.Name()
		family := inferModelFamily(name)
		isActive := strings.EqualFold(name, activeModel) || strings.EqualFold(family, activeModel)
		out = append(out, ModelInfo{
			Name:      name,
			Family:    family,
			Path:      filepath.ToSlash(filepath.Join(rt.modelsDir, name)),
			SizeBytes: info.Size(),
			Active:    isActive,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Name < out[j].Name
	})
	return out
}

func inferModelFamily(filename string) string {
	lower := strings.ToLower(filename)
	switch {
	case strings.Contains(lower, "yolo26"):
		return "yolo26n"
	case strings.Contains(lower, "yolo11"):
		return "yolo11n"
	case strings.Contains(lower, "yolov8"):
		return "yolov8n"
	default:
		return strings.TrimSuffix(filename, filepath.Ext(filename))
	}
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		slog.Error("server: write json failed", "err", err)
	}
}

func withMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Accept")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}
