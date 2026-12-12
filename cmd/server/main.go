// File: cmd/server/main.go
// Module: main — Application entrypoint wiring store, inference, tiler, WS hub, and HTTP server.
// Inputs: CLI flags (-addr, -db, -models, -ort-lib) with zero-config Armbian defaults.
// Outputs: Running HTTP/WS sidecar API serving lightNVR and embedded Modern Soft UI.
// Dependencies: internal/inference, internal/server, internal/store, internal/tiler, web.

package main

import (
	"context"
	"database/sql"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	"light-object-detect-go/internal/inference"
	"light-object-detect-go/internal/server"
	"light-object-detect-go/internal/store"
	"light-object-detect-go/internal/tiler"
	"light-object-detect-go/web"
)

const appVersion = "0.2.0"

func main() {
	addr := flag.String("addr", ":8000", "HTTP listen address")
	dbPath := flag.String("db", "data/lightdetect.db", "SQLite WAL database path")
	modelsDir := flag.String("models", "models", "Directory containing ONNX model files")
	ortLib := flag.String("ort-lib", "", "Optional path to libonnxruntime.so or onnxruntime.dll")
	flag.Parse()

	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{
		Level: slog.LevelInfo,
	}))
	slog.SetDefault(logger)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	var db *sql.DB
	openedDB, err := store.OpenDB(*dbPath)
	if err != nil {
		if strings.Contains(err.Error(), "requires cgo") {
			slog.Warn("sqlite disabled in non-cgo build; running with in-memory settings cache", "err", err)
		} else {
			slog.Error("failed to initialize sqlite store", "path", *dbPath, "err", err)
			os.Exit(1)
		}
	} else {
		db = openedDB
		defer func() {
			if closeErr := db.Close(); closeErr != nil {
				slog.Warn("sqlite close warning", "err", closeErr)
			}
		}()
	}

	repo, err := store.NewRepository(db)
	if err != nil {
		slog.Error("failed to initialize repository", "err", err)
		os.Exit(1)
	}

	settings := repo.GetSettings()
	initialModel := findStartupModel(*modelsDir, settings.ActiveModel)
	engine, err := inference.NewEngine(
		initialModel,
		inference.WithSharedLibraryPath(*ortLib),
		inference.WithIOUThreshold(settings.IOUThreshold),
	)
	if err != nil {
		slog.Warn("onnx engine started without active model; place .onnx in models/ and swap via UI",
			"model", initialModel, "err", err)
		engine, _ = inference.NewEngine(
			"",
			inference.WithSharedLibraryPath(*ortLib),
			inference.WithIOUThreshold(settings.IOUThreshold),
		)
	}
	defer func() { _ = engine.Close() }()

	scheduler := tiler.NewScheduler(tiler.DefaultStreamTTL)
	tele := server.NewTelemetryReader()
	hub := server.NewHub()

	if db != nil {
		go repo.StartPeriodicFlush(ctx, 60*time.Second)
	}
	go hub.StartTelemetryLoop(ctx, 2*time.Second, repo, tele)

	handler := server.NewRouter(server.RouterConfig{
		Repo:      repo,
		Detector:  engine,
		Swapper:   engine,
		Scheduler: scheduler,
		Hub:       hub,
		WebFS:     web.Assets,
		ModelsDir: *modelsDir,
		Telemetry: tele,
		Version:   appVersion,
	})

	srv := &http.Server{
		Addr:              *addr,
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		slog.Info("light-object-detect-go listening",
			"addr", *addr,
			"version", appVersion,
			"active_model", settings.ActiveModel,
			"models_dir", *modelsDir,
		)
		if serveErr := srv.ListenAndServe(); serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- serveErr
		}
		close(errCh)
	}()

	select {
	case serveErr := <-errCh:
		if serveErr != nil {
			slog.Error("http server error", "err", serveErr)
			os.Exit(1)
		}
	case <-ctx.Done():
		slog.Info("shutdown signal received; flushing state")
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := srv.Shutdown(shutdownCtx); err != nil {
		slog.Warn("http shutdown error", "err", err)
	}
	if err := repo.FlushStats(shutdownCtx); err != nil {
		slog.Warn("final stats flush warning", "err", err)
	}
	slog.Info("server stopped cleanly")
}

func findStartupModel(modelsDir, preferred string) string {
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return ""
	}
	var candidates []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(strings.ToLower(e.Name()), ".onnx") {
			candidates = append(candidates, e.Name())
		}
	}
	if len(candidates) == 0 {
		return ""
	}
	sort.Strings(candidates)
	prefLower := strings.ToLower(preferred)
	for _, name := range candidates {
		if strings.EqualFold(name, preferred) || (prefLower != "" && strings.Contains(strings.ToLower(name), prefLower)) {
			return filepath.Join(modelsDir, name)
		}
	}
	return filepath.Join(modelsDir, candidates[0])
}
