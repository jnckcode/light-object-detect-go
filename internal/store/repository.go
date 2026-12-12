// File: internal/store/repository.go
// Module: store — Cached server settings, stream profiles, and batched detection stats repository.
// Inputs: *sql.DB from OpenDB (or nil for memory-only mode), settings updates, per-frame stats.
// Outputs: lock-free cached ServerSettings, stream profiles, and periodic 60s SQLite stat flushes.
// Dependencies: database/sql, sync, sync/atomic (no internal package deps).

package store

import (
	"context"
	"database/sql"
	"fmt"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ServerSettings holds zero-config server defaults managed via Web UI and cached in RAM.
type ServerSettings struct {
	ActiveModel         string    `json:"active_model"`
	ConfidenceThreshold float64   `json:"confidence_threshold"`
	IOUThreshold        float64   `json:"iou_threshold"`
	FilterClasses       string    `json:"filter_classes"`
	DefaultTiles        int       `json:"default_tiles"`
	MinObjectPx         int       `json:"min_object_px"`
	TilePeriod          float64   `json:"tile_period"`
	TileOverlap         float64   `json:"tile_overlap"`
	MaxHistoryUI        int       `json:"max_history_ui"`
	UpdatedAt           time.Time `json:"updated_at"`
}

// DefaultSettings returns hardware-safe defaults for STB S905X + YOLO26n.
func DefaultSettings() ServerSettings {
	return ServerSettings{
		ActiveModel:         "yolo26n",
		ConfidenceThreshold: 0.35,
		IOUThreshold:        0.45,
		FilterClasses:       "",
		DefaultTiles:        1,
		MinObjectPx:         60,
		TilePeriod:          1.0,
		TileOverlap:         0.25,
		MaxHistoryUI:        50,
		UpdatedAt:           time.Now().UTC(),
	}
}

// StreamProfile stores optional per-camera overrides in SQLite.
type StreamProfile struct {
	StreamName          string    `json:"stream_name"`
	FilterClasses       string    `json:"filter_classes"`
	Tiles               int       `json:"tiles"`
	MinObjectPx         int       `json:"min_object_px"`
	TilePeriod          float64   `json:"tile_period"`
	ConfidenceThreshold float64   `json:"confidence_threshold"`
	UpdatedAt           time.Time `json:"updated_at"`
}

// StreamStats holds aggregated per-stream inference metrics flushed periodically.
type StreamStats struct {
	StreamName      string    `json:"stream_name"`
	TotalRequests   int64     `json:"total_requests"`
	TotalDetections int64     `json:"total_detections"`
	AvgLatencyMs    float64   `json:"avg_latency_ms"`
	LastModel       string    `json:"last_model"`
	LastSeenAt      time.Time `json:"last_seen_at"`
}

// Repository manages cached configuration and flash-friendly batched metric persistence.
type Repository struct {
	db            *sql.DB
	settingsCache atomic.Pointer[ServerSettings]
	settingsMu    sync.Mutex
	statsMu       sync.RWMutex
	stats         map[string]*StreamStats
	dirtyStats    map[string]bool
}

// NewRepository initializes the repository and warms the in-memory settings and stats caches.
func NewRepository(db *sql.DB) (*Repository, error) {
	r := &Repository{
		db:         db,
		stats:      make(map[string]*StreamStats),
		dirtyStats: make(map[string]bool),
	}
	defaults := DefaultSettings()
	r.settingsCache.Store(&defaults)

	if db == nil {
		return r, nil
	}

	if err := r.loadSettings(); err != nil {
		return nil, err
	}
	if err := r.loadStats(); err != nil {
		return nil, err
	}
	return r, nil
}

func (r *Repository) loadSettings() error {
	var s ServerSettings
	row := r.db.QueryRow(`
		SELECT active_model, confidence_threshold, iou_threshold, filter_classes,
		       default_tiles, min_object_px, tile_period, tile_overlap, max_history_ui, updated_at
		FROM settings WHERE id = 1
	`)
	if err := row.Scan(
		&s.ActiveModel, &s.ConfidenceThreshold, &s.IOUThreshold, &s.FilterClasses,
		&s.DefaultTiles, &s.MinObjectPx, &s.TilePeriod, &s.TileOverlap, &s.MaxHistoryUI, &s.UpdatedAt,
	); err != nil {
		return fmt.Errorf("store: load settings: %w", err)
	}
	s = sanitizeSettings(s)
	r.settingsCache.Store(&s)
	return nil
}

func (r *Repository) loadStats() error {
	rows, err := r.db.Query(`
		SELECT stream_name, total_requests, total_detections, avg_latency_ms, last_model, last_seen_at
		FROM detection_stats
	`)
	if err != nil {
		return fmt.Errorf("store: load stats: %w", err)
	}
	defer rows.Close()

	r.statsMu.Lock()
	defer r.statsMu.Unlock()
	for rows.Next() {
		var st StreamStats
		if err := rows.Scan(
			&st.StreamName, &st.TotalRequests, &st.TotalDetections,
			&st.AvgLatencyMs, &st.LastModel, &st.LastSeenAt,
		); err != nil {
			return fmt.Errorf("store: scan stats: %w", err)
		}
		r.stats[st.StreamName] = &st
	}
	return rows.Err()
}

// GetSettings returns the current cached settings without touching SQLite.
func (r *Repository) GetSettings() ServerSettings {
	if ptr := r.settingsCache.Load(); ptr != nil {
		return *ptr
	}
	return DefaultSettings()
}

// UpdateSettings validates, persists (if DB configured), and refreshes the RAM cache.
func (r *Repository) UpdateSettings(ctx context.Context, s ServerSettings) (ServerSettings, error) {
	s = sanitizeSettings(s)
	s.UpdatedAt = time.Now().UTC()

	r.settingsMu.Lock()
	defer r.settingsMu.Unlock()

	if r.db != nil {
		_, err := r.db.ExecContext(ctx, `
			UPDATE settings
			SET active_model = ?, confidence_threshold = ?, iou_threshold = ?, filter_classes = ?,
			    default_tiles = ?, min_object_px = ?, tile_period = ?, tile_overlap = ?,
			    max_history_ui = ?, updated_at = ?
			WHERE id = 1
		`,
			s.ActiveModel, s.ConfidenceThreshold, s.IOUThreshold, s.FilterClasses,
			s.DefaultTiles, s.MinObjectPx, s.TilePeriod, s.TileOverlap,
			s.MaxHistoryUI, s.UpdatedAt,
		)
		if err != nil {
			return ServerSettings{}, fmt.Errorf("store: update settings: %w", err)
		}
	}

	copied := s
	r.settingsCache.Store(&copied)
	return copied, nil
}

// ListStreamProfiles returns all saved stream profiles sorted by stream_name.
func (r *Repository) ListStreamProfiles(ctx context.Context) ([]StreamProfile, error) {
	if r.db == nil {
		return nil, nil
	}
	rows, err := r.db.QueryContext(ctx, `
		SELECT stream_name, filter_classes, tiles, min_object_px, tile_period, confidence_threshold, updated_at
		FROM stream_profiles ORDER BY stream_name ASC
	`)
	if err != nil {
		return nil, fmt.Errorf("store: list stream profiles: %w", err)
	}
	defer rows.Close()

	var profiles []StreamProfile
	for rows.Next() {
		var p StreamProfile
		if err := rows.Scan(
			&p.StreamName, &p.FilterClasses, &p.Tiles, &p.MinObjectPx,
			&p.TilePeriod, &p.ConfidenceThreshold, &p.UpdatedAt,
		); err != nil {
			return nil, fmt.Errorf("store: scan stream profile: %w", err)
		}
		profiles = append(profiles, p)
	}
	return profiles, rows.Err()
}

// UpsertStreamProfile creates or updates a stream profile in SQLite.
func (r *Repository) UpsertStreamProfile(ctx context.Context, p StreamProfile) error {
	if r.db == nil || strings.TrimSpace(p.StreamName) == "" {
		return nil
	}
	p.UpdatedAt = time.Now().UTC()
	_, err := r.db.ExecContext(ctx, `
		INSERT INTO stream_profiles (stream_name, filter_classes, tiles, min_object_px, tile_period, confidence_threshold, updated_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT(stream_name) DO UPDATE SET
			filter_classes = excluded.filter_classes,
			tiles = excluded.tiles,
			min_object_px = excluded.min_object_px,
			tile_period = excluded.tile_period,
			confidence_threshold = excluded.confidence_threshold,
			updated_at = excluded.updated_at
	`, p.StreamName, p.FilterClasses, p.Tiles, p.MinObjectPx, p.TilePeriod, p.ConfidenceThreshold, p.UpdatedAt)
	if err != nil {
		return fmt.Errorf("store: upsert stream profile: %w", err)
	}
	return nil
}

// RecordDetection aggregates per-stream inference stats purely in RAM.
func (r *Repository) RecordDetection(streamName, modelName string, detCount int, latencyMs float64) {
	if streamName == "" {
		streamName = "default"
	}
	r.statsMu.Lock()
	defer r.statsMu.Unlock()

	st, ok := r.stats[streamName]
	if !ok {
		st = &StreamStats{StreamName: streamName}
		r.stats[streamName] = st
	}
	st.TotalRequests++
	st.TotalDetections += int64(detCount)
	// Running cumulative moving average avoids storing raw latency slices.
	st.AvgLatencyMs += (latencyMs - st.AvgLatencyMs) / float64(st.TotalRequests)
	if modelName != "" {
		st.LastModel = modelName
	}
	st.LastSeenAt = time.Now().UTC()
	r.dirtyStats[streamName] = true
}

// GetStatsSnapshot returns a sorted copy of current per-stream statistics.
func (r *Repository) GetStatsSnapshot() []StreamStats {
	r.statsMu.RLock()
	defer r.statsMu.RUnlock()

	out := make([]StreamStats, 0, len(r.stats))
	for _, st := range r.stats {
		out = append(out, *st)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].StreamName < out[j].StreamName
	})
	return out
}

// FlushStats writes only modified stream statistics to SQLite in a single transaction.
func (r *Repository) FlushStats(ctx context.Context) error {
	if r.db == nil {
		return nil
	}

	r.statsMu.Lock()
	if len(r.dirtyStats) == 0 {
		r.statsMu.Unlock()
		return nil
	}
	batch := make([]StreamStats, 0, len(r.dirtyStats))
	for name := range r.dirtyStats {
		if st, ok := r.stats[name]; ok {
			batch = append(batch, *st)
		}
	}
	clear(r.dirtyStats)
	r.statsMu.Unlock()

	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("store: begin stats tx: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	stmt, err := tx.PrepareContext(ctx, `
		INSERT INTO detection_stats (stream_name, total_requests, total_detections, avg_latency_ms, last_model, last_seen_at)
		VALUES (?, ?, ?, ?, ?, ?)
		ON CONFLICT(stream_name) DO UPDATE SET
			total_requests = excluded.total_requests,
			total_detections = excluded.total_detections,
			avg_latency_ms = excluded.avg_latency_ms,
			last_model = excluded.last_model,
			last_seen_at = excluded.last_seen_at
	`)
	if err != nil {
		return fmt.Errorf("store: prepare stats stmt: %w", err)
	}
	defer stmt.Close()

	for _, st := range batch {
		if _, err := stmt.ExecContext(ctx,
			st.StreamName, st.TotalRequests, st.TotalDetections,
			st.AvgLatencyMs, st.LastModel, st.LastSeenAt,
		); err != nil {
			return fmt.Errorf("store: flush stat %q: %w", st.StreamName, err)
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("store: commit stats tx: %w", err)
	}
	return nil
}

// StartPeriodicFlush flushes aggregated stats every interval until ctx is cancelled.
func (r *Repository) StartPeriodicFlush(ctx context.Context, interval time.Duration) {
	if interval <= 0 {
		interval = 60 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			_ = r.FlushStats(ctx)
		}
	}
}

func sanitizeSettings(s ServerSettings) ServerSettings {
	s.ActiveModel = strings.TrimSpace(s.ActiveModel)
	if s.ActiveModel == "" {
		s.ActiveModel = "yolo26n"
	}
	if s.ConfidenceThreshold < 0.05 || s.ConfidenceThreshold > 0.95 {
		s.ConfidenceThreshold = 0.35
	}
	if s.IOUThreshold < 0.1 || s.IOUThreshold > 0.95 {
		s.IOUThreshold = 0.45
	}
	if s.DefaultTiles < 1 {
		s.DefaultTiles = 1
	} else if s.DefaultTiles > 32 {
		s.DefaultTiles = 32
	}
	if s.MinObjectPx < 1 {
		s.MinObjectPx = 60
	}
	if s.TilePeriod <= 0 {
		s.TilePeriod = 1.0
	}
	if s.TileOverlap < 0 || s.TileOverlap >= 1.0 {
		s.TileOverlap = 0.25
	}
	if s.MaxHistoryUI < 10 {
		s.MaxHistoryUI = 50
	} else if s.MaxHistoryUI > 500 {
		s.MaxHistoryUI = 500
	}
	return s
}
