// File: internal/store/sqlite.go
// Module: store — SQLite database connection, anti-wear WAL PRAGMAs, and schema migration.
// Inputs: filesystem path to SQLite DB file (created automatically if missing).
// Outputs: configured *sql.DB handle with WAL mode, memory temp store, and migrated tables.
// Dependencies: database/sql, github.com/mattn/go-sqlite3 (no internal package deps).

package store

import (
	"database/sql"
	"fmt"
	"os"
	"path/filepath"

	_ "github.com/mattn/go-sqlite3"
)

// OpenDB opens (or creates) a SQLite database at dbPath and applies flash-friendly WAL PRAGMAs.
func OpenDB(dbPath string) (*sql.DB, error) {
	if dbPath != ":memory:" {
		dir := filepath.Dir(dbPath)
		if dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return nil, fmt.Errorf("store: create db dir %q: %w", dir, err)
			}
		}
	}

	db, err := sql.Open("sqlite3", dbPath)
	if err != nil {
		return nil, fmt.Errorf("store: open sqlite %q: %w", dbPath, err)
	}

	// Single writer connection prevents SQLITE_BUSY under concurrent HTTP handlers.
	db.SetMaxOpenConns(1)
	db.SetMaxIdleConns(1)

	pragmas := []string{
		"PRAGMA journal_mode = WAL;",
		"PRAGMA synchronous = NORMAL;",
		"PRAGMA temp_store = MEMORY;",
		"PRAGMA foreign_keys = ON;",
		"PRAGMA busy_timeout = 5000;",
	}
	for _, p := range pragmas {
		if _, err := db.Exec(p); err != nil {
			_ = db.Close()
			return nil, fmt.Errorf("store: apply %q: %w", p, err)
		}
	}

	if err := Migrate(db); err != nil {
		_ = db.Close()
		return nil, err
	}

	return db, nil
}

// Migrate creates required tables and seeds default server configuration if absent.
func Migrate(db *sql.DB) error {
	schema := `
CREATE TABLE IF NOT EXISTS settings (
	id INTEGER PRIMARY KEY CHECK (id = 1),
	active_model TEXT NOT NULL DEFAULT 'yolo26n',
	confidence_threshold REAL NOT NULL DEFAULT 0.35,
	iou_threshold REAL NOT NULL DEFAULT 0.45,
	filter_classes TEXT NOT NULL DEFAULT '',
	default_tiles INTEGER NOT NULL DEFAULT 1,
	min_object_px INTEGER NOT NULL DEFAULT 60,
	tile_period REAL NOT NULL DEFAULT 1.0,
	tile_overlap REAL NOT NULL DEFAULT 0.25,
	max_history_ui INTEGER NOT NULL DEFAULT 50,
	updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO settings (
	id, active_model, confidence_threshold, iou_threshold, filter_classes,
	default_tiles, min_object_px, tile_period, tile_overlap, max_history_ui
) VALUES (
	1, 'yolo26n', 0.35, 0.45, '', 1, 60, 1.0, 0.25, 50
);

CREATE TABLE IF NOT EXISTS stream_profiles (
	stream_name TEXT PRIMARY KEY,
	filter_classes TEXT NOT NULL DEFAULT '',
	tiles INTEGER NOT NULL DEFAULT 1,
	min_object_px INTEGER NOT NULL DEFAULT 60,
	tile_period REAL NOT NULL DEFAULT 1.0,
	confidence_threshold REAL NOT NULL DEFAULT 0.35,
	updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS detection_stats (
	stream_name TEXT PRIMARY KEY,
	total_requests INTEGER NOT NULL DEFAULT 0,
	total_detections INTEGER NOT NULL DEFAULT 0,
	avg_latency_ms REAL NOT NULL DEFAULT 0.0,
	last_model TEXT NOT NULL DEFAULT 'yolo26n',
	last_seen_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);
`
	if _, err := db.Exec(schema); err != nil {
		return fmt.Errorf("store: migrate schema: %w", err)
	}
	return nil
}
