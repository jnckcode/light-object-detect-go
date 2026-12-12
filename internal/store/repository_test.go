// File: internal/store/repository_test.go
// Module: store — Unit tests for cached settings, sanitization, and in-memory stats aggregation.
// Inputs: Repository in memory-only mode (compatible with CGO_ENABLED=0 on Windows).
// Outputs: Verification of DefaultSettings, UpdateSettings, and RecordDetection.
// Dependencies: testing, context, light-object-detect-go/internal/store.

package store

import (
	"context"
	"testing"
)

func TestRepositoryMemoryCacheAndStats(t *testing.T) {
	repo, err := NewRepository(nil)
	if err != nil {
		t.Fatalf("NewRepository(nil) error = %v", err)
	}

	def := repo.GetSettings()
	if def.ActiveModel != "yolo26n" || def.ConfidenceThreshold != 0.35 || def.DefaultTiles != 1 {
		t.Fatalf("unexpected defaults: %+v", def)
	}

	updated, err := repo.UpdateSettings(context.Background(), ServerSettings{
		ActiveModel:         "yolov8n",
		ConfidenceThreshold: 0.45,
		DefaultTiles:        4,
		MinObjectPx:         60,
	})
	if err != nil {
		t.Fatalf("UpdateSettings error = %v", err)
	}
	if updated.ActiveModel != "yolov8n" || repo.GetSettings().DefaultTiles != 4 {
		t.Fatalf("cache not updated: %+v", repo.GetSettings())
	}

	repo.RecordDetection("driveway", "yolov8n", 3, 50.0)
	repo.RecordDetection("driveway", "yolov8n", 1, 70.0)
	stats := repo.GetStatsSnapshot()
	if len(stats) != 1 || stats[0].TotalRequests != 2 || stats[0].TotalDetections != 4 || stats[0].AvgLatencyMs != 60.0 {
		t.Fatalf("unexpected stats snapshot: %+v", stats)
	}
}
