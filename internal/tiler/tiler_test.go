// File: internal/tiler/tiler_test.go
// Module: tiler — Unit tests for grid planning, tile_period rotation, TTL eviction, and RemapBoxes.
// Inputs: 1080p/5MP/4K frame dimensions, synthetic images, and tile detections.
// Outputs: verification of scale invariant, blind-spot-free rotation, zero-copy crop, and NMS merge.
// Dependencies: image, testing, time, light-object-detect-go/internal/inference, internal/tiler.

package tiler

import (
	"image"
	"testing"
	"time"

	"light-object-detect-go/internal/inference"
)

func TestPlanTilesCoverageAndScaleInvariant(t *testing.T) {
	plan, overflow := PlanTiles(1920, 1080, 640, 640, 60, DefaultOverlap)
	if overflow {
		t.Fatalf("did not expect 1080p min_object_px=60 to overflow")
	}
	if len(plan) <= 1 || !plan[0].FullFrame {
		t.Fatalf("expected multi-tile plan with full-frame tile 0, got %+v", plan)
	}

	crops := plan[1:]
	for x := 0; x < 1920; x += 37 {
		covered := false
		for _, tile := range crops {
			if tile.Rect.Min.X <= x && x < tile.Rect.Max.X {
				covered = true
				break
			}
		}
		if !covered {
			t.Fatalf("column %d not covered by any crop tile", x)
		}
	}

	// Verify scale floor holds for every crop.
	for _, tile := range crops {
		scale := 640.0 / float64(max(tile.Rect.Dx(), tile.Rect.Dy()))
		if 60.0*scale < float64(MinModelPx)-1e-6 {
			t.Fatalf("tile %+v fails scale floor: %.4f", tile, 60.0*scale)
		}
	}

	// Degenerate case collapses to full frame only.
	smallPlan, _ := PlanTiles(640, 480, 640, 640, 60, DefaultOverlap)
	if len(smallPlan) != 1 || !smallPlan[0].FullFrame {
		t.Fatalf("expected single full-frame tile, got %+v", smallPlan)
	}

	// Overflow cap holds at MaxTiles.
	capped, isOver := PlanTiles(4000, 3000, 640, 640, 8, DefaultOverlap)
	if len(capped) != MaxTiles || !isOver {
		t.Fatalf("expected MaxTiles=%d and overflow=true, got len=%d overflow=%v", MaxTiles, len(capped), isOver)
	}
}

func TestSchedulerRotationAndTTLEviction(t *testing.T) {
	plan, _ := PlanTiles(2592, 1944, 640, 640, 60, DefaultOverlap)
	if len(plan) < 5 {
		t.Fatalf("expected at least 5 tiles for 5MP grid, got %d", len(plan))
	}

	sched := NewScheduler(5 * time.Minute)
	base := time.Unix(1000, 0)

	visited := make(map[int]bool)
	for sec := 0; sec < len(plan); sec++ {
		sel := sched.NextTiles("driveway", plan, 3, 1.0, base.Add(time.Duration(sec)*time.Second))
		if len(sel) != 3 {
			t.Fatalf("expected budget=3 tiles, got %d", len(sel))
		}
		if !sel[0].FullFrame || sel[0].Index != 0 {
			t.Fatalf("first tile must always be full-frame tile 0")
		}
		for _, tile := range sel[1:] {
			visited[tile.Index] = true
		}
	}
	if len(visited) != len(plan)-1 {
		t.Fatalf("expected full sweep of %d crop tiles, visited %d", len(plan)-1, len(visited))
	}

	if _, ok := sched.StreamSnapshot("driveway"); !ok {
		t.Fatalf("expected driveway stream state to exist")
	}

	// Advance past TTL -> driveway evicted when another stream checks in or EvictExpired runs.
	evicted := sched.EvictExpired(base.Add(10 * time.Minute))
	if evicted != 1 {
		t.Fatalf("expected 1 evicted stream, got %d", evicted)
	}
	if _, ok := sched.StreamSnapshot("driveway"); ok {
		t.Fatalf("expected driveway stream to be evicted")
	}
}

func TestCropTileZeroCopyAndRemapMerge(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 1920, 1080))
	tile := Tile{Index: 2, Rect: image.Rect(840, 0, 1920, 1080)}

	crop := CropTile(src, tile)
	if crop.Bounds() != tile.Rect {
		t.Fatalf("expected SubImage bounds %v, got %v", tile.Rect, crop.Bounds())
	}

	// Whole copy in tile 2 vs truncated edge copy in tile 1.
	whole := RemapBoxes([]inference.Detection{{
		ClassID:    0,
		ClassName:  "person",
		Confidence: 0.78,
		BBoxNorm:   [4]float64{0.4, 0.2, 0.5, 0.6},
	}}, tile, 1920, 1080)
	if len(whole) != 1 || whole[0].Truncated {
		t.Fatalf("expected non-truncated remapped box, got %+v", whole)
	}

	tile1 := Tile{Index: 1, Rect: image.Rect(0, 0, 1080, 1080)}
	// Touches right edge of tile 1 (x_max=0.998) while tile1.Max.X < 1920 -> truncated!
	// Maps roughly inside the whole detection above -> should be suppressed in favor of whole copy.
	clipped := RemapBoxes([]inference.Detection{{
		ClassID:    0,
		ClassName:  "person",
		Confidence: 0.85,
		BBoxNorm:   [4]float64{0.99, 0.2, 1.0, 0.6},
	}}, tile1, 1920, 1080)
	if len(clipped) != 1 || !clipped[0].Truncated {
		t.Fatalf("expected truncated=true for interior edge box, got %+v", clipped)
	}

	// Add a real overlapping truncated fragment sharing >80% containment with whole.
	fragment := TileDetection{
		Det: inference.Detection{
			ClassID:    0,
			ClassName:  "person",
			Confidence: 0.90,
			BBoxNorm:   [4]float64{0.665, 0.2, 0.71, 0.6},
		},
		TileIndex: 1,
		Truncated: true,
	}
	merged := MergeTileDetections([]TileDetection{fragment, whole[0]}, DefaultTileIOUThreshold)
	if len(merged) != 1 || merged[0].Confidence != 0.78 {
		t.Fatalf("expected whole copy (conf=0.78) to win over truncated fragment, got %+v", merged)
	}
}
