// File: internal/tiler/scheduler.go
// Module: tiler — Thread-safe per-stream rotation scheduler, zero-copy crop, and box remapper.
// Inputs: stream ID, tile plan, budget, tile_period, frame image, and tile detections.
// Outputs: scheduled []Tile, zero-copy image.SubImage crops, and NMS-merged detections.
// Dependencies: image, math, sort, sync, time, light-object-detect-go/internal/inference.

package tiler

import (
	"image"
	"math"
	"sort"
	"sync"
	"time"

	"light-object-detect-go/internal/inference"
)

const (
	// DefaultStreamTTL evicts inactive stream rotation records after 10 minutes.
	DefaultStreamTTL = 10 * time.Minute
	// DefaultTileIOUThreshold is the cross-tile NMS IoU threshold.
	DefaultTileIOUThreshold = 0.45
	// DefaultContainmentThreshold drops clipped fragments contained inside a whole detection.
	DefaultContainmentThreshold = 0.80
)

type subImager interface {
	SubImage(r image.Rectangle) image.Image
}

// StreamState captures the latest tile rotation telemetry for a camera stream.
type StreamState struct {
	Stream          string
	ActiveTileIndex int
	TotalTiles      int
	SelectedIndices []int
	LastAccess      time.Time
}

// TileDetection pairs a frame-remapped detection with its originating tile provenance.
type TileDetection struct {
	Det       inference.Detection
	TileIndex int
	Truncated bool
}

// Scheduler manages clock-aligned per-stream tile selection and TTL cleanup.
type Scheduler struct {
	mu      sync.Mutex
	ttl     time.Duration
	streams map[string]*StreamState
}

// NewScheduler creates a thread-safe per-stream tile scheduler with TTL eviction.
func NewScheduler(ttl time.Duration) *Scheduler {
	if ttl <= 0 {
		ttl = DefaultStreamTTL
	}
	return &Scheduler{
		ttl:     ttl,
		streams: make(map[string]*StreamState),
	}
}

// NextTiles selects up to budget tiles (tile 0 + time-rotated slice) and updates stream state.
func (s *Scheduler) NextTiles(stream string, plan []Tile, budget int, tilePeriod float64, now time.Time) []Tile {
	if len(plan) == 0 {
		return nil
	}
	if stream == "" {
		stream = "default"
	}

	head := plan[0]
	pool := plan[1:]

	var selected []Tile
	if budget <= 1 || len(pool) == 0 {
		selected = []Tile{head}
	} else {
		nRot := budget - 1
		if nRot > len(pool) {
			nRot = len(pool)
		}
		period := tilePeriod
		if period <= 0 {
			period = 1.0
		}
		nowSec := float64(now.UnixNano()) / 1e9
		step := int64(math.Floor(nowSec / period))
		poolLen := int64(len(pool))
		cursor := int(((step*int64(nRot))%poolLen + poolLen) % poolLen)

		selected = make([]Tile, 0, 1+nRot)
		selected = append(selected, head)
		for i := 0; i < nRot; i++ {
			selected = append(selected, pool[(cursor+i)%len(pool)])
		}
	}

	activeIdx := head.Index
	if len(selected) > 1 {
		activeIdx = selected[1].Index
	}
	indices := make([]int, len(selected))
	for i, t := range selected {
		indices[i] = t.Index
	}

	s.mu.Lock()
	s.evictExpiredLocked(now)
	s.streams[stream] = &StreamState{
		Stream:          stream,
		ActiveTileIndex: activeIdx,
		TotalTiles:      len(plan),
		SelectedIndices: indices,
		LastAccess:      now,
	}
	s.mu.Unlock()

	return selected
}

// StreamSnapshot returns a copy of the tracked rotation state for a stream if present.
func (s *Scheduler) StreamSnapshot(stream string) (StreamState, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, ok := s.streams[stream]
	if !ok {
		return StreamState{}, false
	}
	cp := *st
	cp.SelectedIndices = append([]int(nil), st.SelectedIndices...)
	return cp, true
}

// EvictExpired removes streams inactive longer than the configured TTL.
func (s *Scheduler) EvictExpired(now time.Time) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.evictExpiredLocked(now)
}

func (s *Scheduler) evictExpiredLocked(now time.Time) int {
	evicted := 0
	for k, st := range s.streams {
		if now.Sub(st.LastAccess) > s.ttl {
			delete(s.streams, k)
			evicted++
		}
	}
	return evicted
}

// CropTile returns a zero-copy SubImage view of tile.Rect over img without disk I/O.
func CropTile(img image.Image, tile Tile) image.Image {
	if img == nil || tile.FullFrame {
		return img
	}
	bounds := img.Bounds()
	rect := tile.Rect.Add(bounds.Min).Intersect(bounds)
	if rect.Empty() {
		return img
	}
	if si, ok := img.(subImager); ok {
		return si.SubImage(rect)
	}
	return img
}

// RemapBoxes maps tile-local normalized detections back into full-frame pixel and norm boxes.
func RemapBoxes(dets []inference.Detection, tile Tile, frameW, frameH int) []TileDetection {
	if len(dets) == 0 || frameW <= 0 || frameH <= 0 {
		return nil
	}

	tileW := tile.Rect.Dx()
	tileH := tile.Rect.Dy()
	out := make([]TileDetection, 0, len(dets))

	for _, det := range dets {
		local := det.BBoxNorm
		fx1 := clamp01((float64(tile.Rect.Min.X) + local[0]*float64(tileW)) / float64(frameW))
		fy1 := clamp01((float64(tile.Rect.Min.Y) + local[1]*float64(tileH)) / float64(frameH))
		fx2 := clamp01((float64(tile.Rect.Min.X) + local[2]*float64(tileW)) / float64(frameW))
		fy2 := clamp01((float64(tile.Rect.Min.Y) + local[3]*float64(tileH)) / float64(frameH))
		if fx2 <= fx1 || fy2 <= fy1 {
			continue
		}

		mapped := det
		rn := [4]float64{round4(fx1), round4(fy1), round4(fx2), round4(fy2)}
		if mapped.Label == "" {
			mapped.Label = mapped.ClassName
		}
		if mapped.ClassName == "" {
			mapped.ClassName = mapped.Label
		}
		mapped.BoundingBox = inference.BoundingBox{
			XMin: rn[0],
			YMin: rn[1],
			XMax: rn[2],
			YMax: rn[3],
		}
		mapped.BBoxNorm = rn
		mapped.BBox = inference.NormToPixel([4]float64{fx1, fy1, fx2, fy2}, frameW, frameH)

		trunc := !tile.FullFrame && isBoxTruncated(local, tile, frameW, frameH, 0.01)
		out = append(out, TileDetection{
			Det:       mapped,
			TileIndex: tile.Index,
			Truncated: trunc,
		})
	}
	return out
}

// MergeTileDetections merges cross-tile detections via class-aware NMS preferring whole copies.
func MergeTileDetections(dets []TileDetection, iouThreshold float64) []inference.Detection {
	if len(dets) == 0 {
		return nil
	}
	if iouThreshold <= 0 {
		iouThreshold = DefaultTileIOUThreshold
	}

	ordered := make([]TileDetection, len(dets))
	copy(ordered, dets)
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].Truncated != ordered[j].Truncated {
			return !ordered[i].Truncated
		}
		return ordered[i].Det.Confidence > ordered[j].Det.Confidence
	})

	kept := make([]TileDetection, 0, len(ordered))
	for _, cand := range ordered {
		suppressed := false
		for _, win := range kept {
			if win.Det.ClassID != cand.Det.ClassID {
				continue
			}
			if inference.BoxIoU(win.Det.BBoxNorm, cand.Det.BBoxNorm) > iouThreshold {
				suppressed = true
				break
			}
			if cand.Truncated && containment(cand.Det.BBoxNorm, win.Det.BBoxNorm) >= DefaultContainmentThreshold {
				suppressed = true
				break
			}
		}
		if !suppressed {
			kept = append(kept, cand)
		}
	}

	sort.Slice(kept, func(i, j int) bool {
		return kept[i].Det.Confidence > kept[j].Det.Confidence
	})

	out := make([]inference.Detection, len(kept))
	for i, k := range kept {
		out[i] = k.Det
	}
	return out
}

func isBoxTruncated(local [4]float64, tile Tile, frameW, frameH int, eps float64) bool {
	if local[0] <= eps && tile.Rect.Min.X > 0 {
		return true
	}
	if local[1] <= eps && tile.Rect.Min.Y > 0 {
		return true
	}
	if local[2] >= 1.0-eps && tile.Rect.Max.X < frameW {
		return true
	}
	if local[3] >= 1.0-eps && tile.Rect.Max.Y < frameH {
		return true
	}
	return false
}

func containment(inner, outer [4]float64) float64 {
	area := inference.BoxArea(inner)
	if area <= 0 {
		return 0
	}
	return inference.IntersectionArea(inner, outer) / area
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}
