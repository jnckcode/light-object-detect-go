// File: internal/tiler/grid.go
// Module: tiler — Fixed-budget crop grid planner preserving model aspect ratio and scale.
// Inputs: frame dimensions, model input dimensions, min_object_px, and overlap ratio.
// Outputs: ordered []Tile slice (tile 0 is always full frame) plus overflow indicator.
// Dependencies: image, math (standard library only; no inference/store/server deps).

package tiler

import (
	"image"
	"math"
)

const (
	// MinModelPx is the smallest object in model input pixels reliably resolved by YOLO.
	MinModelPx = 24
	// MaxTiles caps the grid size to keep sweep duration within a person's dwell time.
	MaxTiles = 32
	// DefaultOverlap is the default fractional overlap between adjacent crop tiles.
	DefaultOverlap = 0.25
)

// Tile describes one crop region in source-frame pixel coordinates.
type Tile struct {
	Index     int
	Rect      image.Rectangle
	FullFrame bool
}

// PlanTiles computes the tile grid for a frame so a minObjectPx object scales to >= MinModelPx.
// Tile 0 is always the full frame. If tiling offers no scale gain, only tile 0 is returned.
func PlanTiles(frameW, frameH, modelW, modelH, minObjectPx int, overlap float64) ([]Tile, bool) {
	full := Tile{
		Index:     0,
		Rect:      image.Rect(0, 0, frameW, frameH),
		FullFrame: true,
	}

	if minObjectPx <= 0 || frameW <= 0 || frameH <= 0 || modelW <= 0 || modelH <= 0 {
		return []Tile{full}, false
	}
	if overlap < 0.0 || overlap >= 1.0 {
		overlap = DefaultOverlap
	}

	requiredScale := float64(MinModelPx) / float64(minObjectPx)
	if requiredScale <= 0 {
		return []Tile{full}, false
	}

	// Degenerate: full frame already resolves minObjectPx at or above MinModelPx.
	fullScale := math.Min(float64(modelW)/float64(frameW), float64(modelH)/float64(frameH))
	if fullScale >= requiredScale {
		return []Tile{full}, false
	}

	regionW, regionH := regionDims(frameW, frameH, modelW, modelH, requiredScale)
	if regionW >= frameW && regionH >= frameH {
		return []Tile{full}, false
	}

	strideW := int(float64(regionW) * (1.0 - overlap))
	strideH := int(float64(regionH) * (1.0 - overlap))

	ys := axisStarts(frameH, regionH, strideH)
	xs := axisStarts(frameW, regionW, strideW)

	totalCount := 1 + len(ys)*len(xs)
	overflowed := totalCount > MaxTiles

	capSize := totalCount
	if capSize > MaxTiles {
		capSize = MaxTiles
	}
	tiles := make([]Tile, 0, capSize)
	tiles = append(tiles, full)

	for _, top := range ys {
		for _, left := range xs {
			if len(tiles) >= MaxTiles {
				return tiles, overflowed
			}
			tiles = append(tiles, Tile{
				Index: len(tiles),
				Rect:  image.Rect(left, top, left+regionW, top+regionH),
			})
		}
	}

	return tiles, overflowed
}

func regionDims(imgW, imgH, modelW, modelH int, requiredScale float64) (int, int) {
	t := math.Min(
		float64(imgW)/float64(modelW),
		math.Min(float64(imgH)/float64(modelH), 1.0/requiredScale),
	)
	rw := int(math.Floor(float64(modelW) * t))
	rh := int(math.Floor(float64(modelH) * t))
	if rw < 1 {
		rw = 1
	}
	if rh < 1 {
		rh = 1
	}
	return rw, rh
}

func axisStarts(total, region, stride int) []int {
	if region >= total {
		return []int{0}
	}
	if stride < 1 {
		stride = 1
	}
	span := total - region
	if float64(span) < float64(region)*0.15 {
		return []int{0}
	}

	stepsRegion := int(math.Ceil(float64(span) / float64(region)))
	stepsStride := int(math.Ceil(float64(span)/float64(stride) - 0.05))
	steps := 1
	if stepsRegion > steps {
		steps = stepsRegion
	}
	if stepsStride > steps {
		steps = stepsStride
	}

	starts := make([]int, steps+1)
	for i := 0; i <= steps; i++ {
		starts[i] = int(math.Round(float64(i) * float64(span) / float64(steps)))
	}
	return starts
}
