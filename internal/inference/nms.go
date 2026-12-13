// File: internal/inference/nms.go
// Module: inference — Detection data types, coordinate helpers, IoU, and Pure Go NMS.
// Inputs: slice of Detection candidates and IoU suppression threshold.
// Outputs: class-aware NMS-filtered []Detection sorted by descending confidence.
// Dependencies: math, sort (standard library only).

package inference

import (
	"math"
	"sort"
)

// BoundingBox matches opensensor/light-object-detect normalized (0-1) schema for lightNVR.
type BoundingBox struct {
	XMin float64 `json:"x_min"`
	YMin float64 `json:"y_min"`
	XMax float64 `json:"x_max"`
	YMax float64 `json:"y_max"`
}

// Detection represents one detected object in both lightNVR and Go/UI coordinate formats.
type Detection struct {
	Label       string      `json:"label"`
	Confidence  float64     `json:"confidence"`
	BoundingBox BoundingBox `json:"bounding_box"`
	ClassID     int         `json:"class_id"`
	ClassName   string      `json:"class_name"`
	BBox        [4]int      `json:"bbox"`
	BBoxNorm    [4]float64  `json:"bbox_norm"`
}

// ApplyNMS performs class-aware Non-Maximum Suppression using normalized bounding boxes.
func ApplyNMS(detections []Detection, iouThreshold float64) []Detection {
	if len(detections) == 0 {
		return nil
	}

	sorted := make([]Detection, len(detections))
	copy(sorted, detections)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Confidence > sorted[j].Confidence
	})

	kept := make([]Detection, 0, len(sorted))
	for _, cand := range sorted {
		suppressed := false
		for _, win := range kept {
			if win.ClassID != cand.ClassID {
				continue
			}
			if BoxIoU(win.BBoxNorm, cand.BBoxNorm) > iouThreshold {
				suppressed = true
				break
			}
		}
		if !suppressed {
			kept = append(kept, cand)
		}
	}
	return kept
}

// BoxIoU computes Intersection-over-Union for two [x1, y1, x2, y2] boxes.
func BoxIoU(a, b [4]float64) float64 {
	inter := IntersectionArea(a, b)
	if inter <= 0 {
		return 0
	}
	areaA := BoxArea(a)
	areaB := BoxArea(b)
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

// BoxArea computes non-negative area of a [x1, y1, x2, y2] box.
func BoxArea(b [4]float64) float64 {
	w := b[2] - b[0]
	h := b[3] - b[1]
	if w <= 0 || h <= 0 {
		return 0
	}
	return w * h
}

// IntersectionArea returns overlapping area between boxes a and b.
func IntersectionArea(a, b [4]float64) float64 {
	x1 := math.Max(a[0], b[0])
	y1 := math.Max(a[1], b[1])
	x2 := math.Min(a[2], b[2])
	y2 := math.Min(a[3], b[3])
	if x2 <= x1 || y2 <= y1 {
		return 0
	}
	return (x2 - x1) * (y2 - y1)
}

func makeDetection(x1, y1, x2, y2 float64, padW, padH int, scale float64, origW, origH, classID int, conf float64) (Detection, bool) {
	if scale <= 0 || origW <= 0 || origH <= 0 {
		return Detection{}, false
	}
	ux1 := (x1 - float64(padW)) / scale
	uy1 := (y1 - float64(padH)) / scale
	ux2 := (x2 - float64(padW)) / scale
	uy2 := (y2 - float64(padH)) / scale

	nx1 := clamp01(ux1 / float64(origW))
	ny1 := clamp01(uy1 / float64(origH))
	nx2 := clamp01(ux2 / float64(origW))
	ny2 := clamp01(uy2 / float64(origH))
	if nx2 <= nx1 || ny2 <= ny1 {
		return Detection{}, false
	}

	label := COCOLabel(classID)
	rn := [4]float64{round4(nx1), round4(ny1), round4(nx2), round4(ny2)}
	return Detection{
		Label:      label,
		Confidence: round4(conf),
		BoundingBox: BoundingBox{
			XMin: rn[0],
			YMin: rn[1],
			XMax: rn[2],
			YMax: rn[3],
		},
		ClassID:   classID,
		ClassName: label,
		BBoxNorm:  rn,
		BBox:      NormToPixel([4]float64{nx1, ny1, nx2, ny2}, origW, origH),
	}, true
}

// NormToPixel converts normalized [0,1] coordinates to integer pixel [x1, y1, x2, y2].
func NormToPixel(norm [4]float64, width, height int) [4]int {
	return [4]int{
		int(math.Round(clamp01(norm[0]) * float64(width))),
		int(math.Round(clamp01(norm[1]) * float64(height))),
		int(math.Round(clamp01(norm[2]) * float64(width))),
		int(math.Round(clamp01(norm[3]) * float64(height))),
	}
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
