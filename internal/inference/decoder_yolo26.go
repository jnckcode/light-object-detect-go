// File: internal/inference/decoder_yolo26.go
// Module: inference — NMS-free decoder for YOLO26n ONNX tensors of shape [1, M, 6].
// Inputs: raw float32 output tensor, row count, letterbox params, threshold, image size.
// Outputs: []Detection sorted by descending confidence without extra NMS.
// Dependencies: math, sort (standard library), internal/inference (Detection, makeDetection).

package inference

import (
	"math"
	"sort"
)

// DecodeYOLO26 parses NMS-free YOLO26 output [1, rows, 6] -> [x1, y1, x2, y2, score, class_id].
func DecodeYOLO26(output []float32, rows int, padW, padH int, scale float64, origW, origH int, confThreshold float64) []Detection {
	if rows <= 0 || len(output) < rows*6 {
		return nil
	}

	results := make([]Detection, 0, 16)
	for i := 0; i < rows; i++ {
		base := i * 6
		score := float64(output[base+4])
		if score < confThreshold {
			continue
		}

		x1 := float64(output[base+0])
		y1 := float64(output[base+1])
		x2 := float64(output[base+2])
		y2 := float64(output[base+3])
		cid := int(math.Round(float64(output[base+5])))

		if det, ok := makeDetection(x1, y1, x2, y2, padW, padH, scale, origW, origH, cid, score); ok {
			results = append(results, det)
		}
	}

	sort.Slice(results, func(i, j int) bool {
		return results[i].Confidence > results[j].Confidence
	})
	return results
}
