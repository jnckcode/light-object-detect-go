// File: internal/inference/decoder_yolov8.go
// Module: inference — Decoder for YOLOv8n / YOLO11n tensors of shape [1, 4+C, N] with Pure Go NMS.
// Inputs: raw float32 output tensor, channel count, anchor count, letterbox params, thresholds.
// Outputs: []Detection filtered by confidence and merged via ApplyNMS.
// Dependencies: internal/inference (Detection, ApplyNMS, makeDetection).

package inference

// DecodeYOLOv8 transposes [1, channels, anchors] in-place and applies Pure Go NMS.
func DecodeYOLOv8(output []float32, channels, anchors int, padW, padH int, scale float64, origW, origH int, confThreshold, iouThreshold float64) []Detection {
	if channels <= 4 || anchors <= 0 || len(output) < channels*anchors {
		return nil
	}

	numClasses := channels - 4
	candidates := make([]Detection, 0, 32)

	for i := 0; i < anchors; i++ {
		bestClass := 0
		bestScore := float64(output[4*anchors+i])
		for c := 1; c < numClasses; c++ {
			score := float64(output[(4+c)*anchors+i])
			if score > bestScore {
				bestScore = score
				bestClass = c
			}
		}
		if bestScore < confThreshold {
			continue
		}

		cx := float64(output[0*anchors+i])
		cy := float64(output[1*anchors+i])
		w := float64(output[2*anchors+i])
		h := float64(output[3*anchors+i])

		x1 := cx - w/2.0
		y1 := cy - h/2.0
		x2 := cx + w/2.0
		y2 := cy + h/2.0

		if det, ok := makeDetection(x1, y1, x2, y2, padW, padH, scale, origW, origH, bestClass, bestScore); ok {
			candidates = append(candidates, det)
		}
	}

	return ApplyNMS(candidates, iouThreshold)
}
