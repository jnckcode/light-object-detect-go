// File: internal/inference/coco.go
// Module: inference — Official 80-class COCO label table and class ID lookup helper.
// Inputs: integer class_id from YOLO26n or YOLOv8n/YOLO11n output tensor.
// Outputs: human-readable COCO label string (or "class_<id>" fallback).
// Dependencies: strconv, strings (standard library only).

package inference

import "strconv"

// COCOLabels contains the 80 standard MS COCO object classes in index order (0..79).
var COCOLabels = [80]string{
	"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
	"traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
	"dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
	"umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
	"kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
	"bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
	"sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
	"couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
	"keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
	"clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
}

// COCOLabel returns the COCO class name for classID, or "class_<id>" if out of range.
func COCOLabel(classID int) string {
	if classID >= 0 && classID < len(COCOLabels) {
		return COCOLabels[classID]
	}
	return "class_" + strconv.Itoa(classID)
}
