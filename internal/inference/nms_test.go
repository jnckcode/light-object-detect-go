// File: internal/inference/nms_test.go
// Module: inference — Unit tests for COCO labels, BufferPool, ApplyNMS, YOLO26n & YOLOv8n decoders.
// Inputs: synthetic [1, 300, 6] and [1, 84, N] tensors without ONNX Runtime CGo library.
// Outputs: verification of NMS-free YOLO26n decoding, YOLOv8n transpose + NMS, and pool reuse.
// Dependencies: testing, math, light-object-detect-go/internal/inference.

package inference

import (
	"image"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestCOCOLabel(t *testing.T) {
	if got := COCOLabel(0); got != "person" {
		t.Fatalf("COCOLabel(0) = %q, want person", got)
	}
	if got := COCOLabel(2); got != "car" {
		t.Fatalf("COCOLabel(2) = %q, want car", got)
	}
	if got := COCOLabel(79); got != "toothbrush" {
		t.Fatalf("COCOLabel(79) = %q, want toothbrush", got)
	}
	if got := COCOLabel(99); got != "class_99" {
		t.Fatalf("COCOLabel(99) = %q, want class_99", got)
	}
}

func TestDecodeYOLO26NMSFree(t *testing.T) {
	const rows = 300
	tensor := make([]float32, rows*6)

	// Detection 0: person at [100, 50, 200, 250] conf=0.91, class=0
	copy(tensor[0:6], []float32{100, 50, 200, 250, 0.91, 0})
	// Detection 1: overlapping person (YOLO26n is NMS-free, so decoder keeps both)
	copy(tensor[6:12], []float32{105, 55, 195, 245, 0.72, 0})
	// Detection 2: below threshold 0.35 -> filtered out
	copy(tensor[12:18], []float32{10, 10, 40, 40, 0.25, 2})

	dets := DecodeYOLO26(tensor, rows, 0, 16, 0.5, 832, 448, 0.35)
	if len(dets) != 2 {
		t.Fatalf("DecodeYOLO26 returned %d detections, want 2", len(dets))
	}
	if dets[0].ClassName != "person" || dets[0].Confidence < 0.9 {
		t.Fatalf("unexpected top detection: %+v", dets[0])
	}
	// x1=(100-0)/0.5=200 on 832w => 200/832 ~= 0.2404
	if math.Abs(dets[0].BBoxNorm[0]-200.0/832.0) > 0.001 {
		t.Fatalf("unexpected norm x1: got %.4f, want %.4f", dets[0].BBoxNorm[0], 200.0/832.0)
	}
}

func TestDecodeYOLOv8TransposeAndNMS(t *testing.T) {
	const channels = 84
	const anchors = 6
	tensor := make([]float32, channels*anchors)

	setAnchor := func(idx int, cx, cy, w, h float32, classID int, score float32) {
		tensor[0*anchors+idx] = cx
		tensor[1*anchors+idx] = cy
		tensor[2*anchors+idx] = w
		tensor[3*anchors+idx] = h
		tensor[(4+classID)*anchors+idx] = score
	}

	// Two heavily overlapping person boxes -> NMS keeps higher score (0.88).
	setAnchor(0, 200, 120, 80, 160, 0, 0.65)
	setAnchor(1, 202, 122, 80, 160, 0, 0.88)
	// Separate car box -> kept.
	setAnchor(2, 340, 180, 100, 60, 2, 0.79)
	// Low confidence -> ignored.
	setAnchor(3, 50, 50, 20, 20, 1, 0.20)

	dets := DecodeYOLOv8(tensor, channels, anchors, 0, 0, 1.0, 416, 256, 0.35, 0.45)
	if len(dets) != 2 {
		t.Fatalf("DecodeYOLOv8 returned %d detections, want 2: %+v", len(dets), dets)
	}
	if dets[0].ClassName != "person" || math.Abs(dets[0].Confidence-0.88) > 0.001 {
		t.Fatalf("expected top detection person@0.88, got %+v", dets[0])
	}
	if dets[1].ClassName != "car" || math.Abs(dets[1].Confidence-0.79) > 0.001 {
		t.Fatalf("expected second detection car@0.79, got %+v", dets[1])
	}
}

func TestApplyNMSClassAware(t *testing.T) {
	box := [4]float64{0.2, 0.2, 0.5, 0.8}
	dets := []Detection{
		{ClassID: 0, ClassName: "person", Confidence: 0.90, BBoxNorm: box},
		{ClassID: 3, ClassName: "motorcycle", Confidence: 0.85, BBoxNorm: box},
		{ClassID: 0, ClassName: "person", Confidence: 0.60, BBoxNorm: box},
	}
	kept := ApplyNMS(dets, 0.45)
	if len(kept) != 2 {
		t.Fatalf("expected 2 class-aware detections, got %d", len(kept))
	}
}

func TestBufferPool(t *testing.T) {
	pool := NewBufferPool(416, 256)
	tBuf := pool.GetTensor()
	if len(*tBuf) != 3*416*256 {
		t.Fatalf("unexpected tensor len %d", len(*tBuf))
	}
	pool.PutTensor(tBuf)

	img := pool.GetImage()
	if img.Bounds().Dx() != 416 || img.Bounds().Dy() != 256 {
		t.Fatalf("unexpected image bounds %v", img.Bounds())
	}
	c := img.RGBAAt(0, 0)
	if c.R != 114 || c.G != 114 || c.B != 114 || c.A != 255 {
		t.Fatalf("expected letterbox gray (114,114,114,255), got %+v", c)
	}
	pool.PutImage(img)
}

type fakeRunner struct {
	meta      ModelMetadata
	outData   []float32
	outShape  []int64
	destroyed *bool
	events    *[]string
}

func (f *fakeRunner) Metadata() ModelMetadata { return f.meta }

func (f *fakeRunner) Run(input []float32, consume func(outData []float32, outShape []int64) error) error {
	if len(input) != 3*f.meta.InputWidth*f.meta.InputHeight {
		return os.ErrInvalid
	}
	return consume(f.outData, f.outShape)
}

func (f *fakeRunner) Destroy() error {
	*f.destroyed = true
	*f.events = append(*f.events, "destroy:"+f.meta.Family)
	return nil
}

func TestEnginePredictAndHotSwap(t *testing.T) {
	tmp := t.TempDir()
	yolo26Path := filepath.Join(tmp, "yolo26n.onnx")
	yolov8Path := filepath.Join(tmp, "yolov8n.onnx")
	if err := os.WriteFile(yolo26Path, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(yolov8Path, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	var events []string
	var destroyed26, destroyed8 bool

	y26Out := make([]float32, 300*6)
	copy(y26Out[0:6], []float32{40, 20, 200, 220, 0.92, 0})

	const anchors = 4
	y8Out := make([]float32, 84*anchors)
	y8Out[0*anchors+0] = 320
	y8Out[1*anchors+0] = 320
	y8Out[2*anchors+0] = 160
	y8Out[3*anchors+0] = 160
	y8Out[(4+2)*anchors+0] = 0.87

	eng, err := NewEngine("")
	if err != nil {
		t.Fatalf("NewEngine(\"\") error = %v", err)
	}
	eng.openFn = func(path, _ string) (ortRunner, error) {
		if path == yolo26Path {
			events = append(events, "open:yolo26n")
			return &fakeRunner{
				meta:      ModelMetadata{ModelPath: path, Family: FamilyYOLO26, InputWidth: 416, InputHeight: 256, OutputShape: []int64{1, 300, 6}},
				outData:   y26Out,
				outShape:  []int64{1, 300, 6},
				destroyed: &destroyed26,
				events:    &events,
			}, nil
		}
		events = append(events, "open:yolov8n")
		return &fakeRunner{
			meta:      ModelMetadata{ModelPath: path, Family: FamilyYOLOv8, InputWidth: 640, InputHeight: 640, OutputShape: []int64{1, 84, anchors}},
			outData:   y8Out,
			outShape:  []int64{1, 84, anchors},
			destroyed: &destroyed8,
			events:    &events,
		}, nil
	}

	if err := eng.SwapModel(yolo26Path); err != nil {
		t.Fatalf("SwapModel(yolo26n) error = %v", err)
	}
	frame := image.NewRGBA(image.Rect(0, 0, 1280, 720))
	dets, err := eng.Predict(frame, 0.35)
	if err != nil || len(dets) != 1 || dets[0].ClassName != "person" {
		t.Fatalf("Predict yolo26n failed: dets=%+v err=%v", dets, err)
	}

	if err := eng.SwapModel(yolov8Path); err != nil {
		t.Fatalf("SwapModel(yolov8n) error = %v", err)
	}
	if !destroyed26 {
		t.Fatalf("expected old yolo26n session to be Destroy()'d during SwapModel")
	}
	if len(events) != 3 || events[0] != "open:yolo26n" || events[1] != "destroy:yolo26n" || events[2] != "open:yolov8n" {
		t.Fatalf("expected destroy-before-open ordering, got %v", events)
	}
	dets8, err := eng.Predict(frame, 0.35)
	if err != nil || len(dets8) != 1 || dets8[0].ClassName != "car" {
		t.Fatalf("Predict yolov8n failed: dets=%+v err=%v", dets8, err)
	}
	_ = eng.Close()
	if !destroyed8 {
		t.Fatalf("expected Close() to destroy active yolov8n session")
	}
}
