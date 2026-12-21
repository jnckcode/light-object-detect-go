// File: internal/inference/engine.go
// Module: inference — Dual-model inference engine with auto-shape detection & RWMutex hot-swap.
// Inputs: image.Image frame, confidence threshold, and ONNX model path for SwapModel.
// Outputs: []Detection in full-frame pixel and normalized coordinates.
// Dependencies: golang.org/x/image/draw, internal/inference (pool, decoders, nms).

package inference

import (
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"sync"

	xdraw "golang.org/x/image/draw"
)

const (
	FamilyYOLO26  = "yolo26n"
	FamilyYOLOv8  = "yolov8n"
	FamilyUnknown = "unknown"
)

// ModelMetadata describes the currently loaded ONNX model's tensor contract.
type ModelMetadata struct {
	ModelPath   string  `json:"model_path"`
	Family      string  `json:"family"`
	InputName   string  `json:"input_name"`
	OutputName  string  `json:"output_name"`
	InputWidth  int     `json:"input_width"`
	InputHeight int     `json:"input_height"`
	OutputShape []int64 `json:"output_shape"`
}

type ortRunner interface {
	Metadata() ModelMetadata
	Run(inputData []float32, consume func(outData []float32, outShape []int64) error) error
	Destroy() error
}

// EngineOption configures optional Engine parameters.
type EngineOption func(*Engine)

// WithSharedLibraryPath overrides the path to libonnxruntime.so / onnxruntime.dll.
func WithSharedLibraryPath(path string) EngineOption {
	return func(e *Engine) {
		e.sharedLibPath = path
	}
}

// WithIOUThreshold sets the IoU threshold used by YOLOv8n/YOLO11n Pure Go NMS.
func WithIOUThreshold(iou float64) EngineOption {
	return func(e *Engine) {
		if iou > 0 && iou < 1 {
			e.iouThreshold = iou
		}
	}
}

// Engine executes thread-safe dual-model ONNX inference and memory-safe hot-swapping.
type Engine struct {
	mu            sync.RWMutex
	runner        ortRunner
	pool          *BufferPool
	meta          ModelMetadata
	iouThreshold  float64
	sharedLibPath string
	openFn        func(modelPath, sharedLibPath string) (ortRunner, error)
}

// NewEngine initializes an Engine and optionally loads an initial ONNX model file.
func NewEngine(modelPath string, opts ...EngineOption) (*Engine, error) {
	e := &Engine{
		iouThreshold: 0.45,
		openFn:       openORTSession,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(e)
		}
	}
	if modelPath != "" {
		if err := e.SwapModel(modelPath); err != nil {
			return nil, err
		}
	}
	return e, nil
}

// SwapModel waits for active inferences, destroys the old CGo session, and loads modelPath.
func (e *Engine) SwapModel(modelPath string) error {
	if modelPath == "" {
		return errors.New("inference: model path is empty")
	}
	if _, err := os.Stat(modelPath); err != nil {
		return fmt.Errorf("inference: stat model %q: %w", modelPath, err)
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	// Free old ONNX session first so peak RAM stays under STB 2GB budget during swap.
	if e.runner != nil {
		_ = e.runner.Destroy()
		e.runner = nil
		e.pool = nil
		e.meta = ModelMetadata{}
	}

	runner, err := e.openFn(modelPath, e.sharedLibPath)
	if err != nil {
		return err
	}

	meta := runner.Metadata()
	if meta.Family == "" {
		meta.Family = detectModelFamily(meta.OutputShape)
	}
	e.runner = runner
	e.meta = meta
	e.pool = NewBufferPool(meta.InputWidth, meta.InputHeight)
	return nil
}

// Predict letterboxes img into a pooled NCHW float32 buffer, runs ONNX, and decodes detections.
func (e *Engine) Predict(img image.Image, confThreshold float64) ([]Detection, error) {
	if img == nil {
		return nil, errors.New("inference: nil input image")
	}
	if confThreshold <= 0 {
		confThreshold = 0.35
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	if e.runner == nil || e.pool == nil {
		return nil, errors.New("inference: no active ONNX model loaded")
	}

	meta := e.meta
	origBounds := img.Bounds()
	origW := origBounds.Dx()
	origH := origBounds.Dy()
	if origW <= 0 || origH <= 0 {
		return nil, errors.New("inference: empty image bounds")
	}

	scale := math.Min(float64(meta.InputWidth)/float64(origW), float64(meta.InputHeight)/float64(origH))
	newW := maxInt(1, int(float64(origW)*scale))
	newH := maxInt(1, int(float64(origH)*scale))
	padW := (meta.InputWidth - newW) / 2
	padH := (meta.InputHeight - newH) / 2

	rgba := e.pool.GetImage()
	defer e.pool.PutImage(rgba)

	dstRect := image.Rect(padW, padH, padW+newW, padH+newH)
	xdraw.ApproxBiLinear.Scale(rgba, dstRect, img, origBounds, xdraw.Over, nil)

	tensorPtr := e.pool.GetTensor()
	defer e.pool.PutTensor(tensorPtr)
	rgbaToNCHW(rgba, *tensorPtr, meta.InputWidth, meta.InputHeight)

	var detections []Detection
	err := e.runner.Run(*tensorPtr, func(outData []float32, outShape []int64) error {
		var decErr error
		detections, decErr = decodeByShape(outData, outShape, padW, padH, scale, origW, origH, confThreshold, e.iouThreshold)
		return decErr
	})
	if err != nil {
		return nil, err
	}
	return detections, nil
}

// InputDims returns the active model's expected input width and height.
func (e *Engine) InputDims() (int, int) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.meta.InputWidth <= 0 || e.meta.InputHeight <= 0 {
		return 416, 256
	}
	return e.meta.InputWidth, e.meta.InputHeight
}

// Metadata returns a snapshot of the currently loaded model metadata.
func (e *Engine) Metadata() (ModelMetadata, bool) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.runner == nil {
		return ModelMetadata{}, false
	}
	cp := e.meta
	cp.OutputShape = append([]int64(nil), e.meta.OutputShape...)
	return cp, true
}

// Close releases the active ONNX Runtime session.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.runner == nil {
		return nil
	}
	err := e.runner.Destroy()
	e.runner = nil
	e.pool = nil
	e.meta = ModelMetadata{}
	return err
}

func decodeByShape(outData []float32, outShape []int64, padW, padH int, scale float64, origW, origH int, conf, iou float64) ([]Detection, error) {
	switch detectModelFamily(outShape) {
	case FamilyYOLO26:
		// YOLO26n NMS-free format: [1, 300, 6]
		return DecodeYOLO26(outData, int(outShape[1]), padW, padH, scale, origW, origH, conf), nil
	case FamilyYOLOv8:
		// YOLOv8n / YOLO11n format: [1, 84, N]
		return DecodeYOLOv8(outData, int(outShape[1]), int(outShape[2]), padW, padH, scale, origW, origH, conf, iou), nil
	default:
		return nil, fmt.Errorf("inference: unsupported output shape %v", outShape)
	}
}

func rgbaToNCHW(rgba *image.RGBA, dst []float32, w, h int) {
	plane := w * h
	const inv255 = float32(1.0 / 255.0)
	pix := rgba.Pix
	stride := rgba.Stride

	for y := 0; y < h; y++ {
		rowOff := y * stride
		dstOff := y * w
		for x := 0; x < w; x++ {
			p := rowOff + x*4
			idx := dstOff + x
			dst[idx] = float32(pix[p+0]) * inv255
			dst[plane+idx] = float32(pix[p+1]) * inv255
			dst[2*plane+idx] = float32(pix[p+2]) * inv255
		}
	}
}

func detectModelFamily(outShape []int64) string {
	if len(outShape) == 3 {
		if outShape[2] == 6 {
			return FamilyYOLO26
		}
		if outShape[1] > 4 {
			return FamilyYOLOv8
		}
	}
	return FamilyUnknown
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
