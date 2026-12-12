//go:build cgo

// File: internal/inference/ort_cgo.go
// Module: inference — CGo ONNX Runtime session wrapper (1-thread Cortex-A53 safe).
// Inputs: ONNX model path, optional shared library path, and NCHW float32 tensor.
// Outputs: ortRunner implementation executing yalue/onnxruntime_go with strict Destroy().
// Dependencies: github.com/yalue/onnxruntime_go, sync, internal/inference.

package inference

import (
	"fmt"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

var ortEnvMu sync.Mutex

type cgoORTSession struct {
	sess *ort.DynamicAdvancedSession
	meta ModelMetadata
}

func ensureORTEnvironment(sharedLibPath string) error {
	ortEnvMu.Lock()
	defer ortEnvMu.Unlock()

	if ort.IsInitialized() {
		return nil
	}
	if sharedLibPath != "" {
		ort.SetSharedLibraryPath(sharedLibPath)
	}
	if err := ort.InitializeEnvironment(); err != nil {
		return fmt.Errorf("inference: init onnxruntime env: %w", err)
	}
	return nil
}

func openORTSession(modelPath, sharedLibPath string) (ortRunner, error) {
	if err := ensureORTEnvironment(sharedLibPath); err != nil {
		return nil, err
	}

	inputs, outputs, err := ort.GetInputOutputInfo(modelPath)
	if err != nil {
		return nil, fmt.Errorf("inference: inspect model io %q: %w", modelPath, err)
	}
	if len(inputs) == 0 || len(outputs) == 0 {
		return nil, fmt.Errorf("inference: model %q missing input/output tensors", modelPath)
	}

	inInfo := inputs[0]
	outInfo := outputs[0]

	inH, inW := 256, 416
	if len(inInfo.Dimensions) >= 4 {
		if inInfo.Dimensions[2] > 0 {
			inH = int(inInfo.Dimensions[2])
		}
		if inInfo.Dimensions[3] > 0 {
			inW = int(inInfo.Dimensions[3])
		}
	}

	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("inference: create session options: %w", err)
	}
	defer func() { _ = opts.Destroy() }()

	if err := opts.SetIntraOpNumThreads(1); err != nil {
		return nil, fmt.Errorf("inference: set intra_op_num_threads=1: %w", err)
	}
	if err := opts.SetInterOpNumThreads(1); err != nil {
		return nil, fmt.Errorf("inference: set inter_op_num_threads=1: %w", err)
	}
	_ = opts.AddSessionConfigEntry("session.intra_op.allow_spinning", "0")
	_ = opts.AddSessionConfigEntry("session.inter_op.allow_spinning", "0")

	sess, err := ort.NewDynamicAdvancedSession(
		modelPath,
		[]string{inInfo.Name},
		[]string{outInfo.Name},
		opts,
	)
	if err != nil {
		return nil, fmt.Errorf("inference: open session %q: %w", modelPath, err)
	}

	outShape := append([]int64(nil), outInfo.Dimensions...)
	meta := ModelMetadata{
		ModelPath:   modelPath,
		Family:      detectModelFamily(outShape),
		InputName:   inInfo.Name,
		OutputName:  outInfo.Name,
		InputWidth:  inW,
		InputHeight: inH,
		OutputShape: outShape,
	}

	return &cgoORTSession{sess: sess, meta: meta}, nil
}

func (s *cgoORTSession) Metadata() ModelMetadata {
	return s.meta
}

func (s *cgoORTSession) Run(inputData []float32) ([]float32, []int64, error) {
	inShape := ort.NewShape(1, 3, int64(s.meta.InputHeight), int64(s.meta.InputWidth))
	inTensor, err := ort.NewTensor(inShape, inputData)
	if err != nil {
		return nil, nil, fmt.Errorf("inference: create input tensor: %w", err)
	}
	defer func() { _ = inTensor.Destroy() }()

	outputs := []ort.Value{nil}
	if err := s.sess.Run([]ort.Value{inTensor}, outputs); err != nil {
		return nil, nil, fmt.Errorf("inference: run session: %w", err)
	}
	if outputs[0] == nil {
		return nil, nil, fmt.Errorf("inference: nil output tensor")
	}
	defer func() { _ = outputs[0].Destroy() }()

	outTensor, ok := outputs[0].(*ort.Tensor[float32])
	if !ok {
		return nil, nil, fmt.Errorf("inference: unexpected output tensor type %T", outputs[0])
	}

	raw := outTensor.GetData()
	copied := make([]float32, len(raw))
	copy(copied, raw)
	return copied, []int64(outTensor.GetShape()), nil
}

func (s *cgoORTSession) Destroy() error {
	if s.sess == nil {
		return nil
	}
	err := s.sess.Destroy()
	s.sess = nil
	return err
}
