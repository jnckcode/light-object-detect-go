//go:build !cgo

// File: internal/inference/ort_nocgo.go
// Module: inference — Non-CGo stub allowing pure-Go vet/tests on hosts without C compiler.
// Inputs: ONNX model path and optional shared library path.
// Outputs: explicit error noting CGO_ENABLED=1 is required for ONNX Runtime CGo execution.
// Dependencies: errors, internal/inference.

package inference

import "errors"

func openORTSession(_, _ string) (ortRunner, error) {
	return nil, errors.New("inference: onnxruntime_go requires CGO_ENABLED=1")
}
