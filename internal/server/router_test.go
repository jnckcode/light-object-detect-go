// File: internal/server/router_test.go
// Module: server — Unit tests for HTTP routes, content negotiation, and settings API.
// Inputs: httptest requests against NewRouter with embedded web.Assets and memory store.
// Outputs: Verification of GET / (HTML vs JSON), GET /health, GET /api/v1/backends, PUT /api/ui/settings.
// Dependencies: net/http/httptest, encoding/json, light-object-detect-go/internal/store, web.

package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"light-object-detect-go/internal/store"
	"light-object-detect-go/web"
)

func TestRouterPhase1Endpoints(t *testing.T) {
	repo, err := store.NewRepository(nil)
	if err != nil {
		t.Fatalf("NewRepository error = %v", err)
	}

	handler := NewRouter(RouterConfig{
		Repo:      repo,
		WebFS:     web.Assets,
		ModelsDir: t.TempDir(),
		Telemetry: NewTelemetryReader(),
		Version:   "0.1.0",
	})

	// 1. GET / with Accept: text/html serves Modern Soft UI HTML.
	reqHTML := httptest.NewRequest(http.MethodGet, "/", nil)
	reqHTML.Header.Set("Accept", "text/html,application/xhtml+xml")
	recHTML := httptest.NewRecorder()
	handler.ServeHTTP(recHTML, reqHTML)
	if recHTML.Code != http.StatusOK || !strings.Contains(recHTML.Header().Get("Content-Type"), "text/html") {
		t.Fatalf("expected HTML 200, got %d (%s)", recHTML.Code, recHTML.Header().Get("Content-Type"))
	}
	if !strings.Contains(recHTML.Body.String(), "LightDetect Go") {
		t.Fatalf("HTML missing expected title")
	}

	// 2. GET / with Accept: application/json serves JSON metadata.
	reqJSON := httptest.NewRequest(http.MethodGet, "/", nil)
	reqJSON.Header.Set("Accept", "application/json")
	recJSON := httptest.NewRecorder()
	handler.ServeHTTP(recJSON, reqJSON)
	if recJSON.Code != http.StatusOK || !strings.Contains(recJSON.Header().Get("Content-Type"), "application/json") {
		t.Fatalf("expected JSON 200, got %d", recJSON.Code)
	}
	var rootMeta map[string]any
	if err := json.Unmarshal(recJSON.Body.Bytes(), &rootMeta); err != nil {
		t.Fatalf("unmarshal root JSON: %v", err)
	}
	if rootMeta["active_model"] != "yolo26n" || rootMeta["default_backend"] != "onnx" {
		t.Fatalf("unexpected root metadata: %+v", rootMeta)
	}

	// 3. GET /health
	recHealth := httptest.NewRecorder()
	handler.ServeHTTP(recHealth, httptest.NewRequest(http.MethodGet, "/health", nil))
	if recHealth.Code != http.StatusOK {
		t.Fatalf("GET /health status = %d", recHealth.Code)
	}
	var health map[string]any
	if err := json.Unmarshal(recHealth.Body.Bytes(), &health); err != nil {
		t.Fatalf("unmarshal health: %v", err)
	}
	if health["status"] != "healthy" || health["model"] != "yolo26n" {
		t.Fatalf("unexpected health payload: %+v", health)
	}

	// 4. GET /api/v1/backends
	recBackends := httptest.NewRecorder()
	handler.ServeHTTP(recBackends, httptest.NewRequest(http.MethodGet, "/api/v1/backends", nil))
	if recBackends.Code != http.StatusOK {
		t.Fatalf("GET /api/v1/backends status = %d", recBackends.Code)
	}

	// 5. PUT /api/ui/settings & GET /api/ui/state
	body := bytes.NewBufferString(`{"active_model":"yolov8n","confidence_threshold":0.42,"default_tiles":4,"min_object_px":60}`)
	reqPut := httptest.NewRequest(http.MethodPut, "/api/ui/settings", body)
	recPut := httptest.NewRecorder()
	handler.ServeHTTP(recPut, reqPut)
	if recPut.Code != http.StatusOK {
		t.Fatalf("PUT /api/ui/settings status = %d, body=%s", recPut.Code, recPut.Body.String())
	}
	if repo.GetSettings().ActiveModel != "yolov8n" {
		t.Fatalf("expected active_model yolov8n after PUT, got %s", repo.GetSettings().ActiveModel)
	}
}
