// File: internal/server/detect_handler_test.go
// Module: server — httptest suite for POST /api/v1/detect, lightNVR params, SwapModel, and /ws.
// Inputs: synthetic 1920x1080 JPEG in memory, mock Detector/ModelSwapper, and WebSocket dialer.
// Outputs: verification of lightNVR JSON schema, unknown query ignoring, tiling, and WS push.
// Dependencies: net/http/httptest, image/jpeg, github.com/coder/websocket, internal/server.

package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/jpeg"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"

	"light-object-detect-go/internal/inference"
	"light-object-detect-go/internal/store"
	"light-object-detect-go/internal/tiler"
	"light-object-detect-go/web"
)

type mockDetector struct {
	meta      inference.ModelMetadata
	swappedTo string
}

func (m *mockDetector) Predict(img image.Image, _ float64) ([]inference.Detection, error) {
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	return []inference.Detection{
		{
			ClassID:    0,
			ClassName:  "person",
			Confidence: 0.89,
			BBoxNorm:   [4]float64{0.2, 0.2, 0.4, 0.6},
			BBox:       inference.NormToPixel([4]float64{0.2, 0.2, 0.4, 0.6}, w, h),
		},
		{
			ClassID:    2,
			ClassName:  "car",
			Confidence: 0.81,
			BBoxNorm:   [4]float64{0.6, 0.5, 0.9, 0.8},
			BBox:       inference.NormToPixel([4]float64{0.6, 0.5, 0.9, 0.8}, w, h),
		},
	}, nil
}

func (m *mockDetector) InputDims() (int, int) {
	return 640, 640
}

func (m *mockDetector) Metadata() (inference.ModelMetadata, bool) {
	return m.meta, true
}

func (m *mockDetector) SwapModel(path string) error {
	m.swappedTo = path
	m.meta.ModelPath = path
	m.meta.Family = inferModelFamily(filepath.Base(path))
	return nil
}

func encodeTestJPEG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 75}); err != nil {
		t.Fatalf("encode test jpeg: %v", err)
	}
	return buf.Bytes()
}

func buildMultipartRequest(t *testing.T, url string, imgBytes []byte, fields map[string]string) *http.Request {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)

	fw, err := mw.CreateFormFile("file", "frame.jpg")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fw.Write(imgBytes); err != nil {
		t.Fatal(err)
	}
	for k, v := range fields {
		if err := mw.WriteField(k, v); err != nil {
			t.Fatal(err)
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, url, &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	return req
}

func TestHandleDetectLightNVRContractAndUnknownParams(t *testing.T) {
	repo, err := store.NewRepository(nil)
	if err != nil {
		t.Fatal(err)
	}
	det := &mockDetector{
		meta: inference.ModelMetadata{
			ModelPath:   "models/yolo26n_int8_416x256.onnx",
			Family:      "yolo26n",
			InputWidth:  640,
			InputHeight: 640,
		},
	}
	tele := NewTelemetryReader()
	hub := NewHub()
	handler := NewRouter(RouterConfig{
		Repo:      repo,
		Detector:  det,
		Swapper:   det,
		Scheduler: tiler.NewScheduler(time.Minute),
		Hub:       hub,
		WebFS:     web.Assets,
		ModelsDir: t.TempDir(),
		Telemetry: tele,
		Version:   "0.2.0",
	})

	jpg := encodeTestJPEG(t, 1920, 1080)
	// Include extra unknown parameters (lightnvr_version, cam_guid) that must be ignored silently.
	url := "/api/v1/detect?stream=driveway&filter_classes=person&tiles=4&min_object_px=60&tile_period=1&confidence_threshold=0.40&lightnvr_version=9.9&cam_guid=abc"
	req := buildMultipartRequest(t, url, jpg, map[string]string{
		"stream":       "form_should_lose_to_query",
		"unknown_form": "ignored",
	})

	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 OK, got %d: %s", rec.Code, rec.Body.String())
	}

	var resp DetectResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("unmarshal response: %v", err)
	}
	if !resp.Success || resp.Backend != "onnx" || resp.Filename != "frame.jpg" || resp.Model != "yolo26n" || resp.Stream != "driveway" {
		t.Fatalf("unexpected response header fields: %+v", resp)
	}
	if !resp.TileInfo.Enabled || resp.TileInfo.TotalTiles <= 1 {
		t.Fatalf("expected tiled detection enabled on 1080p, got %+v", resp.TileInfo)
	}
	if len(resp.Detections) == 0 {
		t.Fatalf("expected at least 1 filtered person detection")
	}
	for _, d := range resp.Detections {
		if d.Label != "person" || d.ClassName != "person" {
			t.Fatalf("filter_classes=person leaked label=%q class_name=%q", d.Label, d.ClassName)
		}
		if d.BoundingBox.XMax <= d.BoundingBox.XMin || d.BoundingBox.YMax <= d.BoundingBox.YMin {
			t.Fatalf("expected valid normalized bounding_box for lightNVR, got %+v", d.BoundingBox)
		}
		if d.BBox[2] <= d.BBox[0] || d.BBox[3] <= d.BBox[1] {
			t.Fatalf("expected valid pixel bbox, got %+v", d.BBox)
		}
	}

	logs := tele.RecentLogs(5)
	if len(logs) != 1 || logs[0].Stream != "driveway" {
		t.Fatalf("expected telemetry log entry for driveway, got %+v", logs)
	}
}

func TestHotSwapViaSettingsAndWebSocketBroadcast(t *testing.T) {
	modelsDir := t.TempDir()
	y26File := filepath.Join(modelsDir, "yolo26n_int8_416x256.onnx")
	y8File := filepath.Join(modelsDir, "yolov8n_int8_416x256.onnx")
	if err := os.WriteFile(y26File, []byte("onnx"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(y8File, []byte("onnx"), 0o644); err != nil {
		t.Fatal(err)
	}

	repo, _ := store.NewRepository(nil)
	det := &mockDetector{
		meta: inference.ModelMetadata{ModelPath: y26File, Family: "yolo26n", InputWidth: 640, InputHeight: 640},
	}
	hub := NewHub()
	handler := NewRouter(RouterConfig{
		Repo:      repo,
		Detector:  det,
		Swapper:   det,
		Scheduler: tiler.NewScheduler(time.Minute),
		Hub:       hub,
		WebFS:     web.Assets,
		ModelsDir: modelsDir,
		Telemetry: NewTelemetryReader(),
		Version:   "0.2.0",
	})

	// 1. Test PUT /api/ui/settings triggers SwapModel to yolov8n file.
	putReq := httptest.NewRequest(http.MethodPut, "/api/ui/settings", strings.NewReader(`{"active_model":"yolov8n","confidence_threshold":0.4,"default_tiles":1,"min_object_px":60}`))
	putRec := httptest.NewRecorder()
	handler.ServeHTTP(putRec, putReq)
	if putRec.Code != http.StatusOK {
		t.Fatalf("PUT settings status = %d: %s", putRec.Code, putRec.Body.String())
	}
	if det.swappedTo != y8File {
		t.Fatalf("expected SwapModel(%q), got %q", y8File, det.swappedTo)
	}

	// 2. Test WebSocket /ws receives detection event broadcast.
	ts := httptest.NewServer(handler)
	defer ts.Close()

	wsURL := "ws" + strings.TrimPrefix(ts.URL, "http") + "/ws"
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	conn, _, err := websocket.Dial(ctx, wsURL, nil)
	if err != nil {
		t.Fatalf("websocket dial: %v", err)
	}
	defer conn.Close(websocket.StatusNormalClosure, "")

	jpg := encodeTestJPEG(t, 640, 480)
	req := buildMultipartRequest(t, ts.URL+"/api/v1/detect?stream=frontyard", jpg, nil)
	req.RequestURI = ""
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /api/v1/detect: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from live test server, got %d", resp.StatusCode)
	}

	_, msgBytes, err := conn.Read(ctx)
	if err != nil {
		t.Fatalf("ws read: %v", err)
	}
	var evt DetectionEvent
	if err := json.Unmarshal(msgBytes, &evt); err != nil {
		t.Fatalf("unmarshal ws event: %v", err)
	}
	if evt.Type != "detection" || evt.Stream != "frontyard" || evt.PreviewJPEGB64 == "" {
		t.Fatalf("unexpected ws detection event: type=%s stream=%s previewLen=%d", evt.Type, evt.Stream, len(evt.PreviewJPEGB64))
	}
}

func TestEncodePreviewJPEGB64PassthroughAndResize(t *testing.T) {
	smallBytes := encodeTestJPEG(t, 640, 360)
	smallImg, format, err := image.Decode(bytes.NewReader(smallBytes))
	if err != nil {
		t.Fatal(err)
	}
	gotSmall := encodePreviewJPEGB64(smallImg, format, smallBytes)
	wantSmall := base64.StdEncoding.EncodeToString(smallBytes)
	if gotSmall != wantSmall {
		t.Fatalf("expected 640px JPEG preview passthrough without re-encode")
	}

	largeBytes := encodeTestJPEG(t, 1280, 720)
	largeImg, format, err := image.Decode(bytes.NewReader(largeBytes))
	if err != nil {
		t.Fatal(err)
	}
	gotLargeB64 := encodePreviewJPEGB64(largeImg, format, largeBytes)
	decoded, err := base64.StdEncoding.DecodeString(gotLargeB64)
	if err != nil {
		t.Fatalf("decode resized preview: %v", err)
	}
	resizedImg, _, err := image.Decode(bytes.NewReader(decoded))
	if err != nil {
		t.Fatalf("decode resized jpeg: %v", err)
	}
	if resizedImg.Bounds().Dx() != 640 || resizedImg.Bounds().Dy() != 360 {
		t.Fatalf("expected 640x360 resized preview, got %dx%d", resizedImg.Bounds().Dx(), resizedImg.Bounds().Dy())
	}
}
