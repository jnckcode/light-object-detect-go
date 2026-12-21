// File: internal/server/detect_handler.go
// Module: server — lightNVR-compatible POST /api/v1/detect handler using RAM-only decode & tiling.
// Inputs: multipart/form-data (file + optional query/form params) and store cache defaults.
// Outputs: JSON DetectionResponse (pixel bbox + bbox_norm) and non-blocking WebSocket event.
// Dependencies: internal/inference, internal/tiler, internal/store, golang.org/x/image/draw.

package server

import (
	"bytes"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	_ "image/png"
	"io"
	"log/slog"
	"math"
	"mime/multipart"
	"net/http"
	"strconv"
	"strings"
	"time"

	xdraw "golang.org/x/image/draw"

	"light-object-detect-go/internal/inference"
	"light-object-detect-go/internal/store"
	"light-object-detect-go/internal/tiler"
)

const (
	maxDetectUploadBytes = 24 << 20
	tileDeadline         = 7 * time.Second
)

// Detector abstracts inference.Engine for clean unit testing without CGo ONNX runtime.
type Detector interface {
	Predict(img image.Image, confThreshold float64) ([]inference.Detection, error)
	InputDims() (int, int)
	Metadata() (inference.ModelMetadata, bool)
}

// TileInfo reports active tiled detection metadata in the JSON response and UI feed.
type TileInfo struct {
	Enabled         bool         `json:"enabled"`
	TotalTiles      int          `json:"total_tiles"`
	ActiveTileIndex int          `json:"active_tile_index"`
	SelectedTiles   []int        `json:"selected_tiles,omitempty"`
	GridBoxes       [][4]float64 `json:"grid_boxes,omitempty"`
}

// DetectResponse matches the opensensor/light-object-detect JSON contract for lightNVR.
type DetectResponse struct {
	Success         bool                  `json:"success"`
	Backend         string                `json:"backend"`
	Filename        string                `json:"filename"`
	Model           string                `json:"model"`
	Stream          string                `json:"stream"`
	ProcessTimeMs   int                   `json:"process_time_ms"`
	InferenceTimeMs float64               `json:"inference_time_ms"`
	ImageWidth      int                   `json:"image_width"`
	ImageHeight     int                   `json:"image_height"`
	TileInfo        TileInfo              `json:"tile_info"`
	Detections      []inference.Detection `json:"detections"`
}

// DetectHandler processes POST /api/v1/detect requests in memory with zero disk writes.
type DetectHandler struct {
	repo      *store.Repository
	detector  Detector
	scheduler *tiler.Scheduler
	hub       *Hub
	telemetry *TelemetryReader
}

// NewDetectHandler constructs a DetectHandler wired to store, detector, tiler, and WS hub.
func NewDetectHandler(repo *store.Repository, detector Detector, scheduler *tiler.Scheduler, hub *Hub, tele *TelemetryReader) *DetectHandler {
	if scheduler == nil {
		scheduler = tiler.NewScheduler(tiler.DefaultStreamTTL)
	}
	return &DetectHandler{
		repo:      repo,
		detector:  detector,
		scheduler: scheduler,
		hub:       hub,
		telemetry: tele,
	}
}

// HandleDetect parses lightNVR multipart uploads in RAM, schedules tiles, and returns detections.
func (h *DetectHandler) HandleDetect(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxDetectUploadBytes)
	mr, err := r.MultipartReader()
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"success": false,
			"error":   "expected multipart/form-data request",
		})
		return
	}

	imgBytes, filename, formVals, err := readMultipartInMemory(mr)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"success": false,
			"error":   err.Error(),
		})
		return
	}
	if len(imgBytes) == 0 {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"success": false,
			"error":   "missing image field 'file'",
		})
		return
	}

	params := resolveDetectParams(r, formVals, h.repo.GetSettings())
	if params.backend != "" && params.backend != "onnx" && params.backend != "tflite" {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"success": false,
			"error":   fmt.Sprintf("unsupported backend %q", params.backend),
		})
		return
	}

	img, imgFormat, err := image.Decode(bytes.NewReader(imgBytes))
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{
			"success": false,
			"error":   "invalid or unsupported image format (JPEG/PNG required)",
		})
		return
	}

	if h.detector == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{
			"success": false,
			"error":   "inference engine not initialized",
		})
		return
	}

	meta, loaded := h.detector.Metadata()
	if !loaded {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{
			"success": false,
			"error":   "no active ONNX model loaded in models/",
		})
		return
	}

	start := time.Now()
	detections, tileInfo, err := h.runInference(img, params)
	if err != nil {
		slog.Error("detect: inference failed", "stream", params.stream, "err", err)
		writeJSON(w, http.StatusInternalServerError, map[string]any{
			"success": false,
			"error":   "inference execution failed",
		})
		return
	}

	detections = filterByClasses(detections, params.filterClasses)
	detections = normalizeDetections(detections)

	elapsedMs := round1(float64(time.Since(start).Microseconds()) / 1000.0)
	modelName := meta.Family
	if modelName == "" || modelName == inference.FamilyUnknown {
		modelName = h.repo.GetSettings().ActiveModel
	}

	h.repo.RecordDetection(params.stream, modelName, len(detections), elapsedMs)
	if h.telemetry != nil {
		h.telemetry.RecordLog(DetectionLogEntry{
			Timestamp:       time.Now().Format("15:04:05"),
			Stream:          params.stream,
			Model:           modelName,
			DetectionCount:  len(detections),
			TopLabels:       summarizeLabels(detections),
			TileLabel:       formatTileLabel(tileInfo),
			InferenceTimeMs: elapsedMs,
		})
	}

	bounds := img.Bounds()
	resp := DetectResponse{
		Success:         true,
		Backend:         "onnx",
		Filename:        filename,
		Model:           modelName,
		Stream:          params.stream,
		ProcessTimeMs:   int(math.Round(elapsedMs)),
		InferenceTimeMs: elapsedMs,
		ImageWidth:      bounds.Dx(),
		ImageHeight:     bounds.Dy(),
		TileInfo:        tileInfo,
		Detections:      detections,
	}

	if h.hub != nil && h.hub.HasClients() {
		preview := encodePreviewJPEGB64(img, imgFormat, imgBytes)
		h.hub.BroadcastDetection(DetectionEvent{
			Timestamp:       time.Now().UTC().Format(time.RFC3339),
			Stream:          params.stream,
			Model:           modelName,
			InferenceTimeMs: elapsedMs,
			ImageWidth:      bounds.Dx(),
			ImageHeight:     bounds.Dy(),
			TileInfo:        tileInfo,
			Detections:      detections,
			PreviewJPEGB64:  preview,
		})
	}

	writeJSON(w, http.StatusOK, resp)
}

func (h *DetectHandler) runInference(img image.Image, p detectParams) ([]inference.Detection, TileInfo, error) {
	frameW := img.Bounds().Dx()
	frameH := img.Bounds().Dy()

	if p.tiles <= 1 {
		dets, err := h.detector.Predict(img, p.confThreshold)
		if err != nil {
			return nil, TileInfo{}, err
		}
		return dets, TileInfo{
			Enabled:         false,
			TotalTiles:      1,
			ActiveTileIndex: 0,
			SelectedTiles:   []int{0},
		}, nil
	}

	modelW, modelH := h.detector.InputDims()
	plan, overflow := tiler.PlanTiles(frameW, frameH, modelW, modelH, p.minObjectPx, p.tileOverlap)
	if overflow {
		slog.Warn("detect: tile grid capped at max tiles", "stream", p.stream, "min_object_px", p.minObjectPx)
	}

	now := time.Now()
	selected := h.scheduler.NextTiles(p.stream, plan, p.tiles, p.tilePeriod, now)

	collected := make([]tiler.TileDetection, 0, len(selected)*4)
	ran := 0
	for _, tile := range selected {
		if ran > 0 && time.Since(now) >= tileDeadline {
			slog.Warn("detect: tile deadline reached", "stream", p.stream, "ran", ran, "budget", len(selected))
			break
		}
		crop := tiler.CropTile(img, tile)
		dets, err := h.detector.Predict(crop, p.confThreshold)
		if err != nil {
			return nil, TileInfo{}, err
		}
		ran++
		remapped := tiler.RemapBoxes(dets, tile, frameW, frameH)
		collected = append(collected, remapped...)
	}

	merged := tiler.MergeTileDetections(collected, p.iouThreshold)

	activeIdx := 0
	selIndices := make([]int, len(selected))
	for i, t := range selected {
		selIndices[i] = t.Index
	}
	if len(selected) > 1 {
		activeIdx = selected[1].Index
	}

	gridBoxes := make([][4]float64, 0, len(plan))
	for _, t := range plan {
		if t.FullFrame {
			continue
		}
		gridBoxes = append(gridBoxes, [4]float64{
			round1(float64(t.Rect.Min.X)/float64(frameW)*1000) / 1000,
			round1(float64(t.Rect.Min.Y)/float64(frameH)*1000) / 1000,
			round1(float64(t.Rect.Max.X)/float64(frameW)*1000) / 1000,
			round1(float64(t.Rect.Max.Y)/float64(frameH)*1000) / 1000,
		})
	}

	return merged, TileInfo{
		Enabled:         len(plan) > 1,
		TotalTiles:      len(plan),
		ActiveTileIndex: activeIdx,
		SelectedTiles:   selIndices,
		GridBoxes:       gridBoxes,
	}, nil
}

type detectParams struct {
	stream        string
	backend       string
	confThreshold float64
	iouThreshold  float64
	filterClasses map[string]struct{}
	tiles         int
	minObjectPx   int
	tilePeriod    float64
	tileOverlap   float64
}

func resolveDetectParams(r *http.Request, formVals map[string]string, def store.ServerSettings) detectParams {
	q := r.URL.Query()
	getParam := func(key string) string {
		if v := strings.TrimSpace(q.Get(key)); v != "" {
			return v
		}
		return strings.TrimSpace(formVals[key])
	}

	p := detectParams{
		stream:        "default",
		backend:       "onnx",
		confThreshold: def.ConfidenceThreshold,
		iouThreshold:  def.IOUThreshold,
		tiles:         def.DefaultTiles,
		minObjectPx:   def.MinObjectPx,
		tilePeriod:    def.TilePeriod,
		tileOverlap:   def.TileOverlap,
	}

	if v := getParam("stream"); v != "" {
		p.stream = v
	}
	if v := getParam("backend"); v != "" {
		p.backend = strings.ToLower(v)
	}
	if v := getParam("confidence_threshold"); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0.01 && f <= 1.0 {
			p.confThreshold = f
		}
	}
	if v := getParam("tiles"); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			if n < 1 {
				n = 1
			} else if n > tiler.MaxTiles {
				n = tiler.MaxTiles
			}
			p.tiles = n
		}
	}
	if v := getParam("min_object_px"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			p.minObjectPx = n
		}
	}
	if v := getParam("tile_period"); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f > 0 {
			p.tilePeriod = f
		}
	}
	if v := getParam("tile_overlap"); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil && f >= 0 && f < 1 {
			p.tileOverlap = f
		}
	}

	fcRaw := getParam("filter_classes")
	if fcRaw == "" && !q.Has("filter_classes") {
		fcRaw = def.FilterClasses
	}
	if fcRaw != "" {
		p.filterClasses = make(map[string]struct{})
		for _, tok := range strings.Split(fcRaw, ",") {
			if clean := strings.ToLower(strings.TrimSpace(tok)); clean != "" {
				p.filterClasses[clean] = struct{}{}
			}
		}
	}

	return p
}

func readMultipartInMemory(mr *multipart.Reader) ([]byte, string, map[string]string, error) {
	formVals := make(map[string]string)
	var fileBytes []byte
	filename := "frame.jpg"

	for {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, "", nil, errors.New("malformed multipart payload")
		}

		name := part.FormName()
		if name == "file" {
			if fn := strings.TrimSpace(part.FileName()); fn != "" {
				filename = fn
			}
			data, readErr := io.ReadAll(io.LimitReader(part, maxDetectUploadBytes))
			_ = part.Close()
			if readErr != nil {
				return nil, "", nil, errors.New("failed reading uploaded image")
			}
			fileBytes = data
			continue
		}

		// Read small scalar form fields; unknown fields are safely stored or ignored.
		valBytes, readErr := io.ReadAll(io.LimitReader(part, 4096))
		_ = part.Close()
		if readErr == nil && name != "" {
			formVals[name] = string(valBytes)
		}
	}

	return fileBytes, filename, formVals, nil
}

func normalizeDetections(dets []inference.Detection) []inference.Detection {
	if len(dets) == 0 {
		return []inference.Detection{}
	}
	out := make([]inference.Detection, len(dets))
	for i, d := range dets {
		if d.Label == "" {
			d.Label = d.ClassName
		}
		if d.ClassName == "" {
			d.ClassName = d.Label
		}
		if d.BoundingBox == (inference.BoundingBox{}) && d.BBoxNorm != ([4]float64{}) {
			d.BoundingBox = inference.BoundingBox{
				XMin: d.BBoxNorm[0],
				YMin: d.BBoxNorm[1],
				XMax: d.BBoxNorm[2],
				YMax: d.BBoxNorm[3],
			}
		}
		out[i] = d
	}
	return out
}

func filterByClasses(dets []inference.Detection, allowed map[string]struct{}) []inference.Detection {
	if len(allowed) == 0 {
		return dets
	}
	out := make([]inference.Detection, 0, len(dets))
	for _, d := range dets {
		if _, ok := allowed[strings.ToLower(d.ClassName)]; ok {
			out = append(out, d)
		}
	}
	return out
}

func summarizeLabels(dets []inference.Detection) string {
	if len(dets) == 0 {
		return "-"
	}
	limit := len(dets)
	if limit > 3 {
		limit = 3
	}
	parts := make([]string, limit)
	for i := 0; i < limit; i++ {
		parts[i] = fmt.Sprintf("%s (%.0f%%)", dets[i].ClassName, dets[i].Confidence*100)
	}
	return strings.Join(parts, ", ")
}

func formatTileLabel(ti TileInfo) string {
	if !ti.Enabled {
		return "Full"
	}
	return fmt.Sprintf("Tile %d/%d", ti.ActiveTileIndex, ti.TotalTiles)
}

func encodePreviewJPEGB64(src image.Image, imgFormat string, rawBytes []byte) string {
	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	if w <= 0 || h <= 0 {
		return ""
	}
	const maxPreviewW = 640
	// Reuse incoming sub-stream JPEG bytes directly when already within preview width.
	if strings.EqualFold(imgFormat, "jpeg") && w <= maxPreviewW && len(rawBytes) > 0 {
		return base64.StdEncoding.EncodeToString(rawBytes)
	}
	target := src
	if w > maxPreviewW {
		nh := h * maxPreviewW / w
		if nh < 1 {
			nh = 1
		}
		dst := image.NewRGBA(image.Rect(0, 0, maxPreviewW, nh))
		xdraw.ApproxBiLinear.Scale(dst, dst.Bounds(), src, bounds, xdraw.Over, nil)
		target = dst
	}
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, target, &jpeg.Options{Quality: 65}); err != nil {
		return ""
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes())
}
