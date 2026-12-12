// File: internal/server/hub.go
// Module: server — Non-blocking WebSocket broadcaster (/ws) for STB telemetry & live previews.
// Inputs: 2s telemetry ticks and DetectionEvent broadcasts from HandleDetect.
// Outputs: JSON WebSocket frames pushed to connected UI clients using drop-if-full channels.
// Dependencies: github.com/coder/websocket, light-object-detect-go/internal/inference, store.

package server

import (
	"context"
	"encoding/json"
	"log/slog"
	"net/http"
	"sync"
	"time"

	"github.com/coder/websocket"

	"light-object-detect-go/internal/inference"
	"light-object-detect-go/internal/store"
)

const (
	wsSendBuffer     = 16
	wsMaxCachedFeeds = 16
)

// DetectionEvent carries a live detection preview and tile state to WebSocket UI clients.
type DetectionEvent struct {
	Type            string                `json:"type"`
	Timestamp       string                `json:"timestamp"`
	Stream          string                `json:"stream"`
	Model           string                `json:"model"`
	InferenceTimeMs float64               `json:"inference_time_ms"`
	ImageWidth      int                   `json:"image_width"`
	ImageHeight     int                   `json:"image_height"`
	TileInfo        TileInfo              `json:"tile_info"`
	Detections      []inference.Detection `json:"detections"`
	PreviewJPEGB64  string                `json:"preview_jpeg_b64,omitempty"`
}

type wsClient struct {
	send chan []byte
}

// Hub manages WebSocket clients and broadcasts telemetry & detection events without blocking.
type Hub struct {
	mu      sync.RWMutex
	clients map[*wsClient]struct{}
	latest  map[string][]byte
}

// NewHub initializes a non-blocking WebSocket hub.
func NewHub() *Hub {
	return &Hub{
		clients: make(map[*wsClient]struct{}),
		latest:  make(map[string][]byte),
	}
}

// ClientCount returns the number of currently connected WebSocket UI clients.
func (h *Hub) ClientCount() int {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return len(h.clients)
}

// HasClients reports whether at least one browser is listening for live previews.
func (h *Hub) HasClients() bool {
	return h.ClientCount() > 0
}

// BroadcastDetection serializes evt and pushes it non-blockingly to all connected clients.
func (h *Hub) BroadcastDetection(evt DetectionEvent) {
	evt.Type = "detection"
	data, err := json.Marshal(evt)
	if err != nil {
		return
	}

	h.mu.Lock()
	if _, exists := h.latest[evt.Stream]; exists || len(h.latest) < wsMaxCachedFeeds {
		h.latest[evt.Stream] = data
	}
	h.mu.Unlock()

	h.broadcastRaw(data)
}

// BroadcastTelemetry pushes a host telemetry + stream stats snapshot to all connected clients.
func (h *Hub) BroadcastTelemetry(repo *store.Repository, tele *TelemetryReader) {
	if !h.HasClients() || repo == nil || tele == nil {
		return
	}
	payload := map[string]any{
		"type":         "telemetry",
		"telemetry":    tele.Snapshot(),
		"stats":        repo.GetStatsSnapshot(),
		"active_model": repo.GetSettings().ActiveModel,
		"recent_logs":  tele.RecentLogs(20),
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return
	}
	h.broadcastRaw(data)
}

// StartTelemetryLoop broadcasts STB telemetry every interval until ctx is cancelled.
func (h *Hub) StartTelemetryLoop(ctx context.Context, interval time.Duration, repo *store.Repository, tele *TelemetryReader) {
	if interval <= 0 {
		interval = 2 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			h.BroadcastTelemetry(repo, tele)
		}
	}
}

// HandleWS upgrades HTTP requests to WebSocket (/ws) and streams updates until disconnect.
func (h *Hub) HandleWS(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{
		InsecureSkipVerify: true,
	})
	if err != nil {
		slog.Warn("ws: accept failed", "err", err)
		return
	}

	client := &wsClient{send: make(chan []byte, wsSendBuffer)}
	h.addClient(client)
	defer func() {
		h.removeClient(client)
		_ = conn.Close(websocket.StatusNormalClosure, "")
	}()

	// Send latest cached detection events per stream immediately on connect.
	h.mu.RLock()
	for _, cached := range h.latest {
		select {
		case client.send <- cached:
		default:
		}
	}
	h.mu.RUnlock()

	readCtx := conn.CloseRead(r.Context())
	for {
		select {
		case <-readCtx.Done():
			return
		case msg, ok := <-client.send:
			if !ok {
				return
			}
			writeCtx, cancel := context.WithTimeout(readCtx, 5*time.Second)
			err := conn.Write(writeCtx, websocket.MessageText, msg)
			cancel()
			if err != nil {
				return
			}
		}
	}
}

func (h *Hub) addClient(c *wsClient) {
	h.mu.Lock()
	h.clients[c] = struct{}{}
	h.mu.Unlock()
}

func (h *Hub) removeClient(c *wsClient) {
	h.mu.Lock()
	delete(h.clients, c)
	close(c.send)
	h.mu.Unlock()
}

func (h *Hub) broadcastRaw(data []byte) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	for c := range h.clients {
		// Drop-if-full prevents slow browser tabs from stalling detection or growing RAM.
		select {
		case c.send <- data:
		default:
		}
	}
}
