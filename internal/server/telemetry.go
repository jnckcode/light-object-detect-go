// File: internal/server/telemetry.go
// Module: server — Host telemetry (/proc, /sys) and bounded in-memory detection log ring buffer.
// Inputs: Linux /proc and /sys nodes (safe Windows fallback) and per-request detection metadata.
// Outputs: TelemetrySnapshot and recent DetectionLogEntry slice for UI/API state.
// Dependencies: stdlib only (no external sysinfo packages or internal deps).

package server

import (
	"bufio"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// TelemetrySnapshot captures lightweight runtime and host metrics for UI and health checks.
type TelemetrySnapshot struct {
	ProcessRAMMB     float64 `json:"process_ram_mb"`
	SystemRAMUsedMB  int64   `json:"system_ram_used_mb"`
	SystemRAMTotalMB int64   `json:"system_ram_total_mb"`
	CPUPercent       float64 `json:"cpu_percent"`
	SoCTempC         float64 `json:"soc_temp_c"`
	NumGoroutines    int     `json:"num_goroutines"`
	UptimeSec        int64   `json:"uptime_sec"`
}

// DetectionLogEntry records one recent POST /api/v1/detect call for the UI activity table.
type DetectionLogEntry struct {
	Timestamp       string  `json:"timestamp"`
	Stream          string  `json:"stream"`
	Model           string  `json:"model"`
	DetectionCount  int     `json:"detection_count"`
	TopLabels       string  `json:"top_labels"`
	TileLabel       string  `json:"tile_label"`
	InferenceTimeMs float64 `json:"inference_time_ms"`
}

// TelemetryReader samples host metrics and keeps a bounded ring buffer of recent logs.
type TelemetryReader struct {
	startedAt time.Time
	mu        sync.Mutex
	prevTotal uint64
	prevIdle  uint64
	logs      []DetectionLogEntry
	maxLogs   int
}

// NewTelemetryReader creates a telemetry sampler anchored at the current time.
func NewTelemetryReader() *TelemetryReader {
	return &TelemetryReader{
		startedAt: time.Now(),
		maxLogs:   50,
		logs:      make([]DetectionLogEntry, 0, 50),
	}
}

// UptimeSec returns whole seconds elapsed since server startup.
func (t *TelemetryReader) UptimeSec() int64 {
	return int64(time.Since(t.startedAt).Seconds())
}

// RecordLog appends a detection summary into the bounded in-memory ring buffer.
func (t *TelemetryReader) RecordLog(entry DetectionLogEntry) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.logs) >= t.maxLogs {
		copy(t.logs, t.logs[1:])
		t.logs[len(t.logs)-1] = entry
		return
	}
	t.logs = append(t.logs, entry)
}

// RecentLogs returns recent detection entries ordered newest-first.
func (t *TelemetryReader) RecentLogs(limit int) []DetectionLogEntry {
	t.mu.Lock()
	defer t.mu.Unlock()
	n := len(t.logs)
	if n == 0 {
		return []DetectionLogEntry{}
	}
	if limit <= 0 || limit > n {
		limit = n
	}
	out := make([]DetectionLogEntry, 0, limit)
	for i := n - 1; i >= n-limit; i-- {
		out = append(out, t.logs[i])
	}
	return out
}

// Snapshot collects current runtime memory, host RAM, CPU load, and SoC temperature.
func (t *TelemetryReader) Snapshot() TelemetrySnapshot {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)

	procMB := float64(ms.Sys) / (1024 * 1024)
	if rssMB, ok := readProcRSSMB(); ok {
		procMB = rssMB
	}

	usedMB, totalMB := readSystemMemMB()
	cpuPct := t.readCPUPercent()
	tempC := readSoCTempC()

	return TelemetrySnapshot{
		ProcessRAMMB:     round1(procMB),
		SystemRAMUsedMB:  usedMB,
		SystemRAMTotalMB: totalMB,
		CPUPercent:       round1(cpuPct),
		SoCTempC:         round1(tempC),
		NumGoroutines:    runtime.NumGoroutine(),
		UptimeSec:        t.UptimeSec(),
	}
}

func readProcRSSMB() (float64, bool) {
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return 0, false
	}
	defer f.Close()

	var rssMB float64
	var found bool
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "VmRSS:") {
			fields := strings.Fields(line)
			if len(fields) >= 2 {
				if kb, err := strconv.ParseFloat(fields[1], 64); err == nil {
					rssMB = kb / 1024.0
					found = true
				}
			}
			break
		}
	}
	if err := sc.Err(); err != nil || !found {
		return 0, false
	}
	return rssMB, true
}

func readSystemMemMB() (int64, int64) {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0, 0
	}
	defer f.Close()

	var totalKB, availKB int64
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		switch {
		case strings.HasPrefix(line, "MemTotal:"):
			totalKB = parseMemInfoKB(line)
		case strings.HasPrefix(line, "MemAvailable:"):
			availKB = parseMemInfoKB(line)
		}
		if totalKB > 0 && availKB > 0 {
			break
		}
	}
	if err := sc.Err(); err != nil || totalKB <= 0 {
		return 0, 0
	}
	usedKB := totalKB - availKB
	if usedKB < 0 {
		usedKB = 0
	}
	return usedKB / 1024, totalKB / 1024
}

func parseMemInfoKB(line string) int64 {
	fields := strings.Fields(line)
	if len(fields) < 2 {
		return 0
	}
	v, err := strconv.ParseInt(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	return v
}

func (t *TelemetryReader) readCPUPercent() float64 {
	f, err := os.Open("/proc/stat")
	if err != nil {
		return 0
	}
	defer f.Close()

	sc := bufio.NewScanner(f)
	if !sc.Scan() {
		return 0
	}
	fields := strings.Fields(sc.Text())
	if len(fields) < 5 || fields[0] != "cpu" {
		return 0
	}

	var total, idle uint64
	for i := 1; i < len(fields); i++ {
		v, err := strconv.ParseUint(fields[i], 10, 64)
		if err != nil {
			continue
		}
		total += v
		if i == 4 || i == 5 {
			idle += v
		}
	}

	t.mu.Lock()
	defer t.mu.Unlock()

	if t.prevTotal == 0 || total <= t.prevTotal {
		t.prevTotal = total
		t.prevIdle = idle
		return 0
	}
	dTotal := total - t.prevTotal
	dIdle := idle - t.prevIdle
	t.prevTotal = total
	t.prevIdle = idle

	if dTotal == 0 {
		return 0
	}
	busy := float64(dTotal-dIdle) / float64(dTotal) * 100.0
	if busy < 0 {
		return 0
	}
	if busy > 100 {
		return 100
	}
	return busy
}

func readSoCTempC() float64 {
	data, err := os.ReadFile("/sys/class/thermal/thermal_zone0/temp")
	if err != nil {
		return 0
	}
	raw, err := strconv.ParseFloat(strings.TrimSpace(string(data)), 64)
	if err != nil {
		return 0
	}
	if raw > 1000 {
		return raw / 1000.0
	}
	return raw
}

func round1(v float64) float64 {
	return float64(int(v*10+0.5)) / 10.0
}
