// File: web/js/app.js
// Module: Frontend controller for LightDetect Go Modern Soft UI (WebSocket, Sandbox, Settings).
// Inputs: /ws WebSocket telemetry/previews, /api/ui/* REST, and POST /api/v1/detect sandbox.
// Outputs: Live DOM updates, interactive canvas overlays, and zero-config hot-swap requests.
// Dependencies: ./overlay.js (renderDetectionOverlay), Browser Fetch & WebSocket APIs.

import { renderDetectionOverlay } from './overlay.js';

const els = {
  modelPill: document.getElementById('pill-model'),
  wsPill: document.getElementById('pill-ws'),
  ramPill: document.getElementById('pill-ram'),
  cpuPill: document.getElementById('pill-cpu'),
  tempPill: document.getElementById('pill-temp'),
  kpiLatency: document.getElementById('kpi-latency'),
  kpiDetections: document.getElementById('kpi-detections'),
  kpiStreams: document.getElementById('kpi-streams'),
  kpiModel: document.getElementById('kpi-model'),
  kpiModelPath: document.getElementById('kpi-model-path'),
  liveStreamSelect: document.getElementById('live-stream-select'),
  liveTilePill: document.getElementById('live-tile-pill'),
  livePlaceholder: document.getElementById('live-placeholder'),
  liveCanvas: document.getElementById('live-canvas'),
  sandboxDropzone: document.getElementById('sandbox-dropzone'),
  sandboxFile: document.getElementById('sb-file'),
  sandboxRun: document.getElementById('sb-run'),
  sandboxTiles: document.getElementById('sb-tiles'),
  sandboxMinPx: document.getElementById('sb-minpx'),
  sandboxConf: document.getElementById('sb-conf'),
  sandboxConfVal: document.getElementById('sb-conf-val'),
  sandboxStatus: document.getElementById('sandbox-status'),
  sandboxPlaceholder: document.getElementById('sandbox-placeholder'),
  sandboxCanvas: document.getElementById('sandbox-canvas'),
  logFilter: document.getElementById('log-stream-filter'),
  logTbody: document.getElementById('log-tbody'),
  openSettingsBtn: document.getElementById('btn-open-settings'),
  settingsDialog: document.getElementById('settings-dialog'),
  settingsForm: document.getElementById('settings-form'),
  settingsStatus: document.getElementById('settings-status'),
  inputModel: document.getElementById('cfg-model'),
  inputConf: document.getElementById('cfg-conf'),
  inputClasses: document.getElementById('cfg-classes'),
  inputTiles: document.getElementById('cfg-tiles'),
  inputMinPx: document.getElementById('cfg-min-px'),
};

const state = {
  liveFrames: new Map(),
  recentLogs: [],
  sandboxFile: null,
  wsRetryMs: 2000,
};

function installClosedByFallback(dialog) {
  if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;
  const outside = (e) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  let pressedOutside = false;
  dialog.addEventListener('pointerdown', (e) => { pressedOutside = outside(e); });
  dialog.addEventListener('pointerup', (e) => {
    if (pressedOutside && outside(e)) dialog.close();
  });
}

function renderTelemetry(tele, stats, activeModel, models = [], modelMeta = null) {
  const modelLabel = (modelMeta && modelMeta.family) || activeModel || 'yolo26n';
  els.modelPill.textContent = `ONNX • ${modelLabel}`;

  const procRam = tele.process_ram_mb ?? 0;
  const totalRam = tele.system_ram_total_mb || 2048;
  els.ramPill.textContent = `RAM: ${procRam}/${totalRam} MB`;
  els.cpuPill.textContent = `CPU: ${(tele.cpu_percent ?? 0).toFixed(1)}%`;
  els.tempPill.textContent = tele.soc_temp_c > 0 ? `SoC: ${tele.soc_temp_c.toFixed(1)}°C` : 'SoC: N/A';

  let totalDet = 0;
  let weightedLat = 0;
  let totalReq = 0;
  const streamList = Array.isArray(stats) ? stats : [];
  for (const s of streamList) {
    totalDet += s.total_detections || 0;
    totalReq += s.total_requests || 0;
    weightedLat += (s.avg_latency_ms || 0) * (s.total_requests || 0);
  }
  const avgLat = totalReq > 0 ? (weightedLat / totalReq).toFixed(1) : '0.0';

  els.kpiLatency.textContent = `${avgLat} ms`;
  els.kpiDetections.textContent = `${totalDet.toLocaleString('id-ID')} objek`;
  els.kpiStreams.textContent = `${streamList.length} stream NVR`;
  els.kpiModel.textContent = modelLabel;

  if (modelMeta && modelMeta.model_path) {
    els.kpiModelPath.textContent = `${modelMeta.model_path} (${modelMeta.input_width}x${modelMeta.input_height})`;
  } else {
    const activeEntry = models.find((m) => m.active);
    els.kpiModelPath.textContent = activeEntry ? activeEntry.path : `${models.length} file .onnx di models/`;
  }

  syncStreamSelectors(streamList.map((s) => s.stream_name));
}

function syncStreamSelectors(streamNames) {
  const known = new Set(streamNames);
  for (const k of state.liveFrames.keys()) known.add(k);

  for (const sel of [els.liveStreamSelect, els.logFilter]) {
    if (!sel) continue;
    const existing = new Set(Array.from(sel.options).map((o) => o.value));
    for (const name of Array.from(known).sort()) {
      if (!existing.has(name)) {
        const opt = document.createElement('option');
        opt.value = name;
        opt.textContent = name;
        sel.appendChild(opt);
      }
    }
  }
}

function renderLogsTable() {
  const filter = els.logFilter ? els.logFilter.value : 'all';
  const rows = state.recentLogs.filter((r) => filter === 'all' || r.stream === filter);
  els.logTbody.textContent = '';

  if (rows.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.textContent = 'Belum ada request deteksi masuk pada filter ini.';
    tr.appendChild(td);
    els.logTbody.appendChild(tr);
    return;
  }

  for (const entry of rows) {
    const tr = document.createElement('tr');

    const th = document.createElement('th');
    th.scope = 'row';
    th.className = 'mono';
    th.textContent = entry.timestamp || '--:--:--';
    tr.appendChild(th);

    const cells = [
      entry.stream || 'default',
      entry.detection_count > 0 ? `${entry.detection_count}: ${entry.top_labels}` : '0 objek',
      entry.tile_label || 'Full',
      `${(entry.inference_time_ms ?? 0).toFixed(1)} ms`,
      entry.model || '-',
    ];
    cells.forEach((txt, idx) => {
      const td = document.createElement('td');
      if (idx === 2 || idx === 3) td.className = 'mono';
      td.textContent = txt;
      tr.appendChild(td);
    });

    els.logTbody.appendChild(tr);
  }
}

function renderLiveFeed(streamName) {
  let evt = null;
  if (streamName && streamName !== 'all' && state.liveFrames.has(streamName)) {
    evt = state.liveFrames.get(streamName);
  } else if (state.liveFrames.size > 0) {
    const entries = Array.from(state.liveFrames.values());
    evt = entries[entries.length - 1];
  }
  if (!evt || !evt.preview_jpeg_b64) return;

  const ti = evt.tile_info || {};
  els.liveTilePill.textContent = ti.enabled
    ? `${evt.stream} • Tile ${ti.active_tile_index}/${ti.total_tiles}`
    : `${evt.stream} • Full`;

  const img = new Image();
  img.onload = () => {
    els.livePlaceholder.classList.add('hidden');
    els.liveCanvas.classList.remove('hidden');
    renderDetectionOverlay(els.liveCanvas, img, evt.detections || [], ti);
  };
  img.src = `data:image/jpeg;base64,${evt.preview_jpeg_b64}`;
}

function populateSettingsForm(settings, models) {
  if (!settings) return;
  if (Array.isArray(models) && models.length > 0) {
    const existing = new Set(Array.from(els.inputModel.options).map((o) => o.value));
    for (const m of models) {
      if (!existing.has(m.name)) {
        const opt = document.createElement('option');
        opt.value = m.name;
        opt.textContent = `${m.name} (${m.family})`;
        els.inputModel.appendChild(opt);
      }
    }
  }
  els.inputModel.value = settings.active_model || 'yolo26n';
  els.inputConf.value = settings.confidence_threshold ?? 0.35;
  els.inputClasses.value = settings.filter_classes ?? '';
  els.inputTiles.value = settings.default_tiles ?? 1;
  els.inputMinPx.value = settings.min_object_px ?? 60;
}

async function fetchUIState(syncForm = false) {
  try {
    const res = await fetch('/api/ui/state', { headers: { Accept: 'application/json' } });
    if (!res.ok) return;
    const data = await res.json();
    renderTelemetry(data.telemetry || {}, data.stats || [], data.settings?.active_model, data.models || [], data.model_meta || null);
    if (Array.isArray(data.recent_logs)) {
      state.recentLogs = data.recent_logs;
      renderLogsTable();
    }
    if (syncForm) populateSettingsForm(data.settings, data.models);
  } catch (err) {
    console.warn('Gagal memuat status UI:', err);
  }
}

async function saveSettings(event) {
  event.preventDefault();
  const payload = {
    active_model: els.inputModel.value,
    confidence_threshold: parseFloat(els.inputConf.value) || 0.35,
    filter_classes: els.inputClasses.value.trim(),
    default_tiles: parseInt(els.inputTiles.value, 10) || 1,
    min_object_px: parseInt(els.inputMinPx.value, 10) || 60,
  };

  els.settingsStatus.textContent = 'Menyimpan & hot-swap model...';
  try {
    const res = await fetch('/api/ui/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    els.settingsStatus.textContent = body.warning || 'Tersimpan ke SQLite WAL & model aktif diperbarui.';
    await fetchUIState(false);
  } catch (err) {
    els.settingsStatus.textContent = `Gagal menyimpan: ${err.message}`;
  }
}

async function runSandboxDetect() {
  const file = state.sandboxFile || (els.sandboxFile.files && els.sandboxFile.files[0]);
  if (!file) {
    els.sandboxStatus.textContent = 'Pilih gambar dulu';
    return;
  }

  const tiles = parseInt(els.sandboxTiles.value, 10) || 1;
  const minPx = parseInt(els.sandboxMinPx.value, 10) || 60;
  const conf = parseFloat(els.sandboxConf.value) || 0.35;

  els.sandboxRun.disabled = true;
  els.sandboxStatus.textContent = 'Memproses...';

  try {
    const form = new FormData();
    form.append('file', file);
    const qs = new URLSearchParams({
      stream: 'sandbox',
      tiles: String(tiles),
      min_object_px: String(minPx),
      confidence_threshold: String(conf),
    });
    const res = await fetch(`/api/v1/detect?${qs.toString()}`, { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok || !data.success) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }

    els.sandboxStatus.textContent = `${data.detections.length} objek • ${data.inference_time_ms.toFixed(1)} ms • ${data.model}`;
    const imgURL = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      els.sandboxPlaceholder.classList.add('hidden');
      els.sandboxCanvas.classList.remove('hidden');
      renderDetectionOverlay(els.sandboxCanvas, img, data.detections || [], data.tile_info || null);
      URL.revokeObjectURL(imgURL);
    };
    img.src = imgURL;
    await fetchUIState(false);
  } catch (err) {
    els.sandboxStatus.textContent = `Error: ${err.message}`;
  } finally {
    els.sandboxRun.disabled = false;
  }
}

function connectWebSocket() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws`);

  ws.addEventListener('open', () => {
    state.wsRetryMs = 2000;
    els.wsPill.textContent = 'WS: Live';
    els.wsPill.className = 'pill pill-online';
  });

  ws.addEventListener('message', (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'telemetry') {
        renderTelemetry(msg.telemetry || {}, msg.stats || [], msg.active_model);
        if (Array.isArray(msg.recent_logs)) {
          state.recentLogs = msg.recent_logs;
          renderLogsTable();
        }
      } else if (msg.type === 'detection') {
        state.liveFrames.set(msg.stream || 'default', msg);
        syncStreamSelectors([msg.stream || 'default']);
        renderLiveFeed(els.liveStreamSelect.value);
      }
    } catch (err) {
      console.warn('WS parse error:', err);
    }
  });

  ws.addEventListener('close', () => {
    els.wsPill.textContent = 'WS: Reconnecting';
    els.wsPill.className = 'pill pill-warn';
    setTimeout(connectWebSocket, state.wsRetryMs);
    state.wsRetryMs = Math.min(state.wsRetryMs * 1.5, 10000);
  });
}

function init() {
  installClosedByFallback(els.settingsDialog);

  els.openSettingsBtn?.addEventListener('click', async () => {
    els.settingsStatus.textContent = '';
    await fetchUIState(true);
    els.settingsDialog.showModal();
  });

  els.settingsDialog?.addEventListener('close', () => {
    els.settingsDialog.returnValue = '';
  });

  els.settingsForm?.addEventListener('submit', saveSettings);
  els.liveStreamSelect?.addEventListener('change', () => renderLiveFeed(els.liveStreamSelect.value));
  els.logFilter?.addEventListener('change', renderLogsTable);

  els.sandboxConf?.addEventListener('input', () => {
    els.sandboxConfVal.textContent = parseFloat(els.sandboxConf.value).toFixed(2);
  });

  els.sandboxFile?.addEventListener('change', () => {
    state.sandboxFile = els.sandboxFile.files[0] || null;
  });

  els.sandboxDropzone?.addEventListener('dragover', (e) => {
    e.preventDefault();
    els.sandboxDropzone.classList.add('is-dragover');
  });
  els.sandboxDropzone?.addEventListener('dragleave', () => {
    els.sandboxDropzone.classList.remove('is-dragover');
  });
  els.sandboxDropzone?.addEventListener('drop', (e) => {
    e.preventDefault();
    els.sandboxDropzone.classList.remove('is-dragover');
    if (e.dataTransfer?.files?.length) {
      state.sandboxFile = e.dataTransfer.files[0];
      els.sandboxStatus.textContent = state.sandboxFile.name;
    }
  });

  els.sandboxRun?.addEventListener('click', runSandboxDetect);

  fetchUIState(true);
  connectWebSocket();
}

init();
