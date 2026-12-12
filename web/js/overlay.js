// File: web/js/overlay.js
// Module: Responsive HTML5 Canvas renderer for bounding boxes, confidence pills, and tile grids.
// Inputs: <canvas> element, loaded Image/ImageBitmap, detections array, and tile_info metadata.
// Outputs: Painted frame with dashed tile grid overlay and labeled bounding boxes.
// Dependencies: None (pure browser Canvas 2D API).

export function renderDetectionOverlay(canvas, imgSource, detections = [], tileInfo = null) {
  if (!canvas || !imgSource) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = imgSource.naturalWidth || imgSource.width || 640;
  const h = imgSource.naturalHeight || imgSource.height || 360;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(imgSource, 0, 0, w, h);

  // Draw fixed-budget tile grid boxes when tiling is enabled.
  if (tileInfo && tileInfo.enabled && Array.isArray(tileInfo.grid_boxes)) {
    const selected = new Set(Array.isArray(tileInfo.selected_tiles) ? tileInfo.selected_tiles : []);
    const fontPx = Math.max(11, Math.round(w * 0.016));
    ctx.font = `600 ${fontPx}px ui-monospace, monospace`;

    tileInfo.grid_boxes.forEach((box, idx) => {
      const tileNumber = idx + 1;
      const isActive = selected.has(tileNumber) || tileInfo.active_tile_index === tileNumber;
      const gx = box[0] * w;
      const gy = box[1] * h;
      const gw = (box[2] - box[0]) * w;
      const gh = (box[3] - box[1]) * h;

      ctx.save();
      ctx.setLineDash(isActive ? [10, 5] : [5, 6]);
      ctx.lineWidth = isActive ? Math.max(2, w * 0.003) : Math.max(1, w * 0.0015);
      ctx.strokeStyle = isActive ? 'rgba(0, 85, 212, 0.92)' : 'rgba(15, 23, 42, 0.28)';
      ctx.strokeRect(gx, gy, gw, gh);

      if (isActive) {
        const tag = `T#${tileNumber}`;
        const tw = ctx.measureText(tag).width + 10;
        ctx.fillStyle = 'rgba(0, 85, 212, 0.88)';
        ctx.fillRect(gx + 4, gy + 4, tw, fontPx + 6);
        ctx.fillStyle = '#FFFFFF';
        ctx.fillText(tag, gx + 9, gy + fontPx + 4);
      }
      ctx.restore();
    });
  }

  // Draw detection bounding boxes using bbox_norm [x1, y1, x2, y2].
  const strokeW = Math.max(2, Math.round(w * 0.0035));
  const labelFontPx = Math.max(12, Math.round(w * 0.019));
  ctx.font = `700 ${labelFontPx}px system-ui, -apple-system, sans-serif`;

  for (const det of detections) {
    const norm = det.bbox_norm || [0, 0, 0, 0];
    const x1 = norm[0] * w;
    const y1 = norm[1] * h;
    const bw = (norm[2] - norm[0]) * w;
    const bh = (norm[3] - norm[1]) * h;
    if (bw <= 0 || bh <= 0) continue;

    const isAlert = det.class_name === 'person';
    const color = isAlert ? '#E60028' : '#0055D4';

    ctx.strokeStyle = color;
    ctx.lineWidth = strokeW;
    ctx.strokeRect(x1, y1, bw, bh);

    const pct = Math.round((det.confidence || 0) * 100);
    const label = `${det.class_name} ${pct}%`;
    const padX = 7;
    const boxH = labelFontPx + 8;
    const boxW = ctx.measureText(label).width + padX * 2;
    const labelY = y1 - boxH >= 0 ? y1 - boxH : y1;

    ctx.fillStyle = color;
    ctx.fillRect(x1, labelY, boxW, boxH);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, x1 + padX, labelY + labelFontPx + 2);
  }
}

