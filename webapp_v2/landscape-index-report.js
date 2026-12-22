/* A self-contained, print-size PNG export for the Landscape Index.
 * Load after site.js. No service calls or third-party libraries are required.
 * See the public API at the bottom of this file.
 */
(() => {
  'use strict';

  const WIDTH = 3508;
  const HEIGHT = 2480; // A4 landscape at 300 pixels per inch.
  const MARGIN = 90;
  const CONTENT = WIDTH - 2 * MARGIN;
  const C = {
    paper: '#f7f6f2', white: '#ffffff', ink: '#171b1c', muted: '#596164',
    faint: '#e4e4df', panel: '#eeefeb', gold: '#c58c26', blue: '#3588b3',
    red: '#dc6954', dark: '#263034'
  };

  const finite = value => value !== null && value !== undefined && value !== '' &&
    Number.isFinite(Number(value));
  const count = value => finite(value) ? Math.round(Number(value)).toLocaleString('en-CH') : '—';
  const str = value => value === null || value === undefined ? '' : String(value);
  const array = value => Array.isArray(value) ? value : [];
  const trim = value => str(value).replace(/\s+/g, ' ').trim();

  function sourceUrl(input) {
    if (typeof input === 'string') return input;
    return input && typeof input === 'object' ? input.currentSrc || input.src || input.url || '' : '';
  }

  // A loaded cross-origin image without CORS would poison the finished PNG.
  // Check every drawable on a scratch canvas before it reaches the report.
  function canvasSafe(drawable) {
    try {
      const scratch = document.createElement('canvas');
      scratch.width = scratch.height = 1;
      const context = scratch.getContext('2d', { willReadFrequently: true });
      context.drawImage(drawable, 0, 0, 1, 1);
      context.getImageData(0, 0, 1, 1);
      return true;
    } catch (_) { return false; }
  }

  function loadImage(input) {
    if (!input) return Promise.resolve(null);
    if (typeof input === 'object' && typeof input.getContext === 'function') {
      return Promise.resolve(input.width && input.height && canvasSafe(input) ? input : null);
    }
    const url = sourceUrl(input);
    if (!url) return Promise.resolve(null);
    return new Promise(resolve => {
      const image = new Image();
      let settled = false;
      const done = value => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        resolve(value);
      };
      const timeout = setTimeout(() => done(null), 8000);
      image.crossOrigin = 'anonymous';
      image.onload = () => done(image.naturalWidth && image.naturalHeight && canvasSafe(image) ? image : null);
      image.onerror = () => done(null);
      image.src = url;
    });
  }

  function font(ctx, size, weight = 400) {
    ctx.font = `${weight} ${size}px Arial, Helvetica, sans-serif`;
  }

  function line(ctx, value, x, y, maxWidth, size = 29, weight = 400, color = C.ink) {
    ctx.fillStyle = color;
    font(ctx, size, weight);
    const input = trim(value);
    if (!input) return;
    let output = input;
    if (maxWidth && ctx.measureText(output).width > maxWidth) {
      let lo = 0, hi = output.length;
      while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        if (ctx.measureText(output.slice(0, mid) + '…').width <= maxWidth) lo = mid;
        else hi = mid - 1;
      }
      output = output.slice(0, lo).trimEnd() + '…';
    }
    ctx.fillText(output, x, y);
  }

  function paragraph(ctx, value, x, y, width, size = 27, step = 35, maxLines = 3, color = C.muted) {
    const words = trim(value).split(' ').filter(Boolean);
    if (!words.length) return 0;
    font(ctx, size);
    const lines = [];
    let current = '';
    for (const word of words) {
      const next = current ? `${current} ${word}` : word;
      if (current && ctx.measureText(next).width > width) {
        lines.push(current);
        current = word;
      } else current = next;
    }
    if (current) lines.push(current);
    const visible = lines.slice(0, maxLines);
    if (lines.length > maxLines) visible[maxLines - 1] += '…';
    visible.forEach((item, index) => line(ctx, item, x, y + index * step, width, size, 400, color));
    return visible.length;
  }

  function rect(ctx, x, y, width, height, fill = C.white, stroke = C.faint) {
    ctx.fillStyle = fill;
    ctx.fillRect(x, y, width, height);
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, width - 2, height - 2);
    }
  }

  function separator(ctx, x, y, width) {
    ctx.fillStyle = C.faint;
    ctx.fillRect(x, y, width, 2);
  }

  function section(ctx, y, label, detail) {
    line(ctx, label.toUpperCase(), MARGIN, y, CONTENT * .67, 29, 700, C.dark);
    if (detail) {
      ctx.textAlign = 'right';
      line(ctx, detail, WIDTH - MARGIN, y, CONTENT * .35, 25, 400, C.muted);
      ctx.textAlign = 'left';
    }
  }

  function drawCover(ctx, drawable, x, y, width, height, background = C.panel) {
    ctx.fillStyle = background;
    ctx.fillRect(x, y, width, height);
    if (!drawable) return false;
    const iw = drawable.naturalWidth || drawable.width;
    const ih = drawable.naturalHeight || drawable.height;
    if (!(iw > 0 && ih > 0)) return false;
    const scale = Math.max(width / iw, height / ih);
    const dw = iw * scale, dh = ih * scale;
    ctx.save();
    ctx.beginPath(); ctx.rect(x, y, width, height); ctx.clip();
    ctx.drawImage(drawable, x + (width - dw) / 2, y + (height - dh) / 2, dw, dh);
    ctx.restore();
    return true;
  }

  // The full photograph belongs in the report, including tall and wide frames.
  // Only the separately labelled scored-cell crop below may be square-cropped.
  function drawContain(ctx, drawable, x, y, width, height, background = C.panel) {
    ctx.fillStyle = background;
    ctx.fillRect(x, y, width, height);
    if (!drawable) return false;
    const iw = drawable.naturalWidth || drawable.width;
    const ih = drawable.naturalHeight || drawable.height;
    if (!(iw > 0 && ih > 0)) return false;
    const scale = Math.min(width / iw, height / ih);
    const dw = iw * scale, dh = ih * scale;
    ctx.drawImage(drawable, x + (width - dw) / 2, y + (height - dh) / 2, dw, dh);
    return true;
  }

  function placeholder(ctx, x, y, width, height, text) {
    ctx.fillStyle = C.panel;
    ctx.fillRect(x, y, width, height);
    ctx.strokeStyle = '#c9ceca';
    ctx.lineWidth = 3;
    ctx.strokeRect(x + 14, y + 14, width - 28, height - 28);
    ctx.textAlign = 'center';
    line(ctx, text, x + width / 2, y + height / 2, width - 50, 28, 400, C.muted);
    ctx.textAlign = 'left';
  }

  function terms(input, limit = 3) {
    const direct = Array.isArray(input) ? input : input && Array.isArray(input.items) ? input.items : [];
    const result = [];
    for (const item of direct) {
      const word = trim(typeof item === 'string' ? item : item &&
        (item.term ?? item.word ?? item.token ?? item.text ?? item.label));
      if (word && !result.includes(word)) result.push(word);
      if (result.length >= limit) break;
    }
    return result.join(' · ');
  }

  function associated(row, field = 'terms', limit = 3) {
    if (row && Object.prototype.hasOwnProperty.call(row, 'associatedWords')) {
      const explicit = row.associatedWords;
      return typeof explicit === 'string' ? trim(explicit).replace(/^Associated words:\s*/i, '') : terms(explicit, limit);
    }
    if (row && Object.prototype.hasOwnProperty.call(row, 'associated_words')) {
      const explicit = row.associated_words;
      return typeof explicit === 'string' ? trim(explicit).replace(/^Associated words:\s*/i, '') : terms(explicit, limit);
    }
    if (row && Object.prototype.hasOwnProperty.call(row, 'associationText'))
      return trim(row.associationText).replace(/^Associated words:\s*/i, '');
    return terms(row && row[field], limit);
  }

  function atomId(row) {
    if (/^a\d+$/i.test(str(row && row.id))) return str(row.id);
    return finite(row && row.atom_id) ? `a${Math.round(Number(row.atom_id))}` : '';
  }

  function gridValues(snapshot) {
    const supplied = snapshot.cellOverlay;
    if (Array.isArray(supplied) && supplied.length === 64) return { kind: 'atom', values: supplied };
    if (Array.isArray(supplied && supplied.values) && supplied.values.length === 64) {
      return { kind: supplied.kind || 'atom', values: supplied.values, label: supplied.label };
    }
    const selected = snapshot.selectedCellLayer || snapshot.cellLayer || {};
    const atoms = array(snapshot.atoms);
    const directions = array(snapshot.directions);
    if (selected.kind === 'atom') {
      const row = atoms.find(item => atomId(item) === str(selected.id)) ||
        atoms.find(item => atomId(item) === str(snapshot.selectedAtomId));
      if (Array.isArray(row && row.cell_activations) && row.cell_activations.length === 64)
        return { kind: 'atom', values: row.cell_activations, label: `Image feature ${atoms.indexOf(row) + 1}` };
    }
    if (selected.kind === 'direction') {
      const row = directions.find(item => str(item.axis) === str(selected.id));
      if (Array.isArray(row && row.cell_contributions) && row.cell_contributions.length === 64)
        return { kind: 'direction', values: row.cell_contributions,
          label: `Visual direction ${directions.indexOf(row) + 1}` };
    }
    const statuses = array(snapshot.cellStatus || snapshot.result?.support?.cell_status);
    if (statuses.length === 64)
      return { kind: 'support', values: statuses.map(item => item === 'retained' ? 1 : null), label: 'Retained image cells' };
    return { kind: 'support', values: Array(64).fill(1), label: '8 × 8 image cells' };
  }

  function hatch(ctx, x, y, size) {
    ctx.fillStyle = '#bec2bf';
    ctx.fillRect(x, y, size, size);
    ctx.save();
    ctx.beginPath(); ctx.rect(x, y, size, size); ctx.clip();
    ctx.strokeStyle = '#7d8582'; ctx.lineWidth = 3;
    for (let p = -size; p < size * 2; p += 13) {
      ctx.beginPath(); ctx.moveTo(x + p, y); ctx.lineTo(x + p + size, y + size); ctx.stroke();
    }
    ctx.restore();
  }

  function drawGrid(ctx, grid, x, y, size, opacity = .75) {
    const values = array(grid.values);
    const max = Math.max(0, ...values.filter(finite).map(value => Math.abs(Number(value))));
    const cell = size / 8;
    ctx.save(); ctx.globalAlpha = opacity;
    for (let i = 0; i < 64; i++) {
      const cx = x + (i % 8) * cell, cy = y + Math.floor(i / 8) * cell;
      const value = values[i];
      if (!finite(value)) hatch(ctx, cx, cy, cell);
      else {
        const strength = max > 0 ? Math.min(1, Math.abs(Number(value)) / max) : 0;
        if (grid.kind === 'direction') {
          ctx.fillStyle = Number(value) >= 0 ? `rgba(220,105,84,${.16 + .78 * strength})` :
            `rgba(53,136,179,${.16 + .78 * strength})`;
        } else if (grid.kind === 'atom') ctx.fillStyle = `rgba(243,185,65,${.10 + .82 * strength})`;
        else ctx.fillStyle = 'rgba(247,247,244,.20)';
        ctx.fillRect(cx, cy, cell, cell);
      }
      ctx.strokeStyle = 'rgba(255,255,255,.65)'; ctx.lineWidth = 2;
      ctx.strokeRect(cx, cy, cell, cell);
    }
    ctx.restore();
  }

  function drawMiniGrid(ctx, values, kind, x, y, size) {
    if (!Array.isArray(values) || values.length !== 64) {
      ctx.fillStyle = C.panel; ctx.fillRect(x, y, size, size); return;
    }
    const max = Math.max(0, ...values.filter(finite).map(value => Math.abs(Number(value))));
    const cell = size / 8;
    ctx.fillStyle = '#d9dedc'; ctx.fillRect(x, y, size, size);
    for (let i = 0; i < 64; i++) {
      const v = values[i], px = x + i % 8 * cell, py = y + Math.floor(i / 8) * cell;
      if (!finite(v)) { ctx.fillStyle = '#89908d'; ctx.fillRect(px, py, cell, cell); continue; }
      const a = max > 0 ? Math.min(1, Math.abs(Number(v)) / max) : 0;
      ctx.fillStyle = kind === 'direction' ? (Number(v) >= 0 ? `rgba(220,105,84,${.13 + .86 * a})` :
        `rgba(53,136,179,${.13 + .86 * a})`) : `rgba(225,159,43,${.11 + .88 * a})`;
      ctx.fillRect(px, py, cell, cell);
    }
  }

  function drawBaseMap(ctx, drawable, element, x, y, width, height, mapCanvas) {
    if (!drawable) return false;
    const referenceWidth = mapCanvas?.clientWidth || mapCanvas?.getBoundingClientRect?.().width ||
      mapCanvas?.width || width;
    const referenceHeight = mapCanvas?.clientHeight || mapCanvas?.getBoundingClientRect?.().height ||
      mapCanvas?.height || height;
    const style = element && element.style;
    const sx = parseFloat(style?.left), sy = parseFloat(style?.top);
    const sw = parseFloat(style?.width), sh = parseFloat(style?.height);
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, width, height); ctx.clip();
    ctx.globalAlpha = .48;
    if ([sx, sy, sw, sh].every(Number.isFinite) && referenceWidth > 0 && referenceHeight > 0) {
      ctx.drawImage(drawable, x + sx / referenceWidth * width, y + sy / referenceHeight * height,
        sw / referenceWidth * width, sh / referenceHeight * height);
    } else drawCover(ctx, drawable, x, y, width, height);
    ctx.restore();
    return true;
  }

  function drawSampleMap(ctx, snapshot, x, y, width, height) {
    const points = array(snapshot.mapData?.items || snapshot.prediction?.continuous?.items);
    if (!points.length) return false;
    const valid = points.filter(row => finite(row.e) && finite(row.n) && Number(row.weight) > 0);
    if (!valid.length) return false;
    const camera = snapshot.mapCamera;
    let x0, x1, y0, y1;
    if (camera && finite(camera.e) && finite(camera.n) && finite(camera.width)) {
      x0 = Number(camera.e) - Number(camera.width) / 2;
      x1 = Number(camera.e) + Number(camera.width) / 2;
      const halfHeight = Number(camera.width) * height / width / 2;
      y0 = Number(camera.n) - halfHeight; y1 = Number(camera.n) + halfHeight;
    } else {
      x0 = y0 = Infinity;
      x1 = y1 = -Infinity;
      for (const row of valid) {
        x0 = Math.min(x0, Number(row.e)); x1 = Math.max(x1, Number(row.e));
        y0 = Math.min(y0, Number(row.n)); y1 = Math.max(y1, Number(row.n));
      }
      const px = Math.max(1000, (x1 - x0) * .08), py = Math.max(1000, (y1 - y0) * .08);
      x0 -= px; x1 += px; y0 -= py; y1 += py;
    }
    let peak = 0;
    for (const row of valid) peak = Math.max(peak, Number(row.weight));
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, width, height); ctx.clip();
    const stride = Math.max(1, Math.ceil(valid.length / 1800));
    for (let i = 0; i < valid.length; i += stride) {
      const row = valid[i];
      const px = x + (Number(row.e) - x0) / Math.max(1, x1 - x0) * width;
      const py = y + (y1 - Number(row.n)) / Math.max(1, y1 - y0) * height;
      const strength = Math.sqrt(Number(row.weight) / peak);
      const radius = 9 + 14 * strength;
      const gradient = ctx.createRadialGradient(px, py, 0, px, py, radius);
      gradient.addColorStop(0, `rgba(195,111,32,${.22 + .53 * strength})`);
      gradient.addColorStop(1, 'rgba(195,111,32,0)');
      ctx.fillStyle = gradient; ctx.fillRect(px - radius, py - radius, radius * 2, radius * 2);
    }
    ctx.restore();
    return true;
  }

  function contextText(snapshot) {
    const prediction = snapshot.prediction || {};
    const model = snapshot.modelContext || prediction.predictor || {};
    const name = typeof model === 'string' ? model : model.name || model.model || '';
    const arm = prediction.arm || model.arm || '';
    const identity = prediction.identity?.kind || model.kind || '';
    return [name && `Predictor: ${name}`, arm && `Arm: ${arm}`, identity && `Stage: ${identity}`]
      .filter(Boolean).join(' · ') || 'Model details unavailable in this snapshot.';
  }

  function calibrationText(snapshot) {
    const given = snapshot.calibration;
    if (typeof given === 'string') return given;
    if (typeof given?.summary === 'string') return given.summary;
    if (typeof given?.label === 'string') return given.label;
    const uncertainty = snapshot.prediction?.uncertainty;
    if (uncertainty?.kind === 'nominal_uncalibrated' ||
        snapshot.prediction?.identity?.kind === 'development' ||
        snapshot.prediction?.predictor?.kind === 'development')
      return 'Experimental, uncalibrated relative density.';
    return 'Calibration status was not supplied.';
  }

  function provenanceText(snapshot) {
    const given = snapshot.provenance;
    if (typeof given === 'string') return given;
    if (typeof given?.summary === 'string') return given.summary;
    const source = snapshot.result?.image?.source || snapshot.source;
    const reference = snapshot.prediction?.provenance?.reference_captures ||
      snapshot.relations?.provenance?.reference_captures ||
      snapshot.relations?.geographic_scope?.reference_captures;
    return [source && `Image source: ${source}`, finite(reference) && `Reference captures: ${count(reference)}`]
      .filter(Boolean).join(' · ') || 'Source details unavailable in this snapshot.';
  }

  function snapshotSimilar(snapshot) {
    if (Array.isArray(snapshot.similar)) return snapshot.similar;
    if (Array.isArray(snapshot.similar?.items)) return snapshot.similar.items;
    const tab = snapshot.relationTab || 'joint';
    return array(snapshot.relations?.neighbors?.[tab]);
  }

  async function render(snapshot = {}) {
    if (typeof document === 'undefined') throw new Error('The A4 image report requires a browser document.');
    const canvas = document.createElement('canvas');
    canvas.width = WIDTH; canvas.height = HEIGHT;
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) throw new Error('Canvas rendering is unavailable.');
    const atoms = array(snapshot.atoms);
    const directions = array(snapshot.directions);
    const patterns = array(snapshot.patterns);
    const similar = snapshotSimilar(snapshot);
    const grid = gridValues(snapshot);
    const profile = array(snapshot.profile || snapshot.result?.profile);
    const photoInput = snapshot.photoUrl || snapshot.cellPhoto || snapshot.result?.preview_url ||
      snapshot.result?.image?.image_url;
    const images = await Promise.all([
      loadImage(photoInput), loadImage(snapshot.mapCanvas), loadImage(snapshot.mapBase),
      ...similar.slice(0, 6).map(row => loadImage(row.photoUrl || row.imageUrl || row.image_url ||
        row.photo_url || row.url || row.thumbnailUrl))
    ]);
    const [photo, mapOverlay, mapBase] = images;
    const similarImages = images.slice(3);

    ctx.fillStyle = C.paper; ctx.fillRect(0, 0, WIDTH, HEIGHT);
    line(ctx, 'SWISS LANDSCAPE SIGNATURES  /  IMAGE REPORT', MARGIN, 66, 1700, 26, 700, C.muted);
    line(ctx, 'Landscape Index', MARGIN, 151, 1850, 78, 700);
    line(ctx, 'Measured image evidence and Swiss visual context', MARGIN, 200, 1900, 29, 400, C.muted);
    const identity = snapshot.uploadId ? 'Upload ' + str(snapshot.uploadId).slice(0, 12) :
      finite(snapshot.imageId) ? 'Recorded image ' + count(snapshot.imageId) : 'Photograph analysis';
    ctx.textAlign = 'right';
    line(ctx, identity, WIDTH - MARGIN, 131, 850, 34, 700);
    line(ctx, trim(snapshot.generatedAt || new Date().toLocaleDateString('en-CH')),
      WIDTH - MARGIN, 181, 850, 27, 400, C.muted);
    ctx.textAlign = 'left';
    separator(ctx, MARGIN, 226, CONTENT);

    const gap = 26, panelW = (CONTENT - 2 * gap) / 3, panelH = 946;
    const top = 254, lower = top + panelH + 24;
    const xs = [MARGIN, MARGIN + panelW + gap, MARGIN + 2 * (panelW + gap)];
    const panel = (column, y, title, detail) => {
      const x = xs[column];
      rect(ctx, x, y, panelW, panelH);
      line(ctx, title, x + 25, y + 49, panelW - 50, 34, 700, C.dark);
      if (detail) line(ctx, detail, x + 25, y + 81, panelW - 50, 23, 400, C.muted);
      return { x, y, innerX: x + 24, innerW: panelW - 48 };
    };

    // Row one follows the website: national context, image cells, visual features.
    const mapPanel = panel(0, top, 'Modelled visual context', 'Swiss relative density · EPSG:2056');
    const photoPanel = panel(1, top, 'Visual features across image cells', 'Photograph and selected 8 × 8 scored crop');
    const atomPanel = panel(2, top, 'Visual features', Math.min(24, atoms.length) + ' of ' + count(atoms.length) + ' measured features');

    const mapX = mapPanel.innerX, mapY = top + 105;
    const mapW = mapPanel.innerW, mapH = 765;
    ctx.fillStyle = '#303838'; ctx.fillRect(mapX, mapY, mapW, mapH);
    const referenceW = snapshot.mapCanvas?.clientWidth || mapOverlay?.width || mapW;
    const referenceH = snapshot.mapCanvas?.clientHeight || mapOverlay?.height || mapH;
    const mapRatio = referenceW / Math.max(1, referenceH);
    const containedW = Math.min(mapW, mapH * mapRatio);
    const containedH = containedW / mapRatio;
    const mapDrawX = mapX + (mapW - containedW) / 2;
    const mapDrawY = mapY + (mapH - containedH) / 2;
    const drewBase = drawBaseMap(ctx, mapBase, snapshot.mapBase, mapDrawX, mapDrawY,
      containedW, containedH, snapshot.mapCanvas);
    let drewMap = false;
    if (mapOverlay) {
      ctx.drawImage(mapOverlay, mapDrawX, mapDrawY, containedW, containedH);
      drewMap = true;
    } else drewMap = drawSampleMap(ctx, snapshot, mapX, mapY, mapW, mapH);
    if (!drewMap) placeholder(ctx, mapX, mapY, mapW, mapH, 'Modelled map unavailable');
    line(ctx, drewMap ? 'Relative density' + (drewBase ? ' over aerial context' : '') :
      'No usable modelled map in snapshot', mapX, top + 914, mapW, 25, 400, C.muted);

    const photoGap = 18, photoColW = (photoPanel.innerW - photoGap) / 2;
    const originalX = photoPanel.innerX, cropX = originalX + photoColW + photoGap;
    const photoY = top + 114, photoH = 697;
    if (!drawContain(ctx, photo, originalX, photoY, photoColW, photoH))
      placeholder(ctx, originalX, photoY, photoColW, photoH, 'Photograph unavailable');
    const cropSide = photoColW;
    const cropY = photoY + (photoH - cropSide) / 2;
    if (!drawCover(ctx, photo, cropX, cropY, cropSide, cropSide))
      placeholder(ctx, cropX, cropY, cropSide, cropSide, 'Scored crop unavailable');
    drawGrid(ctx, grid, cropX, cropY, cropSide);
    line(ctx, 'Scored photograph', originalX, top + 851, photoColW, 27, 700);
    line(ctx, grid.label || 'Selected cell map', cropX, top + 851, photoColW, 27, 700);
    const support = snapshot.result?.image?.n_usable ?? snapshot.result?.n_usable ?? snapshot.nUsable;
    const supportText = grid.kind === 'direction' ? 'Red raises, blue lowers the score' :
      grid.kind === 'atom' ? 'Gold marks stronger measured response' :
      'Pale cells retained; hatched cells excluded';
    line(ctx, supportText + (finite(support) ? ' · ' + count(support) + '/64 cells' : ''),
      photoPanel.innerX, top + 914, photoPanel.innerW, 23, 400, C.muted);

    const atomX = atomPanel.innerX, atomW = (atomPanel.innerW - 14) / 2;
    const atomTop = top + 105, atomRow = 68;
    for (let i = 0; i < 24; i++) {
      const row = atoms[i], x = atomX + Math.floor(i / 12) * (atomW + 14),
        y = atomTop + (i % 12) * atomRow;
      rect(ctx, x, y, atomW, atomRow, i % 2 ? '#f7f8f5' : C.white, '#e5e7e2');
      if (!row) continue;
      drawMiniGrid(ctx, row.cell_activations, 'atom', x + 7, y + 7, 54);
      line(ctx, 'Feature ' + (i + 1), x + 72, y + 32, 150, 25, 700);
      const words = associated(row);
      if (words) line(ctx, words, x + 224, y + 32, atomW - 234, 23, 400, C.muted);
      if (finite(row.active_cells))
        line(ctx, count(row.active_cells) + ' active cells', x + 72, y + 57, atomW - 82, 20, 400, C.muted);
    }

    // Row two uses the same three dashboard categories and identical card bounds.
    const directionPanel = panel(0, lower, 'Visual directions', Math.min(8, directions.length) + ' of ' + count(directions.length) + ' available');
    const patternPanel = panel(1, lower, 'Recurring combinations', Math.min(8, patterns.length) + ' of ' + count(patterns.length) + ' shown · full list in web tool');
    const similarPanel = panel(2, lower, 'Similar recorded views',
      Math.min(6, similar.length) + ' of ' + count(similar.length) + ' ' + trim(snapshot.relationTab || 'whole-profile') + ' matches');

    const dTop = lower + 105, dGap = 12, dW = (directionPanel.innerW - dGap) / 2, dH = 199;
    for (let i = 0; i < 8; i++) {
      const row = directions[i], x = directionPanel.innerX + (i % 2) * (dW + dGap),
        y = dTop + Math.floor(i / 2) * (dH + 5);
      rect(ctx, x, y, dW, dH);
      if (!row) continue;
      drawMiniGrid(ctx, row.cell_contributions, 'direction', x + 13, y + 20, 150);
      line(ctx, 'Direction ' + (i + 1), x + 177, y + 55, dW - 188, 27, 700);
      const measured = profile.find(item => Number(item.axis) === Number(row.axis)) || row;
      line(ctx, (measured.pole === 'low' ? 'Low' : 'High') + ' score association',
        x + 177, y + 87, dW - 188, 22, 400, C.muted);
      const words = associated(measured);
      if (words) paragraph(ctx, words, x + 177, y + 125, dW - 188, 22, 29, 2, C.muted);
    }
    line(ctx, 'Red and blue show opposite contributions within this image.',
      directionPanel.innerX, lower + 924, directionPanel.innerW, 22, 400, C.muted);

    const pTop = lower + 105, pH = 101;
    for (let i = 0; i < 8; i++) {
      const row = patterns[i], x = patternPanel.innerX, y = pTop + i * pH;
      rect(ctx, x, y, patternPanel.innerW, pH, i % 2 ? '#f7f8f5' : C.white, '#e5e7e2');
      if (!row) continue;
      const axes = finite(row.axis_a) && finite(row.axis_b) ?
        'D' + (Number(row.axis_a) + 1) + ' + D' + (Number(row.axis_b) + 1) : 'Measured directions';
      line(ctx, 'Combination ' + (i + 1) + ' · ' + axes, x + 17, y + 39,
        patternPanel.innerW - 280, 27, 700);
      ctx.textAlign = 'right';
      line(ctx, count(row.joint_views) + ' views', x + patternPanel.innerW - 17, y + 39,
        245, 23, 400, C.muted);
      ctx.textAlign = 'left';
      const words = [terms(row.terms_a, 2), terms(row.terms_b, 2)].filter(Boolean).join(' / ');
      if (words) line(ctx, 'Associated: ' + words, x + 17, y + 78,
        patternPanel.innerW - 34, 25, 400, C.muted);
    }

    const sTop = lower + 105, sGap = 12, sW = (similarPanel.innerW - 2 * sGap) / 3,
      sH = 393, imageH = 300;
    for (let i = 0; i < 6; i++) {
      const row = similar[i], x = similarPanel.innerX + (i % 3) * (sW + sGap),
        y = sTop + Math.floor(i / 3) * (sH + 11);
      rect(ctx, x, y, sW, sH);
      if (!row) continue;
      const imageX = x + 8, imageY = y + 8, imageW = sW - 16;
      if (!drawCover(ctx, similarImages[i], imageX, imageY, imageW, imageH))
        placeholder(ctx, imageX, imageY, imageW, imageH, 'Photo unavailable');
      line(ctx, 'Match ' + (i + 1) + (finite(row.global_index) ? ' · Image ' + count(row.global_index) : ''),
        x + 12, y + 339, sW - 24, 22, 700);
      line(ctx, row.source || row.caption || '', x + 12, y + 373, sW - 24, 21, 400, C.muted);
    }

    separator(ctx, MARGIN, 2196, CONTENT);
    line(ctx, 'READING THIS REPORT', MARGIN, 2234, 1200, 25, 700, C.dark);
    const notes = [
      ['MAP', drewMap ?
        'Shading shows a conditional distribution of similar visual contexts. It is not a photograph location or observed prevalence. ' + calibrationText(snapshot) :
        'The modelled map was unavailable for this export.'],
      ['IMAGE EVIDENCE', 'The scored crop has 8 × 8 cells. Feature numbers are measurements; associated words are measured links, not verified labels. ' +
        (finite(support) ? count(support) + ' of 64 cells were retained.' : '')],
      ['MODEL AND SOURCE', contextText(snapshot) + ' ' + provenanceText(snapshot)]
    ];
    notes.forEach(([heading, body], i) => {
      const x = xs[i];
      line(ctx, heading, x, 2282, panelW, 24, 700, C.dark);
      paragraph(ctx, body, x, 2317, panelW - 24, 23, 30, 4, C.muted);
    });
    separator(ctx, MARGIN, 2442, CONTENT);
    line(ctx, 'SWISS LANDSCAPE SIGNATURES  /  LANDSCAPE INDEX', MARGIN, 2467, 1800, 20, 700, C.muted);
    ctx.textAlign = 'right';
    line(ctx, 'A4 landscape · 300 dpi · 1 / 1', WIDTH - MARGIN, 2467, 800, 20, 400, C.muted);
    ctx.textAlign = 'left';
    return canvas;
  }

  function pngBlob(canvas) {
    return new Promise((resolve, reject) => {
      if (canvas.toBlob) {
        canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('PNG encoding failed.')), 'image/png');
      } else {
        try {
          const data = canvas.toDataURL('image/png').split(',')[1];
          const binary = atob(data), bytes = new Uint8Array(binary.length);
          for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
          resolve(new Blob([bytes], { type: 'image/png' }));
        } catch (error) { reject(error); }
      }
    });
  }

  // Canvas PNGs often omit physical resolution. The pHYs chunk lets print
  // software open this 3508 × 2480 image at its intended A4 size (300 dpi).
  async function withA4Density(blob) {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    if (bytes.length < 33 || bytes[0] !== 137 || bytes[1] !== 80 || bytes[2] !== 78 || bytes[3] !== 71)
      return blob;
    const read32 = offset => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(offset, false);
    const write32 = (array, offset, value) => new DataView(array.buffer, array.byteOffset, array.byteLength).setUint32(offset, value, false);
    const crc32 = (array, start, end) => {
      let crc = 0xffffffff;
      for (let i = start; i < end; i++) {
        crc ^= array[i];
        for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
      }
      return (crc ^ 0xffffffff) >>> 0;
    };
    const physical = new Uint8Array(21);
    write32(physical, 0, 9);
    physical.set([112, 72, 89, 115], 4); // pHYs
    write32(physical, 8, 11811);
    write32(physical, 12, 11811);
    physical[16] = 1; // pixels per metre
    write32(physical, 17, crc32(physical, 4, 17));
    let offset = 8;
    while (offset + 12 <= bytes.length) {
      const length = read32(offset);
      if (offset + 12 + length > bytes.length) break;
      const type = String.fromCharCode(...bytes.subarray(offset + 4, offset + 8));
      if (type === 'pHYs' && length === 9) {
        const output = bytes.slice();
        output.set(physical, offset);
        return new Blob([output], { type: 'image/png' });
      }
      if (type === 'IDAT') break;
      offset += 12 + length;
    }
    // The 13-byte IHDR ends at offset 33 in a valid canvas-produced PNG.
    if (read32(8) !== 13 || String.fromCharCode(...bytes.subarray(12, 16)) !== 'IHDR') return blob;
    return new Blob([bytes.subarray(0, 33), physical, bytes.subarray(33)], { type: 'image/png' });
  }

  async function download(snapshot = {}, isCurrent = () => true) {
    const canvas = await render(snapshot);
    if (!isCurrent()) throw new Error('The selected photograph changed while preparing the report.');
    const blob = await withA4Density(await pngBlob(canvas));
    if (!isCurrent()) throw new Error('The selected photograph changed while preparing the report.');
    const id = snapshot.uploadId ? `upload-${str(snapshot.uploadId).slice(0, 12)}` :
      finite(snapshot.imageId) ? `image-${Math.round(Number(snapshot.imageId))}` : 'photograph';
    const filename = `landscape-index-${id}-A4.png`;
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url; link.download = filename;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    return { canvas, blob, filename };
  }

  window.LandscapeIndexReport = Object.freeze({ WIDTH, HEIGHT, render, download });
})();
