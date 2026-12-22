// One verified photograph, linked to the frozen two-component release.
(() => {
  const d = JSON.parse(document.getElementById('current-example-data').textContent);
  const cells = d.patches;
  const $ = id => document.getElementById(id);
  const fmt = value => Number(value).toFixed(3);
  const photo = 'methods_assets/ridge_original.jpg';
  const normalized = (patch, atom) => patch.retained ? (patch.selected[String(atom)] || 0) / patch.l2_norm : 0;

  function showPatch(index) {
    document.querySelectorAll('#patch-grid .cell').forEach((element, i) => element.classList.toggle('selected', i === index));
    const patch = cells[index];
    $('patch-title').textContent = `Row ${patch.row}, column ${patch.column}`;
    $('patch-state').textContent = patch.retained ? 'Retained exterior patch' : 'Excluded by the frozen mask';
    $('patch-count').textContent = patch.retained ? `${patch.active_atoms} active atoms; normalized strengths below.` : 'This cell is absent from the scene estimate.';
    $('patch-crop').style.backgroundImage = `url(${photo})`;
    $('patch-crop').style.backgroundPosition = `${(patch.column - 1) * 100 / 7}% ${(patch.row - 1) * 100 / 7}%`;
    $('patch-atoms').replaceChildren(...(patch.retained ? patch.top.map(atom => {
      const strength = atom.strength / patch.l2_norm;
      const row = document.createElement('div');
      row.className = 'atomrow';
      const name = document.createElement('span'); name.textContent = `Atom ${atom.atom}`;
      const track = document.createElement('span'); track.className = 'bar';
      const fill = document.createElement('span'); fill.style.width = `${Math.min(100, 100 * strength)}%`; track.append(fill);
      const value = document.createElement('b'); value.textContent = fmt(strength);
      row.append(name, track, value); return row;
    }) : []));
    document.querySelectorAll('.method-atom-image .heatmap').forEach(grid => [...grid.children].forEach((cell, i) => {
      cell.style.outline = i === index ? '2px solid white' : '';
      cell.style.outlineOffset = '-2px';
    }));
  }

  $('patch-grid').replaceChildren(...cells.map((patch, index) => {
    const cell = document.createElement('button'); cell.type = 'button';
    cell.className = `cell${patch.retained ? '' : ' excluded'}`;
    cell.setAttribute('aria-label', `Row ${patch.row}, column ${patch.column}: ${patch.retained ? 'retained' : 'excluded'}`);
    cell.onclick = () => showPatch(index); return cell;
  }));

  $('atom-heatmaps').replaceChildren(...d.selected_atoms.map(atom => {
    const card = document.createElement('article'); card.className = 'heatcard';
    const title = document.createElement('h3'); title.textContent = `Atom ${atom.atom}`;
    const description = document.createElement('p'); description.textContent = `Descriptive phrase: “${atom.term}”`;
    const photoField = document.createElement('div'); photoField.className = 'method-atom-image';
    const grid = document.createElement('div'); grid.className = 'heatmap';
    const maximum = Math.max(...cells.map(patch => normalized(patch, atom.atom)));
    grid.replaceChildren(...cells.map(patch => {
      const cell = document.createElement('span');
      if (!patch.retained) cell.className = 'off';
      else cell.style.background = `rgba(220,192,92,${.8 * normalized(patch, atom.atom) / maximum})`;
      cell.title = `Row ${patch.row}, column ${patch.column}: ${patch.retained ? fmt(normalized(patch, atom.atom)) : 'excluded'}`;
      return cell;
    }));
    photoField.append(grid);
    const scale = document.createElement('p'); scale.textContent = 'Stronger gold = stronger response; scale is relative to this atom.';
    card.append(title, description, photoField, scale); return card;
  }));

  $('current-support-grid').replaceChildren(...cells.map(patch => {
    const cell = document.createElement('span'); if (!patch.retained) cell.className = 'off'; return cell;
  }));

  function profile(target, series) {
    const maximum = Math.max(...series.flatMap(s => s.values.map(Math.abs)), 1e-9);
    $(target).replaceChildren(...d.image_scores.map((_, axis) => {
      const row = document.createElement('div'); row.className = 'method-profile-row';
      const label = document.createElement('span'); label.className = 'method-axis-label'; label.textContent = `Axis ${axis + 1}`;
      const variance = document.createElement('small'); variance.textContent = `${(100 * d.axis_variance_fraction[axis]).toFixed(1)}% variation`; label.append(variance);
      const values = document.createElement('div');
      for (const s of series) {
        const value = s.values[axis];
        const track = document.createElement('div'); track.className = 'method-score-track';
        track.setAttribute('role', 'img'); track.setAttribute('aria-label', `Axis ${axis + 1}, ${s.label}: ${fmt(value)}`);
        const bar = document.createElement('span'); bar.className = `method-score-bar ${s.kind || ''}`;
        bar.style.left = `${50 + Math.min(0, value / maximum * 48)}%`;
        bar.style.width = `${Math.abs(value) / maximum * 48}%`;
        track.append(bar); values.append(track);
      }
      const numbers = document.createElement('div'); numbers.className = 'method-values';
      for (const s of series) { const value = document.createElement('span'); value.textContent = fmt(s.values[axis]); value.title = s.label; numbers.append(value); }
      values.append(numbers); row.append(label, values); return row;
    }));
  }
  profile('current-view-profile', [{values: d.image_scores, label: 'This photograph'}]);
  profile('current-place-profile', [
    {values: d.all_capture_mean_scores.slice(0, 8), label: 'Recorded panorama'},
    {values: d.geographic_scores, label: 'Place prediction', kind: 'prediction'},
  ]);
  const {easting: e, northing: n} = d.capture;
  const query = new URLSearchParams({SERVICE: 'WMS', VERSION: '1.3.0', REQUEST: 'GetMap', LAYERS: 'ch.swisstopo.swissimage', STYLES: '', CRS: 'EPSG:2056', BBOX: [e - 2000, n - 2000, e + 2000, n + 2000].join(','), WIDTH: '700', HEIGHT: '700', FORMAT: 'image/jpeg'});
  $('current-location-image').src = 'https://wms.geo.admin.ch/?' + query;
  $('current-location-image').onerror = () => {
    const note = document.createElement('p'); note.textContent = `Aerial imagery unavailable. Camera location: ${d.capture.latitude.toFixed(5)}° N, ${d.capture.longitude.toFixed(5)}° E.`;
    $('current-location-image').parentElement.append(note);
  };
  showPatch(19);
})();
