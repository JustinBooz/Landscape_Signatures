/* Display the published score-selected photographs and verbatim word evidence. */
(() => {
  const panel = document.getElementById('axis-evidence');
  if (!panel) return;
  let evidence = null;
  const el = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const render = () => {
    if (!evidence) return;
    const number = Number(document.getElementById('axis').value);
    const entry = evidence[String(number)];
    panel.replaceChildren(el('h2', 'Photographs and associated words'));
    if (!entry) {
      panel.append(el('p', 'This axis has a geographic score map, but its photograph-and-word gallery has not yet been published.', 'small'));
      return;
    }
    panel.append(el('p', 'These photographs were selected by their axis scores. Words come from the broader caption analysis and may not describe every example.', 'small'));
    const poles = el('div', undefined, 'axis-poles');
    for (const [pole, title] of [['low', 'Blue end'], ['high', 'Red end']]) {
      const data = entry.poles[pole];
      const block = el('section', undefined, `axis-pole axis-pole-${pole}`);
      block.append(el('h3', title));
      const photos = el('div', undefined, 'axis-photos');
      for (const photo of data.photos.slice(0, 2)) {
        const link = el('a'); link.href = photo.url;
        const image = el('img'); image.src = photo.src; image.alt = photo.alt;
        image.loading = 'lazy'; image.width = 200; image.height = 150;
        link.append(image, el('span', photo.label.replace(/^[LH]\d+\s*·\s*/, '')));
        photos.append(link);
      }
      block.append(photos);
      const words = el('div', undefined, 'axis-words');
      for (const word of data.words.slice(0, 5)) {
        const chip = el('span', word.text);
        chip.title = `Recorded evidence status: ${word.status || 'unavailable'}`;
        words.append(chip);
      }
      if (!data.words.length) words.append(el('span', 'No published terms'));
      block.append(words);
      if (data.words.length > 5) {
        const more = el('details');
        more.append(el('summary', `All ${data.words.length} recorded terms`));
        const list = el('div', undefined, 'axis-words');
        for (const word of data.words) {
          const chip = el('span', word.text);
          chip.title = `Recorded evidence status: ${word.status || 'unavailable'}`;
          list.append(chip);
        }
        more.append(list); block.append(more);
      }
      poles.append(block);
    }
    panel.append(poles);
    panel.append(el('p', 'Shaded image parts were excluded. These are word associations, not settled names for the axis.', 'small'));
    const link = el('a', 'All 20 photographs, locations and word evidence →', 'axis-full-evidence');
    link.href = entry.url; panel.append(link);
  };
  window.addEventListener('axis-change', render);
  fetch(new URL('axis-evidence.json', location.href))
    .then(response => { if (!response.ok) throw Error('Evidence unavailable'); return response.json(); })
    .then(data => { evidence = data; render(); })
    .catch(() => { panel.replaceChildren(el('p', 'The photograph panel could not load. The full evidence remains linked below.', 'small')); });
  const background = document.getElementById('axis-background');
  if (background && window.axisReference) {
    background.addEventListener('change', () => {
      const reference = window.axisReference;
      for (const key of ['aerial']) {
        if (reference.map.hasLayer(reference[key])) reference.map.removeLayer(reference[key]);
      }
      if (reference[background.value]) reference[background.value].addTo(reference.map);
    });
  }
})();
