// Generates neutral placeholder images so the questionnaire can be tested before the
// real panoramas exist. Replace the files in public/stimuli and public/settlement.
import { writeFileSync, readFileSync } from "node:fs";
import { mulberry32 } from "../public/questionnaire.js";

const root = new URL("../public/", import.meta.url);
const stimuli = JSON.parse(readFileSync(new URL("stimuli/stimuli.json", root)));

stimuli.scenes.forEach((s, i) => {
  if (!s.image.endsWith(".svg")) return; // a real study image: never overwrite it
  const locSeed = Number(s.location.replace(/\D/g, "")) * 7919;
  const rng = mulberry32(locSeed);
  const W = 2400, H = 800, hue = Math.floor(rng() * 360);
  let hills = `M0 ${H}`;
  for (let x = 0; x <= W; x += 120) hills += ` L${x} ${Math.round(380 + rng() * 160)}`;
  hills += ` L${W} ${H} Z`;
  // The "after" view of a location gets extra blocks, so before/after pairs differ visibly.
  let blocks = "";
  const n = 6 + Math.floor(rng() * 10) + (s.time === "after" ? 8 : 0);
  const brng = mulberry32(locSeed + (s.time === "after" ? 1 : 0) * 13);
  for (let b = 0; b < n; b++) {
    const w = 60 + brng() * 140, h = 60 + brng() * 220, x = brng() * (W - w);
    blocks += `<rect x="${x.toFixed(0)}" y="${(620 - h).toFixed(0)}" width="${w.toFixed(0)}" height="${h.toFixed(0)}" fill="hsl(${hue},12%,${(38 + brng() * 30).toFixed(0)}%)"/>`;
  }
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">
<rect width="${W}" height="${H}" fill="hsl(${hue},30%,84%)"/>
<path d="${hills}" fill="hsl(${(hue + 60) % 360},22%,58%)"/>
${blocks}
<rect y="620" width="${W}" height="180" fill="hsl(${(hue + 60) % 360},18%,42%)"/>
<text x="${W / 2}" y="130" font-family="sans-serif" font-size="64" text-anchor="middle" fill="#222" opacity=".75">Placeholder ${s.id} — replace with panorama</text>
</svg>`;
  writeFileSync(new URL(s.image, root), svg);
});

const house = (x, y, w, h, c = "#6b7280") => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`;
const roofed = (x, y, w, h) => `${house(x, y, w, h, "#9ca3af")}<path d="M${x - 4} ${y} L${x + w / 2} ${y - h * 0.6} L${x + w + 4} ${y} Z" fill="#6b7280"/>`;
const tree = (x, y) => `<circle cx="${x}" cy="${y - 16}" r="13" fill="#6f9a6a"/><rect x="${x - 2}" y="${y - 6}" width="4" height="10" fill="#6b5b4b"/>`;
const frame = (inner) => `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 200"><rect width="320" height="200" fill="#e8eef3"/><rect y="160" width="320" height="40" fill="#c9d3c4"/>${inner}</svg>`;
const pictos = {
  city_centre: [20, 60, 95, 135, 175, 215, 255].map((x, i) => house(x, 160 - (70 + ((i * 37) % 70)), 34, 70 + ((i * 37) % 70), i % 2 ? "#6b7280" : "#4b5563")).join(""),
  urban_neighbourhood: [20, 80, 140, 200, 260].map((x, i) => house(x, 160 - (55 + (i % 2) * 20), 46, 55 + (i % 2) * 20)).join("") + tree(72, 160) + tree(192, 160),
  suburban: [30, 110, 190, 260].map((x) => roofed(x, 125, 40, 35)).join("") + [88, 168, 245, 305].map((x) => tree(x, 160)).join(""),
  village: `${house(150, 85, 14, 75, "#9ca3af")}<path d="M146 85 L157 55 L168 85 Z" fill="#6b7280"/>` + [60, 105, 185, 230].map((x) => roofed(x, 130, 34, 30)).join("") + tree(30, 160) + tree(285, 160),
  rural: roofed(140, 128, 44, 32) + [30, 60, 95, 215, 250, 290].map((x) => tree(x, 160)).join("") + `<path d="M0 160 Q80 120 160 150 T320 135 L320 160 Z" fill="#b7c7ae"/>`,
};
for (const [name, inner] of Object.entries(pictos)) writeFileSync(new URL(`settlement/${name}.svg`, root), frame(inner));
console.log("placeholders written");
