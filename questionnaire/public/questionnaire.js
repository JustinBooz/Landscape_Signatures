// Questionnaire content: wording, response formats and page order.
// Source: "Post-Equipment Questionnaire: Integrated Item Set". Edit wording here only.

export const APP_VERSION = "1.0.0";

const scale = (n, min, max, mid) => ({ type: "scale", n, min, max, mid: mid || null });
const choice = (...options) => ({ type: "choice", options });

export const PARTS = {
  1: { title: "Visual similarity",
       instruction: "Please compare the overall visible appearance of the two environments, including their visible features and how they are arranged." },
  2: { title: "Descriptions",
       instruction: "Please describe visual features and relationships that contribute to this environment's particular character." },
  3: { title: "Liking and perceived qualities",
       instruction: "You will now see the scene again. Please answer about the environment shown here." },
  4: { title: "Change over time",
       instruction: "The next two pairs show the same location at two different times. The left view shows the earlier condition." },
  5: { title: "Familiarity before today",
       instruction: "These questions concern your experiences before today's study. Please do not count seeing the scenes during this appointment." },
  6: { title: "Where you live",
       instruction: "The following questions are about the area where you currently live, not about the scenes." },
  7: { title: "About you",
       instruction: "Please provide the following personal details." },
  8: { title: "Closing",
       instruction: "Thank you for participating; please let us know if you have any comments or adverse experiences during this study." },
};

export const ITEMS = {
  A1: { text: "Overall, how visually similar are these two environments?",
        ...scale(7, "Not at all similar", "Very similar") },
  B1: { text: "What gives this environment its particular character? Describe as many visual features or relationships as you wish and how they influence your perception of the scene.",
        type: "text", rows: 7 },
  C1: { text: "Overall, how much do you like or dislike the environment shown here?",
        ...scale(9, "Strongly dislike", "Strongly like", { at: 5, label: "Neither like nor dislike" }) },
  C10: { text: "How natural does this environment appear?",
         ...scale(7, "Not at all natural", "Very natural") },
  C13: { text: "How much do the elements of this environment seem to belong here?",
         ...scale(7, "Not at all", "Very much") },
  C14: { text: "How safe would you feel spending time here?",
         ...scale(7, "Not at all safe", "Very safe") },
  C17: { text: "Imagine you are mentally tired after a long day. How well could you rest and recover your ability to focus in this environment?",
         ...scale(7, "Not at all well", "Very well") },
  C18: { text: "Overall, how would you describe the sound environment of this place?",
         ...choice("Very bad", "Bad", "Neither bad nor good", "Good", "Very good"), inline: true },
  D1: { text: "How much has the character of this place changed between the two views?",
        ...scale(7, "Not at all", "Completely") },
  D3: { text: "Overall, has the change made this place better or worse?",
        ...scale(7, "Much worse", "Much better", { at: 4, label: "Neither better nor worse" }) },
  E2: { text: "Thinking about your experiences before today, how familiar are you with environments like this?",
        ...choice("Not at all familiar", "Slightly familiar", "Moderately familiar", "Very familiar", "Extremely familiar"), inline: true },
  F3: { text: "Which best describes the area where you currently live?",
        type: "imagechoice",
        options: [
          { label: "City centre", image: "settlement/city_centre.svg" },
          { label: "Urban neighbourhood", image: "settlement/urban_neighbourhood.svg" },
          { label: "Suburban or peri-urban area", image: "settlement/suburban.svg" },
          { label: "Village", image: "settlement/village.svg" },
          { label: "Rural area outside a village", image: "settlement/rural.svg" },
        ] },
  F4: { text: "How many years have you lived in your current neighbourhood?",
        type: "number", unit: "years", min: 0, max: 120, step: "any" },
  F6: { text: "In which canton or country did you live for most of your childhood?", type: "region" },
  G1: { text: "What is your age?", type: "number", unit: "years", min: 18, max: 120, step: 1 },
  G2: { text: "What is your gender?", ...choice("Woman", "Man", "Another gender", "Prefer not to say") },
  G3: { text: "What is your highest completed education?",
        ...choice("Compulsory school", "Vocational training", "Upper secondary (Matura)",
          "Higher vocational education", "Bachelor's", "Master's", "Doctorate") },
  G4: { text: "What is your current main activity?",
        ...choice("Student", "Employed", "Self-employed", "Retired", "Other") },
  G6: { text: "Have you had professional training in architecture, landscape architecture, urban planning or a related design field?",
        ...choice("Yes, completed", "Yes, currently studying", "No") },
  G7: { text: "Which vision correction did you use during the session?", ...choice("None", "Contact lenses") },
  G8: { text: "How clearly could you see the scenes on the screens?",
        ...scale(5, "Not at all clearly", "Very clearly") },
  G9: { text: "How clearly could you hear the sounds?", ...scale(5, "Not at all clearly", "Very clearly") },
  H1: { text: "Did anything distract you or cause discomfort during the session?", ...choice("Yes", "No"), inline: true },
  H1_text: { text: "Please describe if you wish.", type: "text", rows: 4, optionalNote: true },
  H2: { text: "Do you have any other comments about the study?", type: "text", rows: 5, optionalNote: true },
};

// Item order used for column order in exports.
export const CODE_ORDER = Object.keys(ITEMS);

export const CANTONS = [
  ["AG", "Aargau"], ["AR", "Appenzell Ausserrhoden"], ["AI", "Appenzell Innerrhoden"],
  ["BL", "Basel-Landschaft"], ["BS", "Basel-Stadt"], ["BE", "Bern"], ["FR", "Fribourg"],
  ["GE", "Geneva"], ["GL", "Glarus"], ["GR", "Graubünden"], ["JU", "Jura"], ["LU", "Lucerne"],
  ["NE", "Neuchâtel"], ["NW", "Nidwalden"], ["OW", "Obwalden"], ["SH", "Schaffhausen"],
  ["SZ", "Schwyz"], ["SO", "Solothurn"], ["SG", "St. Gallen"], ["TG", "Thurgau"], ["TI", "Ticino"],
  ["UR", "Uri"], ["VS", "Valais"], ["VD", "Vaud"], ["ZG", "Zug"], ["ZH", "Zurich"],
];

// ---------- randomisation ----------

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled(list, rng) {
  const a = list.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export const pairKey = (a, b) => [a, b].sort().join("_");

/** Locations shown at two times: [{ location, before, after }]. */
export function temporalPairs(stimuli) {
  const out = [];
  for (const loc of [...new Set(stimuli.scenes.map((s) => s.location))]) {
    const sc = stimuli.scenes.filter((s) => s.location === loc);
    const before = sc.find((s) => s.time === "before"), after = sc.find((s) => s.time === "after");
    if (before && after) out.push({ location: loc, before: before.id, after: after.id });
  }
  return out;
}

/**
 * Build the complete page sequence for one participant. Deterministic for a given seed,
 * and stored with the responses so the exact presentation can be reconstructed.
 */
export function buildPlan(stimuli, seed) {
  const rng = mulberry32(seed);
  const scenes = stimuli.scenes;
  const ids = scenes.map((s) => s.id);
  const locOf = Object.fromEntries(scenes.map((s) => [s.id, s.location]));
  const temporal = temporalPairs(stimuli);
  const rounds = stimuli.settings?.similarityRandomRounds ?? 1;
  const pages = [];
  const intro = (part) => pages.push({ id: `intro${part}`, type: "intro", part });

  // Part 1: every image appears in one random pair per round (never with the other view of
  // its own location), plus the two before/after pairs, unlabelled, in random order and side.
  intro(1);
  const used = new Set(temporal.map((t) => pairKey(t.before, t.after)));
  let trials = temporal.map((t) => ({ a: t.before, b: t.after, kind: "temporal" }));
  for (let r = 0; r < rounds; r++) {
    let pairs = null;
    for (let attempt = 0; attempt < 500 && !pairs; attempt++) {
      const order = shuffled(ids, rng);
      if (order.length % 2) order.push(order[Math.floor(rng() * (order.length - 1))]);
      const cand = [];
      const seen = new Set();
      for (let i = 0; i < order.length; i += 2) {
        const k = pairKey(order[i], order[i + 1]);
        if (order[i] === order[i + 1] || locOf[order[i]] === locOf[order[i + 1]] || used.has(k) || seen.has(k)) break;
        seen.add(k);
        cand.push({ a: order[i], b: order[i + 1], kind: "random" });
      }
      if (cand.length === order.length / 2) pairs = cand;
    }
    if (!pairs) break;
    pairs.forEach((p) => used.add(pairKey(p.a, p.b)));
    trials = trials.concat(pairs);
  }
  shuffled(trials, rng).forEach((t, i) => {
    const flip = rng() < 0.5;
    pages.push({ id: `A1.${pairKey(t.a, t.b)}`, type: "similarity", part: 1, trial: i + 1,
      left: flip ? t.b : t.a, right: flip ? t.a : t.b, kind: t.kind });
  });

  // Part 2 and Part 3: every image, independent random orders.
  intro(2);
  shuffled(ids, rng).forEach((s, i) => pages.push({ id: `B.${s}`, type: "describe", part: 2, trial: i + 1, scene: s }));
  intro(3);
  shuffled(ids, rng).forEach((s, i) => pages.push({ id: `C.${s}`, type: "qualities", part: 3, trial: i + 1, scene: s }));

  // Part 4: before/after pairs, earlier view always on the left.
  if (temporal.length) {
    intro(4);
    shuffled(temporal, rng).forEach((t, i) =>
      pages.push({ id: `D.${t.location}`, type: "change", part: 4, trial: i + 1, location: t.location, left: t.before, right: t.after }));
  }

  // Part 5: one view per location.
  intro(5);
  const view = stimuli.settings?.familiarityView === "before" ? "before" : "after";
  const locations = [...new Set(scenes.map((s) => s.location))];
  shuffled(locations, rng).forEach((loc, i) => {
    const sc = scenes.filter((s) => s.location === loc);
    const pick = sc.find((s) => s.time === view) || sc[0];
    pages.push({ id: `E.${loc}`, type: "familiarity", part: 5, trial: i + 1, location: loc, scene: pick.id });
  });

  pages.push({ id: "F", type: "form", part: 6, items: ["F3", "F4", "F6"] });
  pages.push({ id: "G", type: "form", part: 7, items: ["G1", "G2", "G3", "G4", "G6", "G7", "G8", "G9"] });
  pages.push({ id: "H", type: "form", part: 8, items: ["H1", "H1_text", "H2"] });
  return pages;
}

/** Item keys answered on a page, with the item code and the target each refers to. */
export function pageItems(page) {
  switch (page.type) {
    case "similarity": return [{ key: page.id, code: "A1", target: pairKey(page.left, page.right) }];
    case "describe": return [{ key: `B1.${page.scene}`, code: "B1", target: page.scene }];
    case "qualities": return ["C1", "C10", "C13", "C14", "C17", "C18"].map((c) => ({ key: `${c}.${page.scene}`, code: c, target: page.scene }));
    case "change": return ["D1", "D3"].map((c) => ({ key: `${c}.${page.location}`, code: c, target: page.location }));
    case "familiarity": return [{ key: `E2.${page.location}`, code: "E2", target: page.location }];
    case "form": return page.items.map((c) => ({ key: c, code: c, target: null }));
    default: return [];
  }
}
