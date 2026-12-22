"""Render the built site (webapp/dist) in headless Chromium, drive every view and
dynamic panel, and report every em-dash a visitor could see.

Used for the 2026-09-17 em-dash scrub (142 visible occurrences -> 0).

usage: python _scan_rendered_text.py <report.json> [needle]   (needle defaults to the em-dash)
       build first: bash _build_dist.sh
"""
import functools, http.server, json, os, socket, sys, threading, time
from playwright.sync_api import sync_playwright

DIST = "/home/jubooz/landscape_signatures/webapp/dist"
if len(sys.argv) < 2:
    sys.exit(__doc__)
OUT = sys.argv[1]
ED = sys.argv[2] if len(sys.argv) > 2 else "\u2014"


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    h = functools.partial(Quiet, directory=DIST)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


SCAN_JS = r"""([root, ED]) => {
  const out = [];
  const r = root ? document.querySelector(root) : document.documentElement;
  if (!r) return out;
  const w = document.createTreeWalker(r, NodeFilter.SHOW_TEXT);
  let n;
  while ((n = w.nextNode())) {
    const t = n.nodeValue;
    if (t.includes(ED)) {
      const el = n.parentElement;
      if (el && (el.tagName === "SCRIPT" || el.tagName === "STYLE")) continue;
      const i = t.indexOf(ED);
      out.push({ where: "text", tag: el ? el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.className && typeof el.className === "string" ? "." + el.className.split(" ")[0] : "") : "?",
                 ctx: t.slice(Math.max(0, i - 60), i + 50).replace(/\s+/g, " ") });
    }
  }
  for (const el of r.querySelectorAll("*")) {
    for (const a of ["title", "alt", "aria-label", "placeholder", "value", "content", "data-tip"]) {
      const v = el.getAttribute && el.getAttribute(a);
      if (v && v.includes(ED)) out.push({ where: "@" + a, tag: el.tagName.toLowerCase(), ctx: v.slice(0, 120) });
    }
  }
  if (!root && document.title.includes(ED)) out.push({ where: "document.title", tag: "title", ctx: document.title });
  return out;
}"""


def main():
    srv, base = serve()
    report = {"needle": ED, "hits": {}, "console_errors": [], "page_errors": [], "checks": {}}

    def record(step, hits):
        uniq, seen = [], set()
        for h in hits:
            k = (h["where"], h["tag"], h["ctx"])
            if k not in seen:
                seen.add(k); uniq.append(h)
        if uniq:
            report["hits"][step] = uniq

    with sync_playwright() as p:
        br = p.chromium.launch(headless=True, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = br.new_page(viewport={"width": 1440, "height": 950})
        pg.on("console", lambda m: m.type == "error" and report["console_errors"].append(m.text[:300]))
        pg.on("pageerror", lambda e: report["page_errors"].append(str(e)[:300]))

        def settle(ms=900):
            try:
                pg.wait_for_load_state("networkidle", timeout=15000)
            except Exception:
                pass
            pg.wait_for_timeout(ms)

        pg.goto(base + "/#/finding"); settle(2500)
        for v in ["finding", "manifold", "atlas", "communities", "evidence", "predict", "docs"]:
            pg.evaluate(f"location.hash = '#/{v}'"); settle(1800)
            record(f"view:{v}", pg.evaluate(SCAN_JS, [None, ED]))

        # Evidence: the verdict cell must still show just the first part of the verdict
        pg.evaluate("location.hash = '#/evidence'"); settle(1500)
        report["checks"]["verdict_cell"] = pg.evaluate("""() => { const th = [...document.querySelectorAll('#ev-instruments th')].find(x => x.textContent.trim() === 'Verdict'); return th ? th.nextElementSibling.textContent.trim() : null; }""")

        # Atlas: every non-point layer alone, then two together
        pg.evaluate("location.hash = '#/atlas'"); settle(2500)
        boxes = pg.eval_on_selector_all("#atlas-rail input[data-kind]", "els => els.map(e => [e.dataset.kind, e.dataset.id])")
        boxes = [b for b in boxes if b[0] != "pts"]
        report["checks"]["atlas_layers_tested"] = len(boxes)
        for kind, lid in boxes:
            pg.evaluate("""([k, i]) => {
                for (const b of document.querySelectorAll('#atlas-rail input[data-kind]')) {
                  const want = b.dataset.kind === k && b.dataset.id === i;
                  if (b.checked !== want) { b.checked = want; b.dispatchEvent(new Event('change', {bubbles: true})); }
                }}""", [kind, lid])
            pg.wait_for_timeout(350)
            record(f"atlas:{kind}:{lid}", pg.evaluate(SCAN_JS, ["#view-atlas", ED]) or pg.evaluate(SCAN_JS, [None, ED]))
        if len(boxes) >= 2:
            pg.evaluate("""() => { const bs = [...document.querySelectorAll('#atlas-rail input[data-kind]')].filter(b => b.dataset.kind !== 'pts').slice(0, 2);
                                  for (const b of bs) { if (!b.checked) { b.checked = true; b.dispatchEvent(new Event('change', {bubbles: true})); } } }""")
            pg.wait_for_timeout(600)
            report["checks"]["atlas_multi_tag"] = pg.evaluate("() => document.querySelector('#atlas-plate-tag')?.textContent")
            record("atlas:multi", pg.evaluate(SCAN_JS, [None, ED]))

        # Axis detail cards list communities as buttons; also exercised through the atlas loop above.
        # Communities: every row
        pg.evaluate("location.hash = '#/communities'"); settle(2000)
        photos = pg.query_selector("#comm-photos")
        if photos and photos.is_checked():
            photos.uncheck(); pg.wait_for_timeout(500)
        n_rows = pg.eval_on_selector_all("#comm-list .comm-row", "els => els.length")
        report["checks"]["community_rows_tested"] = n_rows
        for i in range(n_rows):
            pg.evaluate(f"document.querySelectorAll('#comm-list .comm-row')[{i}].click()")
            pg.wait_for_timeout(120)
            record(f"community-row:{i}", pg.evaluate(SCAN_JS, [None, ED]))

        # Docs: every document
        pg.evaluate("location.hash = '#/docs'"); settle(1500)
        docs = pg.eval_on_selector_all("#doc-pick [data-doc]", "els => els.map(e => e.dataset.doc)")
        report["checks"]["docs_tested"] = docs
        for d in docs:
            pg.click(f"#doc-pick [data-doc='{d}']"); pg.wait_for_timeout(700)
            record(f"doc:{d}", pg.evaluate(SCAN_JS, [None, ED]))

        # Predict: upload a photo while the GPU tunnel is down -> the failure message path
        pg.evaluate("location.hash = '#/predict'"); settle(1500)
        strip = sorted(os.listdir(os.path.join(DIST, "data", "strip")))
        if strip and pg.query_selector("#pred-file"):
            pg.set_input_files("#pred-file", os.path.join(DIST, "data", "strip", strip[0]))
            pg.wait_for_timeout(9000)
            report["checks"]["predict_note"] = pg.evaluate("() => document.querySelector('#pred-note')?.textContent")
            record("predict:after-upload", pg.evaluate(SCAN_JS, [None, ED]))

        # Map click on the atlas to open the trace card (placeholders for missing values live there)
        pg.evaluate("location.hash = '#/atlas'"); settle(1500)
        cv = pg.query_selector("#view-atlas canvas") or pg.query_selector("canvas")
        if cv:
            bb = cv.bounding_box()
            if bb:
                for fx, fy in [(0.5, 0.5), (0.35, 0.55), (0.62, 0.42)]:
                    pg.mouse.move(bb["x"] + bb["width"] * fx, bb["y"] + bb["height"] * fy); pg.wait_for_timeout(400)
                    record(f"atlas-hover:{fx},{fy}", pg.evaluate(SCAN_JS, [None, ED]))
                    pg.mouse.click(bb["x"] + bb["width"] * fx, bb["y"] + bb["height"] * fy); pg.wait_for_timeout(1200)
                    record(f"atlas-click:{fx},{fy}", pg.evaluate(SCAN_JS, [None, ED]))

        # the standalone 3-D page
        pg.goto(base + "/field3d.html"); settle(4000)
        record("field3d", pg.evaluate(SCAN_JS, [None, ED]))
        br.close()
    srv.shutdown()

    report["n_steps_with_hits"] = len(report["hits"])
    uniq = {(h["where"], h["ctx"]) for hs in report["hits"].values() for h in hs}
    report["n_unique_hits"] = len(uniq)
    out = OUT
    json.dump(report, open(out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in ["n_steps_with_hits", "n_unique_hits", "checks"]}, ensure_ascii=False, indent=1))
    print(f"console errors: {len(report['console_errors'])}, page errors: {len(report['page_errors'])}")
    print("wrote", out)


main()
