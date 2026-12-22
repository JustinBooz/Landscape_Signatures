"""Add the public site credit to standalone HTML pages in the Pages stage.

The SPA has its own footer in index.html. Its embedded pages hide this second
credit, while their direct URLs retain it. The frozen v1 archive is excluded.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


FOOTER = (
    '<footer class="ls-site-credit" data-site-credit>'
    '© <a href="https://justinbooz.com/" target="_blank" '
    'rel="noopener noreferrer">Justin Booz</a> 2026</footer>'
)
STYLE = """<style id="ls-site-credit-style">
html.ls-embedded .ls-site-credit{display:none!important}
.ls-site-credit{box-sizing:border-box;min-height:44px;padding:12px 3vw;
  display:flex;align-items:center;border-top:1px solid #303034;
  background:#000;color:#b7b7b7;font:12px/1.4 Areal,Arial,sans-serif}
.ls-site-credit a{color:#eee;text-decoration:none;margin:0 .28em}
.ls-site-credit a:hover,.ls-site-credit a:focus-visible{text-decoration:underline}
@media (min-width:781px){
  html:not(.ls-embedded) body:has(>.app){display:flex!important;
    flex-direction:column;height:100dvh;overflow:hidden}
  html:not(.ls-embedded) body:has(>.app)>.app{height:auto!important;
    min-height:0!important;flex:1 1 auto}
  html:not(.ls-embedded) body:has(>.app)>.ls-site-credit{flex:none}
}
</style><script>if(window.self!==window.top)document.documentElement.classList.add('ls-embedded')</script>"""


def _insert_before_last_tag(source: str, tag: str, addition: str) -> str | None:
    matches = list(re.finditer(rf"</{tag}\s*>", source, re.IGNORECASE))
    if not matches:
        return None
    match = matches[-1]
    return source[:match.start()] + addition + source[match.start():]


def apply_site_footer(stage: Path) -> dict[str, int]:
    """Credit every staged HTML document except the byte-preserved v1 archive."""
    changed = 0
    already = 0
    for page in sorted(stage.rglob('*.html')):
        relative = page.relative_to(stage)
        if relative.parts[:2] == ('archive', 'v1'):
            continue
        source = page.read_text(encoding='utf-8')
        if 'data-site-credit' in source:
            already += 1
            continue
        styled = _insert_before_last_tag(source, 'head', STYLE)
        if styled is None:
            doctype = re.match(r'\s*<!doctype[^>]*>', source, re.IGNORECASE)
            if doctype:
                styled = source[:doctype.end()] + STYLE + source[doctype.end():]
            else:
                styled = STYLE + source
        credited = _insert_before_last_tag(styled, 'body', FOOTER)
        if credited is None:
            credited = _insert_before_last_tag(styled, 'html', FOOTER)
        if credited is None:
            credited = styled + FOOTER
        page.write_text(credited, encoding='utf-8')
        changed += 1
    return {'standalone_pages_credited': changed, 'already_credited': already}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path, required=True)
    args = parser.parse_args()
    print(apply_site_footer(args.stage))
