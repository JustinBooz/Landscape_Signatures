#!/usr/bin/env python3
"""Regenerate the quick-view plain-text twin of the consolidated results report.
Strips markdown emphasis/code, converts headers to underlined plain lines, and
re-aligns pipe tables into monospace columns. Run on every refresh of the .md so
the .txt stays a living document too. Usage: python3 graph_pipeline/_md2txt.py"""
import re

SRC = "/home/jubooz/landscape_signatures/v1/LANDSCAPE_SIGNATURES_RESULTS.md"
DST = "/home/jubooz/landscape_signatures/v1/LANDSCAPE_SIGNATURES_RESULTS.txt"

text = open(SRC, encoding="utf-8").read()
# Strip inline markup across the WHOLE doc (DOTALL) so wrapped **bold**/*italic* are caught
text = re.sub(r'\*\*(.+?)\*\*', r'\1', text, flags=re.DOTALL)
text = re.sub(r'`([^`]+?)`', r'\1', text)
text = re.sub(r'(?<![\*\w])\*(?!\s)(.+?)(?<!\s)\*(?![\*\w])', r'\1', text, flags=re.DOTALL)
lines = text.split("\n")


def flush_table(buf, out):
    rows = []
    for ln in buf:
        cells = [c.strip() for c in ln.strip().strip('|').split('|')]
        if all(re.fullmatch(r':?-{2,}:?', (c or '-')) for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    for r in rows:
        r += [""] * (ncol - len(r))
    widths = [max(len(r[i]) for r in rows) for i in range(ncol)]
    def fmt(r):
        return ("  " + "   ".join(r[i].ljust(widths[i]) for i in range(ncol))).rstrip()
    out.append(fmt(rows[0]))
    out.append(("  " + "   ".join("-" * widths[i] for i in range(ncol))).rstrip())
    for r in rows[1:]:
        out.append(fmt(r))


out, tbl = [], []
for line in lines:
    if line.lstrip().startswith("|") and line.strip().endswith("|"):
        tbl.append(line); continue
    if tbl:
        flush_table(tbl, out); tbl = []
    m = re.match(r'^(#{1,6})\s+(.*)', line)
    if m:
        lvl, txt = len(m.group(1)), m.group(2).strip()
        out.append("")
        if lvl == 1:
            out.append(txt); out.append("=" * min(len(txt), 78))
        elif lvl == 2:
            out.append(txt); out.append("-" * min(len(txt), 78))
        else:
            out.append(txt + ":")
        continue
    if line.strip() == "---":
        out.append("-" * 78); continue
    if line.startswith("> "):
        out.append(line[2:]); continue
    if line.strip() == ">":
        out.append(""); continue
    out.append(line)
if tbl:
    flush_table(tbl, out)

result = "\n".join(out).rstrip() + "\n"
open(DST, "w", encoding="utf-8").write(result)
print(f"[ok] {DST}: {len(result)} bytes, {result.count(chr(10))} lines, "
      f"residual **={result.count('**')} `={result.count('`')}")
