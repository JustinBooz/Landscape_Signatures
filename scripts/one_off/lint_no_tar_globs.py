"""lint_no_tar_globs — the structural guarantee against the tar mix-up (audits 2026-08-29, F16).

Fails (exit 1) if any .py/.sh under scripts/, graph_pipeline/ or v2/ globs for tars or names a
tar root directly, unless the file is in config/tar_reader_allowlist.yaml WITH a reason. Every
reader of corpus frames must resolve through graph_pipeline/corpus_tars.py, which verifies the
tar's identity against the embeddings' own extraction record at open time.
Run: python scripts/one_off/lint_no_tar_globs.py   (pre-commit hook + driver lint stages)
"""
import os
import re
import sys

import yaml

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAT = re.compile(r"\*\.tar\b|TAR_ROOTS|native_corrected|corrected_crops|expansion_crops|v2_offload/corrected")
SCAN = ("scripts", "graph_pipeline", "v2")
SKIP_DIRS = {"legacy", "archive", "__pycache__", "outputs", "outputs_synthetic", "git-hooks"}


def main():
    allow = yaml.safe_load(open(os.path.join(R, "config/tar_reader_allowlist.yaml")))["allow"]
    bad = []
    for top in SCAN:
        for d, dirs, files in os.walk(os.path.join(R, top)):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith("outputs")]
            for f in files:
                if not f.endswith((".py", ".sh")):
                    continue
                rel = os.path.relpath(os.path.join(d, f), R)
                if rel in allow or rel == "scripts/one_off/lint_no_tar_globs.py":
                    continue
                try:
                    txt = open(os.path.join(d, f), errors="ignore").read()
                except OSError:
                    continue
                hits = [i + 1 for i, l in enumerate(txt.split("\n")) if PAT.search(l) and not l.lstrip().startswith("#")]
                if hits:
                    bad.append((rel, hits[:5]))
    if bad:
        print("[lint_no_tar_globs] FAIL — corpus tars must be read through graph_pipeline/corpus_tars.py "
              "(resolve / resolve_basename / open_tar). Offenders (file: lines):")
        for rel, hits in bad:
            print(f"  {rel}: {hits}")
        print("Add to config/tar_reader_allowlist.yaml ONLY with a reason (producer / frozen legacy).")
        return 1
    print(f"[lint_no_tar_globs] OK — no unsanctioned tar globs or root paths ({len(allow)} allowlisted files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
