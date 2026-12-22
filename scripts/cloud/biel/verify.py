"""Verify the entire transferred bundle before using a paid GPU."""
import argparse
from pathlib import Path
from common import verified_manifest

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle', type=Path)
    a = ap.parse_args()
    m = verified_manifest(a.bundle, full=True)
    print(f"verified {len(m['files'])} files / {sum(x['bytes'] for x in m['files'].values()):,} bytes")
