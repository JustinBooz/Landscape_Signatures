"""Verify the authorized /tool release against its exact package and preserved site."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/human_study_20261001/full_database_sets_20261014'
STAGE = ROOT / 'v2_data/cloudflare_main_v2_20261008'
BASE = 'https://landscape-signatures.com/'
package = json.loads((OUT / 'WEBSITE_PACKAGE_FINAL_RECEIPT.json').read_text())
expected = {'tool/' + name: digest for name, digest in package['files'].items()}
expected['tool/BUILD.json'] = sha256((STAGE / 'tool/BUILD.json').read_bytes()).hexdigest()
for name in ['index.html', 'site.css', 'site.js', 'release.json', 'archive/v1/index.html']:
    expected[name] = sha256((STAGE / name).read_bytes()).hexdigest()

def check(item):
    path, digest = item
    with tempfile.TemporaryDirectory(prefix='study-live-') as tmp:
        body, header = Path(tmp)/'body', Path(tmp)/'header'
        info = json.loads(subprocess.check_output([
            'curl', '-fsSL', '--max-time', '90', '-H', 'Cache-Control: no-cache',
            '-D', str(header), '-o', str(body), '-w', '%{json}', BASE+path], text=True))
        data = body.read_bytes()
        headers = dict(line.split(': ', 1) for line in header.read_text().lower().splitlines() if ': ' in line)
        actual = sha256(data).hexdigest()
        return dict(path=path, status=info['http_code'], bytes=len(data), sha256=actual,
                    expected_sha256=digest, matches=actual == digest,
                    content_type=headers.get('content-type'),
                    cache_control=headers.get('cache-control'),
                    robots=headers.get('x-robots-tag'))

with ThreadPoolExecutor(max_workers=4) as pool:
    records = list(pool.map(check, expected.items()))
route = check(('tool', package['files']['index.html']))
payload = json.loads((STAGE / 'tool/selection.json').read_text())
result = dict(at=datetime.now(timezone.utc).isoformat(),
              passed=all(r['matches'] and r['status'] == 200 for r in records) and route['matches'],
              public_url=BASE+'tool', deployment='https://80a0c673.swiss-landscape-signatures.pages.dev',
              package_sha256=sha256((OUT/'WEBSITE_PACKAGE_FINAL_RECEIPT.json').read_bytes()).hexdigest(),
              route=route, media_verified=sum(r['path'].startswith('tool/media/') for r in records),
              records=records)
(OUT/'LIVE_HTTP_VERIFICATION.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k != 'records'}, indent=2))
assert result['passed'], 'Public bytes do not match the reviewed release'
