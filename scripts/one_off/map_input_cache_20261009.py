"""Read original-path inputs from an independently verified immutable cache."""
from pathlib import Path
from functools import lru_cache
import json,os
@lru_cache(maxsize=1)
def receipt():
 root=os.environ.get('MAP_INPUT_CACHE')
 return json.loads((Path(root)/'READY.json').read_text()) if root else None
def input_path(source):
 r=receipt()
 if r is None:return source
 entry=r['files'][str(Path(source).absolute())]
 destination=Path(entry['destination'])
 stat=destination.stat()
 assert stat.st_size==entry['bytes'] and stat.st_mtime_ns==entry['destination_mtime_ns']
 return destination
