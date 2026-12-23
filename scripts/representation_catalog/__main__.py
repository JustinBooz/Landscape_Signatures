"""python -m scripts.representation_catalog --help"""
import argparse
import json
from pathlib import Path
from .catalog import DEFAULT_SOURCE, build_catalog, Catalog


def main():
    p = argparse.ArgumentParser(description='Read original landscape representations by canonical image identity.')
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('index', help='Build or resume a metadata-only identity index')
    b.add_argument('--source',type=Path,default=DEFAULT_SOURCE); b.add_argument('--output',type=Path,required=True)
    b.add_argument('--max-shards',type=int)
    a = sub.add_parser('layers',help='Measure true layer features for 1..16 verified saved crops; run through the shared gate')
    a.add_argument('--catalog',type=Path,required=True)
    a.add_argument('--indices',type=int,nargs='+',required=True)
    a.add_argument('--crop-dir',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--threads',type=int,default=4)
    for name in ['inspect','export']:
        a = sub.add_parser(name)
        a.add_argument('--catalog',type=Path,required=True)
        a.add_argument('--bank-config',type=Path,help='Optional JSON path overrides for banks')
        a.add_argument('--layer-dir',type=Path,help='Optional receipt-verified exact-crop layer measurements')
        a.add_argument('--indices',type=int,nargs='+')
        a.add_argument('--limit',type=int,default=32)
        a.add_argument('--source',help='Optional source filter for default ordered selection')
        a.add_argument('--scene-stream-mib',type=int,default=0,
                       help='Explicit one-pass compressed scene-CSR read budget for selected rows; larger reads use the shared gate')
        if name == 'export':
            a.add_argument('--output',type=Path,required=True)
            a.add_argument('--max-mib',type=int,default=256)
    args = p.parse_args()
    if args.command == 'index':
        result = build_catalog(args.source,args.output,args.max_shards)
    elif args.command == 'layers':
        from .layers import measure_rows
        rec = measure_rows(args.catalog,args.indices,args.crop_dir,args.output,args.threads)
        result = {k:v for k,v in rec.items() if k != 'records'}
        result['checks'] = [r['checks'] for r in rec['records']]
    else:
        from .reader import RepresentationReader, separate_arrays
        if args.scene_stream_mib < 0 or args.scene_stream_mib > 16384:
            p.error('--scene-stream-mib must be between 0 and 16384')
        config = json.loads(args.bank_config.read_text()) if args.bank_config else None
        with RepresentationReader(args.catalog, config, args.layer_dir) as reader:
            indices = args.indices or reader.catalog.select(args.limit, args.source)
            if not indices or len(indices) > 1024 or len(set(indices)) != len(indices):
                p.error("Select 1 to 1024 distinct indexed images")
            if args.scene_stream_mib:
                reader.banks.prefetch_scene_rows(indices,max_stream_bytes=args.scene_stream_mib << 20)
            if args.command == 'export':
                result = reader.export(indices,args.output,args.max_mib << 20)
            else:
                result = [separate_arrays(reader.read_image(global_index=i))[0] for i in indices]
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
