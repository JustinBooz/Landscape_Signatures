"""Support/duplication report for completed local inputs; no outcome/model reads."""
import argparse
from pathlib import Path
import json
import pandas as pd
from common import sha,save_json


def report(preparation,images,out):
    receipt=json.loads((images/'images.json').read_text())
    if receipt['status']!='image_payload_complete':raise ValueError('pixel preparation incomplete')
    if sha(images/'images.parquet')!=receipt['files']['images.parquet']['sha256']:
        raise ValueError('image manifest changed')
    columns=['observation_id','generation','source','provider','pixel_sha256','jpeg_sha256',
             'pixel_status','source_capture_group','recorded_sequence_group','captured_at',
             'camera_make','camera_model','fov_source','stored_hfov_deg','coordinate_source',
             'historical_mask_eligible','reference_pixel_sha256']
    frame=pd.read_parquet(images/'images.parquet',columns=columns)
    if frame.observation_id.duplicated().any():raise ValueError('observation identity repeated')
    good=frame[frame.pixel_status.eq('decoded')]
    date=pd.to_datetime(frame.captured_at,errors='coerce',utc=True,format='mixed')
    native=good[good.generation.eq('native_corpus')]
    if not native.pixel_sha256.eq(native.reference_pixel_sha256).all():raise ValueError('native pixels changed')
    rows=[]
    for (generation,source),group in frame.groupby(['generation','source'],sort=True):
        usable=group[group.pixel_status.eq('decoded')]
        rows.append(dict(generation=generation,source=source,renditions=len(group),
            decoded=len(usable),unique_pixels=usable.pixel_sha256.nunique(),
            capture_keys=group.source_capture_group.nunique(),
            recorded_sequence_rows=int(group.recorded_sequence_group.notna().sum()),
            dated_rows=int(date.loc[group.index].notna().sum()),camera_model_rows=int(group.camera_model.notna().sum()),
            fov_rows=int(group.stored_hfov_deg.notna().sum())))
    dup=good[good.pixel_sha256.duplicated(keep=False)]
    mixed_generations=int((dup.groupby('pixel_sha256').generation.nunique()>1).sum())
    date=date.loc[good.index]
    apple=good[good.provider.eq('apple')]
    rec=dict(status='input_support_report_complete',
        binding=dict(images=sha(images/'images.json'),archive_index=sha(preparation/'archive_index.json'),
                     code=sha(Path(__file__))),
        selected_renditions=len(frame),decoded=len(good),unique_pixels=good.pixel_sha256.nunique(),
        duplicate_pixel_groups=dup.pixel_sha256.nunique(),duplicate_pixel_renditions=len(good)-good.pixel_sha256.nunique(),
        duplicate_groups_across_generations=mixed_generations,native_pixel_matches=len(native),
        decoded_native_all_historical_mask_eligible=bool(native.historical_mask_eligible.all()),
        by_source=rows,dated_rows=int(date.notna().sum()),
        years={str(int(k)):int(v) for k,v in date.dt.year.dropna().value_counts().sort_index().items()},
        apple_years={str(int(k)):int(v) for k,v in date.loc[apple.index].dt.year.dropna().value_counts().sort_index().items()},
        fov_provenance={str(k):int(v) for k,v in good.fov_source.value_counts(dropna=False).items()},
        coordinate_provenance={str(k):int(v) for k,v in good.coordinate_source.value_counts(dropna=False).items()},
        capture_keys_are_not_independent_capture_count=True,
        teacher_ready_population='not_yet_known: new masks and final deduplication outstanding',
        empirical_validation='not_run',human_validation='not_run')
    save_json(out,rec)
    print(json.dumps({k:rec[k] for k in ('decoded','unique_pixels','duplicate_pixel_renditions','native_pixel_matches','apple_years')}))
    return rec


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preparation',type=Path,required=True)
    ap.add_argument('--images',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();report(a.preparation,a.images,a.out)
