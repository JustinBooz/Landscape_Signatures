#!/usr/bin/env python3
"""Record exact visual review decisions without modifying the search or old rules."""
import json
from pathlib import Path
OUT=Path('/home/jubooz/landscape_signatures/outputs/human_study_20261001/option_c_expansion_20261015')
notes={
33959:('not_preferred','Field/woodland road with distant farm and low industrial building; weak fit to requested urban/periurban emphasis.'),
184136:('not_preferred','Open fields, road and transmission lines; rural rather than requested settlement-edge variant.'),
184137:('not_preferred','Nearly the same field-road site as 184136; rural, not an additional urban/periurban option.'),
261804:('include','Village edge with houses, farm buildings and open land; a settlement-edge alternative for Kemmental. Roadside recording requires reconnaissance.'),
336249:('include','Detached housing, gardens and paddocks at the settlement edge; a periurban/rural-edge alternative for Kemmental, not dense urban morphology.'),
404345:('not_preferred','Alpine valley meadow and farm buildings; not a replacement for the requested periurban character.'),
456823:('not_preferred','Agricultural road and aggregate/industrial activity; does not strengthen the requested residential edge contrast.'),
796915:('not_preferred','Mountain hamlet and farm landscape; not the intended urban/periurban replacement.'),
798786:('role_failure','Crop-field track and distant settlement; cannot replace the photographed urban role despite its provisional proxy flag.'),
828270:('not_preferred','Fields and farm-access road, not the intended settlement-edge replacement.'),
850228:('include','Urban residential edge with apartment building, garages, older house and mature trees. Delivery van and pedestrian are visible. Exact point resembles a private drive; mapped path 40 m away does not establish access.'),
972288:('not_preferred','Urban street, but a red vehicle and strong close-range motion distortion obscure multiple views; lower priority for this discussion, not a new national exclusion.'),
1085279:('not_preferred','Apartment surroundings beside a railway wall, but two views are dominated by near garages and blank wall; lower priority for the requested scene character.'),
1209502:('not_preferred','Open agricultural road with fields; does not retain the requested periurban character.'),
1268353:('not_preferred','Wooded path next to low industrial buildings; weak replacement for residential periurban character.'),
1383358:('include','Urban courtyard/access street with apartment buildings, walls and trees. Scaffolding and possible private access are explicit limitations.'),
1444482:('include','Urban boulevard with a large block, street trees, pavements and cars. Traffic, pedestrians and a visible high-visibility vest may attract attention.'),
1495833:('include','Urban residential street with apartment facades, gardens, parked cars and a junction. Scaffolding and a tram/traffic view remain capture influences.')}
photos=json.loads((OUT/'C_ALTERNATIVE_PHOTOS.json').read_text());assert set(notes)=={r['capture_id'] for r in photos['records']}
rows=[]
for r in photos['records']:
 cid=r['capture_id'];status,note=notes[cid];rows.append(dict(capture_id=cid,decision=status,reason=note,exact_original_views=[v['global_index'] for v in r['photo']['views']],score=r['proposal']['score'],slot=r['proposal']['slot'],all_available_view_identities_verified=all(v['identity_status']=='identical' for v in r['photo']['views'])))
(OUT/'C_VISUAL_REVIEW.json').write_text(json.dumps(dict(complete=True,records=rows,scope='Eighteen exact four-view contact-sheet reviews. Preference decisions choose which conditional variants to display; they do not retroactively alter the full-database eligibility or claim exhaustive visual review. Six included variants each change exactly one scene and preserve C’s other five singles and both approved temporal pairs.'),indent=2))
print('REVIEWED',len(rows),'INCLUDED',sum(r['decision']=='include' for r in rows))
