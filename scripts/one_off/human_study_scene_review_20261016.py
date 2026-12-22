#!/usr/bin/env python3
"""Persist the completed human-visible review of all 32 exact contact sheets."""
import json,hashlib
from pathlib import Path
ROOT=Path('/home/jubooz/landscape_signatures');OUT=ROOT/'outputs/human_study_20261001/scene_alternatives_20261016'
# Labels describe the inspected photographs; no model-to-meaning inference.
# U urban residential; E settlement edge; A visibly Alpine setting; F forest; R other exterior.
notes='''
945321|U|Residential street, older houses, gardens and parked cars. A close blue car occupies one view.
850228|U|Apartment building, garages and mature trees at a residential access lane. Van, pedestrian and possible private access remain limitations.
1495833|U|Apartment street and junction with gardens and street trees. Scaffolding and near-ground motion distortion remain visible.
972288|X|A close red moving vehicle and severe stitching/motion distortion occupy several views; withheld from the usable alternative menu.
1444482|U|Urban boulevard, tall building and tree-lined pavement. Traffic, a pedestrian and a high-visibility vest are prominent.
1383358|U|Apartment courtyard and narrow access lane. Scaffolding, close walls and uncertain private access require attention.
1085279|U|Apartment access area beside a railway wall and garages. Several directions are dominated by blank walls; a qualified option.
1394085|U|Leafy residential street with detached houses, hedges and parked cars. Lower-rise urban fabric, not a dense commercial centre.
1160218|U|Apartment blocks, garages and shared lawns along an access road. Exact recording permission is unresolved.
1399328|U|Older residential street with gardens and enclosed front yards. Parked vehicles partly obstruct facades.
982181|U|Residential lane, houses and dense hedges. Localized provider blur and near-ground motion distortion reduce clarity.
1169921|U|Narrow residential lane with older houses, gardens and small front walls. Possible private/shared access.
972628|U|Low-rise housing street, hedges and parked cars. Vehicle distortion is visible in one direction.
829214|U|Tall apartment tower, low buildings and paved forecourt. Close facade and uncertain forecourt access.
1541228|U|Leafy residential street with apartment houses and gardens. Parked cars and near-ground motion distortion.
1321898|E|Low-rise street opening onto fields, with timber-clad buildings and parked cars. Settlement edge rather than dense urban morphology.
1211942|R|Village street, older buildings and a small square. Temporary roadworks are conspicuous.
1282493|E|Village-edge houses and farm buildings along a narrow lane. Open field margins appear beyond the buildings.
1275452|A,E|Mountain-valley settlement beside timber buildings, gardens and steep slopes. One view is mostly close facade.
1103694|E|Industrial or utility buildings meeting meadow and wooded foothills. Excavator and unfinished works are visible.
1037017|R|Open agricultural road, fields and a farm edge; a distant lake is visible. Not a photographed urban scene.
794309|F|Leafy woodland lane with enclosing tree canopy. Bright opening and motion distortion affect contrast.
1377795|A|Open Alpine valley meadow, wooded and rocky slopes, scattered buildings and roadside stone wall. Fresh asphalt is visible.
887147|A|Mountain farm approach with pastures and prominent Alpine peaks. Farm equipment, materials and access restrictions need checking.
1043991|A|Farmhouse and meadow enclosed by steep wooded and rocky mountain slopes. Strong sunlight and near-ground distortion.
1218619|A|Mountain-valley road and rocky slopes. Roadworks, trucks, cones and a caravan are prominent; qualified alternative.
1269844|F|Deciduous woodland lane with sunny openings. Strong sun flare and near-ground motion distortion.
1292445|R|Farm building and track through open fields. Agricultural service access, not a residential urban edge.
976814|R|Small rural hamlet, older buildings and meadows. Close facades dominate two directions.
1298871|R|Paved road through open pasture and conifer groups. Overcast lighting; no clear urban morphology.
358413|F|Woodland road opening toward fields, with a distant pedestrian. Forest enclosure is visible, not an indoor enclosure.
979202|R|Farm buildings, a narrow road and rolling pasture. Close barn facade and road-position constraints.
1085841|E|Detached housing, hedges and gardens along a residential lane. Walls and vegetation screen parts of the houses.
1209502|R|Straight farm road between crops and scattered trees. Agricultural view, not periurban despite a broad settlement context.
828270|R|Farm-road junction, open fields and scattered farm buildings. A restriction sign is visible.
404345|A|Steep Alpine valley, meadow, scattered farms and large electricity pylons. This is an inhabited infrastructure landscape, not pristine wilderness.
1268353|E|Low industrial buildings adjoining woodland and a narrow path. Industrial settlement edge, not a residential neighbourhood.
798786|R|Crop-field track with only distant settlement. Cannot establish photographed urban coverage.
796915|A|Mountain hamlet and pastures on slopes, with ridges visible. Farm infrastructure, flags and close walls are present.
1189575|R|Working farmyard with sheds, silos and wrapped bales; mountains in the distance. Active works and private service access are concerns.
1210530|R|Pasture road, shed and power lines. Open agricultural surroundings dominate.
1046758|E|Greenhouse and horticultural plots beside low buildings and a lane. A cultivated settlement fringe, not dense urban fabric.
964339|E|Detached houses and gardens along a low-rise residential street. One direction has only 38 of 64 retained model cells.
1021393|E|Modern terraced housing beside grass and planted plots. Blank concrete walls and garages occupy two directions.
837998|R|Open crop fields beside a narrow paved lane. A capture-platform marking is visible near the bottom.
1327586|R|Crop fields and an electrified railway beside a farm lane. Railway proximity is a recording constraint.
1538940|R|Open fields beside a straight farm lane, with distant settlement. No clear residential edge at the camera.
1271330|E|Paddocks, a house and a tree-lined lane at a settlement fringe. Horses/animals and private access need field checking.
246445|R|Rolling pasture, roadside houses and a hill road under cloud. Passing cars and road position constrain recording.
246463|R|Nearby alternative view of the Menznau hill road, pasture and houses. Similar scene to other Menznau captures.
186850|R|Hill road through pasture with scattered houses. Only two supported original views exist; full panorama is context only.
246464|R|Rolling pasture and hill road near Menznau, with distant settlement. Similar nearby viewpoint, not a new landscape type.
65604|E|Road entering a village from fields, with houses and power pylons. No confirmed safe stationary road-edge position.
150469|R|Agricultural road with farm sheds, fields and forest margins. Overcast sky and road-position constraints.
246446|R|Hill road, houses and rolling pasture near Menznau. Nearby variation on the same place.
150422|R|Open pasture, farm road and village skyline. The settlement is distant rather than surrounding the camera.
65484|E|Village approach road, fields, housing and overhead electricity infrastructure. Nearby to another retained approach view.
246356|R|Steeper pasture road and scattered farms near Menznau. Traffic and road curvature affect field recording.
372816|R|Farmhouses, hill road and open pasture. Passing car and a narrow roadside are visible.
372796|R|Nearby hill-road viewpoint with farms and pasture. Close passing car is prominent.
246465|R|Open rolling pasture and forested hills from a road near Menznau. Similar nearby view, not an independent new place.
119657|E|Paddocks and pasture at a housing edge, with a narrow lane. Horses and electric fencing are visible.
4237|R|Rolling meadow, orchards and a lane junction near a village. Restriction sign and distant settlement.
150164|R|Working farm approach with orchard and disturbed ground. Possible private access and ongoing works.
65545|E|Village-edge housing, gardens and open grass parcel. Road junction and temporary traffic sign remain visible.
456823|R|Agricultural road, fields and aggregate/industrial activity. Large roadside sign and excavator can attract attention.
261804|E|Village street meeting houses, farm buildings and open land. Roadside safety needs reconnaissance.
336249|E|Detached housing, gardens and paddocks at a settlement edge. A village/open-land contrast rather than dense urban fabric.
184137|R|Open fields, road and power lines near a bridge. Closely related to capture 184136.
184136|R|Adjacent field-road viewpoint with power lines and distant farms. Not counted as an independent kind of landscape.
33959|R|Field/woodland road with farm and low industrial buildings to one side. Open land dominates.
150365|R|Road through fields and woodland margins. Passing traffic and roadside position need checking.
246115|E|Roadside house at the fringe of fields and scattered settlement. Guardrails and road position constrain recording.
188114|R|Pasture road and wooded hills with distant houses. Municipal periurban classification is not visible residential morphology here.
212720|R|Road and path through fields toward distant settlement. Traffic is visible.
212721|R|Nearby continuation of the same field-road setting. Little additional landscape variety relative to 212720.
468638|R|Road, cultivated land, farm buildings and overhead cables. Vehicle close to the camera and distant hills.
31227|E|Low-rise houses with gardens beside a village-edge road. Open land appears between houses.
262143|E|Cultivated plots and a building at a settlement edge. Road occupies two directions; no dense urban fabric.
212719|R|Adjacent field-road viewpoint near 212720 and 212721. Distant housing, power lines and passing traffic.
1190628|F|Mixed woodland track. Near-ground motion distortion and a capture-platform seam are visible.
868102|F|Woodland track with dense understory. Strong near-ground motion distortion.
823495|A,F|Mountain meadow and wooded edge at Davos, with ridges visible. Near-ground distortion and farm access limits.
891752|F|Conifer woodland track with regular tree stems and sunlight. Near-ground distortion and a capture seam.
1242731|A,F|Alpine forest margin, meadow and mountain ridges near Bellaluna. Fencing and uneven track access require checking.
955478|A,F|Nearby Alpine forest-edge track with mountain ridges and open grass. Similar Bellaluna setting to 1242731.
1189070|F|Steep wooded track with dense vegetation and partial ridge view. Near-ground distortion; no clear open Alpine panorama.
844399|F|Conifer woodland track with dense understory. Strong peripheral motion distortion.
1128013|A,F|Paved forested mountain road with Alpine peaks visible in one direction. Road position and traffic exposure remain constraints.
1142453|F|Mixed woodland path with dappled light. Municipal periurban context does not make the visible scene urban.
953560|F|Conifer woodland track and dense ground vegetation. Near-ground motion distortion.
917456|F|Woodland path with dappled sunlight. Strong near-ground distortion and no visible residential edge.
1250921|F|Leafy woodland track with dense understory. Near-ground distortion; not visibly periurban.
1240559|F|Woodland slope and paved track with a bright opening. Close bank vegetation and near-ground distortion.
848798|F|Mixed woodland path with dappled light. Not visibly periurban despite municipal context.
908972|F|Woodland road on a slope under dappled light. Near-ground distortion and enclosed forest views.
'''
photos=json.loads((OUT/'PHOTOS.json').read_text());lookup={r['capture_id']:r for r in photos['records']}
rows=[]
for line in notes.strip().splitlines():
 cid,tags,note=line.split('|',2);cid=int(cid);r=lookup[cid];tags=tags.split(',')
 assert r['validation']['status']=='matched' and r['validation']['missing_views']==0
 rows.append(dict(capture_id=cid,tags=tags,include='X' not in tags,observation=note,original_view_ids=[v['global_index'] for v in r['photo']['views']],photo_identity_verified=True,alpine_basis='Visible mountain-valley, ridge or Alpine forest setting, checked against exact official municipality location; not a vegetation-zone or altitude-threshold claim.' if 'A' in tags else None))
assert len(rows)==96 and {r['capture_id'] for r in rows}==set(lookup)
out=dict(complete=True,records=rows,reviewed_contact_sheets=32,reviewed_captures=96,accepted=sum(r['include'] for r in rows),method='All four original views where present, two for capture 186850, inspected in 32 labelled contact sheets. Labels are visual review descriptions; source/support/access limitations remain. One severe vehicle-distortion capture withheld. No retrospective change to national eligibility.',labels={'U':'Urban residential or built street','E':'Housing, village or industrial settlement edge','A':'Visible Alpine setting','F':'Woodland','R':'Other exterior contrast','X':'Withheld for photographic limitation'},binding=hashlib.sha256((OUT/'PHOTOS.json').read_bytes()).hexdigest())
(OUT/'VISUAL_REVIEW.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print('REVIEW',out['accepted'],'included')
