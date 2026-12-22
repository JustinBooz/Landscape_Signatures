#!/usr/bin/env python3
"""Additional Aqua Viva availability probes; location uncertainty is explicit."""
import json
import human_study_expansion_20261015 as E
defs=[
 dict(site='talent_st_barthelemy',label='Talent, Saint-Barthelemy mill area',lat=46.63911056518555,lon=6.602732181549072,start_year=2022,end_year=2022,origin='Aqua Viva names St Barthelemy; official swisstopo Le Moulin gazetteer point is a query centre, not a verified weir coordinate',url='https://aqua-viva.ch/de/medien?catid=15&id=559%3Afluss-frei&view=article'),
 dict(site='altbach_dietlikon',label='Altbach, Dietlikon',lat=47.423038482666016,lon=8.622708320617676,start_year=2025,end_year=2025,origin='Aqua Viva 2025 report identifies Dietlikon; official river gazetteer centroid is a query centre, not a verified weir coordinate',url='https://naturundmensch.ch/images/downloads/jahresbericht-2025-aqua-viva.pdf')]
for d in defs:d['e'],d['n']=E.M.TR.transform(d['lon'],d['lat']);d['project_footprint_verified']=False
E.M.dump(E.DATA/'river_extra_seeds.json',defs)
E.save('RIVER_EXTRA_SEEDS.json',dict(records=defs,scope='Additional metadata availability. No project-camera inclusion may be inferred from these approximate centres.'))
E.query('river_extra')
