#!/usr/bin/env python3
"""Render the comparison-led inventory from audited local receipts and explicit curation."""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/human_study_20261001/environmental_metadata_inventory_20261007'
DOC = ROOT/'v2/environmental_metadata_inventory_20261007.md'
def read(name): return json.loads((OUT/name).read_text())
def rel(p):
    try: return str(Path(p).relative_to(ROOT))
    except ValueError: return str(p)
def link(p, label=None):
    p=Path(p);p=p if p.is_absolute() else ROOT/p
    return f'[{label or p.name}](<{p}>)'
def cell(v): return str(v).replace('|',' / ').replace('\n',' ')

# A comparison is an estimand-oriented question, not a claim that matching is feasible.
comparisons = [
 ('C01','Built intensity','At comparable visual profiles, does the amount of development distinguish responses?', 'Building footprints and land-use cells; population is a separate dimension.'),
 ('C02','Grain and configuration','At comparable built coverage, do many small elements differ from a few large ones?', 'Footprint areas, spacing and streets; national 3D enclosure is not ready.'),
 ('C03','Construction history','At comparable intensity and grain, does construction period or temporal mixture distinguish responses?', 'GWR year/period/status; dates cannot identify architectural ideology.'),
 ('C04','Vegetation and management','At comparable development, do canopy, greenness and managed vegetation distinguish responses?', 'Forest, NDVI, municipal green and regional tree inventories have different supports.'),
 ('C05','Agricultural composition','At comparable rurality, do cultivation intensity and land-use mixture distinguish responses?', 'Arealstatistik, LABES agricultural diversity and masked intensity.'),
 ('C06','Terrain and openness','Do relief and terrain setting distinguish visually similar environments?', 'DEM elevation/slope/aspect; skyline and enclosure need additional derivation.'),
 ('C07','Water and access','Does water proximity differ from usable waterside access?', 'Rivers/lakes, classified walkable sections and network access to lakes.'),
 ('C08','Infrastructure and severance','Do transport proximity, fragmentation and pedestrian connectivity have different associations?', 'Road/rail geometry, fragments, paths and overhead infrastructure.'),
 ('C09','Activities and services','At comparable physical form, do everyday uses and service accessibility distinguish responses?', 'STATENT, 35 service-distance fields, use areas and amenity inventories.'),
 ('C10','Sprawl and remoteness','Can urban dispersion and remoteness be separated from local built intensity?', 'Municipal WUP, modeled travel minutes and local development outside zones.'),
 ('C11','Population and continuity','At comparable physical setting, does residential continuity or population composition distinguish responses?', 'STATPOP residence duration, prior residence, ages and households; context only.'),
 ('C12','Cultural recognition','At comparable visual structure, do heritage, historical routes and named places distinguish responses?', 'KGS, IVS, names and knowledge-base records; inventories measure recognition selectively.'),
 ('C13','Sensory exposure','At comparable visual profiles, do light or sound conditions distinguish responses?', 'Night radiance and local sound sensors; study-time audio remains unmeasured.'),
 ('C14','External evaluations','How do independently collected regional evaluations relate to the visual and physical descriptions?', 'LABES and Zürich surveys; no site-level attachment labels are established.'),
 ('C15','Landscape classifications','Does the learned variation cross or subdivide established landscape categories?', 'STL, agricultural, biogeographic and regional references; shared lineage matters.'),
 ('C16','Environmental information','At comparable physical context, do local visual variation and recurrence elsewhere distinguish responses?', 'Requires the new frozen model, support-aware place summaries and stated comparison populations.'),
 ('C17','Observation conditions','Could apparent environmental contrasts be explained by capture or field-recording conditions?', 'Source, dates, season, camera, views, masks, canonical coordinates and group identities.')
]
C={x[0]:dict(id=x[0],name=x[1],question=x[2],scope=x[3]) for x in comparisons}
records=[]
def add(id,name,comparison,status,fields,source,support,epoch,meaning,caution,**kw):
    records.append(dict(id=id,name=name,comparison=comparison,status=status,fields=fields,
                        source=source,support=support,epoch=epoch,meaning=meaning,caution=caution,**kw))

geo=read('geodata_completeness.json');lab=read('labes_completeness.json')
geo_specs=[
 ('road','C08',['nearest_road_distance_m','nearest_road_class'],'m / category; nearest road geometry','Distance and type of nearest mapped road; path types also occur.','Euclidean distance, not traffic, walkability, noise or network access.'),
 ('road_count','C08',['road_density_100m','road_density_250m'],'feature count in 100 / 250 m circles','Number of road geometries intersecting each circle.','Not road length per area. Counts depend on source segmentation; the two radii are correlated.'),
 ('rail','C08',['nearest_rail_distance_m'],'m; nearest line','Distance to mapped rail geometry.','Does not establish traffic, sound level or a crossing barrier at the viewpoint.'),
 ('station','C09',['nearest_station_distance_m','nearest_station_name'],'m / name; nearest mapped stop point','Distance to and name of the nearest TLM stop.','No service frequency or network route; name is an identifier, not an ordinal variable.'),
 ('water','C07',['nearest_river_distance_m','nearest_lake_distance_m','nearest_water_distance_m'],'m; nearest mapped geometry','River/lake distances; water is their minimum.','Three dependent descriptors. Proximity does not establish visibility or access.'),
 ('cover','C04',['landcover_class'],'category; nearest TLM cover polygon','Class of the nearest mapped land-cover geometry.','Not guaranteed to be the containing class; TLM coverage is not a complete urban land-use map.'),
 ('forest','C04',['nearest_forest_distance_m','in_forest'],'m / boolean; nearest forest polygon','Forest distance; in_forest is distance <25 m.','The boolean includes a 25 m buffer. Neither gives canopy fraction in the view.'),
 ('footprints','C01',['nearest_building_distance_m','building_density_100m','building_density_250m'],'m / intersecting-footprint count','Nearest footprint and counts intersecting 100 / 250 m circles.','Counts do not measure covered area, floor-area ratio or grain independently of density.'),
 ('gwr_distance','C03',['nearest_gwr_distance_m'],'m; nearest registry point','Distance to the registry record supplying all nearest-building attributes.','Point distance differs from footprint distance; the existing join does not filter GSTAT.'),
 ('year','C03',['nearest_building_year'],'year; one nearest registry building','Exact construction year when recorded.','40.03% missing; values reach 2040. Not a neighborhood construction-period mixture.'),
 ('height','C02',['nearest_building_floors','nearest_building_height_proxy_m'],'floors / m; one nearest registry building','Floors; height proxy is exactly 3 × floors.','48.42% missing. Proxy is not measured height and is algebraically redundant with floors.'),
 ('building_use','C09',['nearest_building_category','nearest_building_class','nearest_building_dwellings'],'GWR categories / class / recorded dwelling count','Use/category and dwellings for the nearest registry point.','Not neighborhood activity; dwelling count is 65.29% missing and observed minimum is 1.'),
 ('area','C02',['nearest_building_area_m2'],'m² ground area; one nearest registry building','GAREA for the nearest registry point.','Not total floor area or a footprint-size distribution. A nearest building may be far away.'),
 ('administrative','C15',['canton','municipality_name'],'names attached to nearest GWR point','Administrative labels copied from the nearest building record.','Not a containing-boundary join; use official polygon/BFS keys for administrative context.'),
 ('settlement','C10',['nearest_settlement_distance_m','nearest_settlement_name'],'m / name; nearest named settlement point','Distance to/name of a TLM settlement point.','Not distance to an urban boundary, density, or a complete urban-gradient indicator.'),
 ('terrain','C06',['elevation_m','slope_deg','aspect_deg'],'m elevation / degrees; DEM pixel and local stencil','Terrain elevation, local slope and circular aspect.','6.91% / 7.65% missing. Aspect is circular and unstable on flat terrain; slope is not visual enclosure.')
]
for group,cid,fields,support,meaning,caution in geo_specs:
    for f in fields:
        add(f,f,cid,'joined; full value scan',[f],geo['input']['path'],support,
            'TLM 2026; GWR 2026-05-04; DEM tile epochs vary by location',meaning,caution,
            completeness=geo['fields'][f],lineage=group)
assert {x['id'] for x in records}==set(geo['fields'])

lab_specs={
 '1':('C04','Forest class at sampled 100 m Arealstatistik location (0 or 100).','Percent-looking values are a point/class encoding, not a neighborhood forest percentage.'),
 '2':('C05','Latest agricultural area total assigned by one of six biogeoregions, thousand hectares.','Despite the column name, this is neither a local change rate nor site agricultural area.'),
 '2a':('C05','Municipal DURCHSCHNI field, currently labelled agricultural-use diversity in the join.','Semantic mismatch unresolved: the official protocol counts use classes, while DURCHSCHNI is fractional and reaches 102.56; a separate use-count layer has FREQUENCY. Do not use this column as diversity before resolving the field choice. Farms are assigned to their tax municipality, not necessarily the land location.'),
 '3':('C01','Binary settlement mask from selected NOAS04 codes.','Point mask, not development growth or neighborhood fraction; code-set validation precedes new interpretation.'),
 '4':('C08','Distance to a road or railway geometry from the LABES transport layer.','Column name says area/length; the stored measurement is distance in metres.'),
 '7':('C01','Binary sealing mask sampled at a 100 m location.','Zero can reflect mask/background behavior; no-null storage does not certify complete national semantic coverage.'),
 '8':('C10','Raster distance to buildings outside building zones, 12.5 m source grid.','Not a count or development rate; zone interiors are excluded in the source. Buildings/zones have distinct vintages.'),
 '9':('C08','Area of the fragment containing the location, km².','Not the regional effective-mesh statistic. Missingness is 40.09%; barriers and unmatched cells need separate reasons.'),
 '11a':('C07','National river-length change scalar, 21.5 km/year.','Constant across every row; no site-selection information.'),
 '11b':('C07','National standing-water change scalar, 0.6 ha/year.','Constant across every row; no site-selection information.'),
 '14':('C13','Night-light radiance, nominal 500 m source support.','Not visible daytime brightness or lighting at the study time; source conversion lineage must remain attached.'),
 '15':('C04','Binary class for land left to natural processes.','Management classification does not establish biodiversity, perceived naturalness or site greenness.'),
 '17a':('C05','Summer-pasture class at a 100 m statistical location (0 or 100).','Not neighborhood pasture percentage; shares require aggregation of valid class observations.'),
 '31a':('C07','Euclidean distance to a water section classified as freely walkable.','Neither a walking route nor confirmation that the recording position has legal/public access.'),
 '32':('C08','Infrastructure category sampled from a classified raster.','Specification says classes 1–4, but observed values include 0. Resolve background/zero before treating it as a class or ordered score.'),
 '35':('C08','Footpath/hiking-route density, m/km², assigned from source polygons.','A polygon/cell contextual density, not connectivity or route choice from a precise viewpoint.'),
 '36':('C10','Municipal weighted urban proliferation (WUP).','Broad sprawl context; not a local visible-form score or a measure of placelessness.'),
 'neu_2':('C10','Modeled remoteness in minutes.','Travel assumptions belong to the source model; neither Euclidean distance nor current access time is established.'),
 'neu_7':('C08','Distance to an overhead-line geometry.','No visibility, voltage/noise exposure or density measure is established.'),
 'neu_9':('C08','Distance to a wind installation.','No viewshed, sound dose or current operating state is established.'),
 'neu_12':('C05','Agricultural intensity raster, masked to NOAS04 agricultural classes.','56.35% missing includes out-of-domain land. Do not mean-impute nonagricultural locations or call this random missingness.'),
 'neu_12_raw':('C05','Unmasked version of the same intensity raster.','Includes source baseline values outside agriculture. Not an independent predictor or agricultural intensity everywhere.'),
 'neu_14_ndvi_input':('C04','2020 NDVI raster input to the urban-green indicator.','Vegetation reflectance index, not canopy height, species diversity or eye-level visible green.'),
 'neu_14':('C04','Municipal urban-green percentage.','Same municipality means the same context; cannot substitute for local or visible vegetation.'),
}
spec=read('labes_spec_snapshot.json')
raster_meta={x['path']:x for x in read('raster_metadata.json')}
for s in spec['indicators']:
    f=s['column_name'];iid=s['ind_id'];social=s['category']=='perception' or s['join_method'] in ['social_csv_municipality','social_csv_multihot']
    if not social:
        assert iid in lab_specs, (iid,f)
    if social:
        cid='C14';meaning=s['german_name']+'; survey-derived municipal summary with biogeoregion fallback.'
        caution='2020 respondents describe their surrounding landscape. Join averages are not participant outcomes, site judgments or independent observations for each image. Recover respondent counts, weights, dispersion and fallback flags.'
        if 'ind27_' in f:caution+=' Project composite averages survey components; it is not the learned model’s information content.'
        if 'neu17_' in f or 'neu18_' in f:caution+=' Pipe-delimited majority categories (>0.5), not an official continuous scalar; empty local categories can trigger fallback.'
    else:cid,meaning,caution=lab_specs[iid]
    raster=raster_meta.get(str(ROOT/s['source'].get('path','')))
    support=s['granularity']+'; '+str(s.get('value_unit'))
    if raster and 'resolution' in raster:
        support+='; raster cells '+str(raster['resolution'][0])+' × '+str(raster['resolution'][1])+' native CRS units'
    add(f,s['german_name'],cid,'joined; full value scan',[f],s['source'].get('path'),
        support,str(s.get('year_latest')),meaning,caution,
        completeness=lab['fields'][f],spec=s,raster_metadata=raster,lineage='LABES social 2020' if social else 'LABES '+iid)

# Raw sources: comparisons and limitations are curated; presence/schema comes from the fresh audit.
raw_specs={
 'gwr_regbl_bulk':('C03','National building/entrance/dwelling records; point keys EGID, EGRID, period GBAUP, year GBAUJ, status GSTAT, area GAREA, floors GASTW, dwelling and energy fields.','Building-level, August 2026 export','Newer than the May extract underlying joined fields. Energy codes describe systems, not measured consumption; footprints need a verified join.'),
 'statpop_hectare':('C11','2024 BBTOT; age/sex BBM*/BBW*; birth/nationality groups; municipal residence-duration BB41–46; previous-year residence BB51–56; household sizes HPTOT/HP01–06 and plausibility HPI.','100 m statistical cells, 2024','Counts 1–3 are published as 3; NOLOC records flag unlocated residents assigned to collection cells. Duration is in the municipality, not at the site; these are contextual population data.'),
 'statent_hectare':('C09','2023 establishments B08T, employment B08EMPT, FTE B08VZAT, sectors, NOGA divisions and establishment-size classes.','100 m statistical cells, 2023','Small hectare values are disclosure-classed at 4; use NOLOC companion and exact codebook. The held table does not provide 794 independently resolved activity types.'),
 'bfs_erreichbarkeit':('C09','35 D_* distances to shops, services, stops, forest, lakes, museums, swimming and other destinations; YEAR and POP_TOTAL.','Inhabited 100 m cells; 2011/2015/2018/2021 source years','Road-network shortest distances from cell centres, not pedestrian times. Network uses TLM 2023 and excludes footpaths; points >500 m from network are unrouteable. Some destination vintages differ.'),
 'bfs_erreichbarkeit_2018':('C09','An additional accessibility file with the same service-distance family; all 344,588 rows have YEAR=2018.','Inhabited 100 m cells; 2018 verified by full year scan','File has a .zip extension but contains valid delimited text. The main file also contains 344,588 rows for 2018; do not count it as independent evidence without a content/version comparison.'),
 'bfs_bildungsstand_hectare':('C11','Education groups for residents aged 25–64; COMPULSORY_C, SECONDARYII_C, TERTIARY_C, population counts, IMPUTATION.','Hectare, municipality and USPAT, 2023','Hectare fields are classed counts; preserve imputation. Education is context, not a measure of environmental quality or individual participants.'),
 'bfs_uspat_units':('C11','Statistical neighborhood boundaries/keys for aggregating context.','Submunicipal statistical areas; version requires source metadata','An aggregation scaffold, not a substantive environmental variable.'),
 'bfs_gemeindegrenzen':('C15','Official municipality boundaries and identifiers.','Municipal polygons; boundary vintage matters','Use containing geometry and historical-ID crosswalks; generalized borders may misassign edge locations.'),
 'swissnames3d':('C12','Named landscape features and settlement names with geometry/type.','National named features, 2026','Naming density reflects mapping conventions and language as well as cultural recognition; no unnamed=placeless inference.'),
 'kgs_inventar':('C12','Inventoried cultural properties with coordinates/categories.','Designated objects; national distribution','Formal designation is selective. Confirm held categories/version; separate local coverage from absence of heritage.'),
 'ivs_nat':('C12','Historical transport routes of national importance.','Routes and sections; source inventory','Designation and preservation are distinct from present-day accessibility. MDB may overlap the regional/local delivery.'),
 'ivs_reg_loc':('C12','Historical transport routes of regional/local importance.','Routes and sections; source inventory','Avoid double counting the shared MDB and national routes. Source coding/coverage must be retained.'),
 'bfs_referendum_commune':('C11','Municipality-level referendum results since 1960.','Municipality × vote × date','Political context, not an individual attitude or environmental condition; boundary harmonization and substantive vote selection required.'),
 'swissvotes':('C11','Vote topic/date/result metadata for interpreting referendum context.','National vote records','No site measurement by itself. Join to municipal results; arbitrary aggregation can manufacture an urbanity index.'),
 'zh_abstimmungen_seit1933':('C11','Zürich voting results and contextual political history.','Zürich reporting areas × vote','Regional supplement only; assess area and date changes before comparison.'),
 'oereb_access_points':('C01','Directory of cadastral restriction services.','Service endpoints','The JSON is an access directory, not acquired zoning/parcel attributes.'),
 'geodienste_service_matrix':('C01','Directory of geodata services and their availability.','Service endpoints','The JSON is not a national parcel or land-use dataset.'),
 'osm_switzerland':('C09','Road/path networks, POIs, amenity/use tags and mapped entrances.','National OSM snapshot; acquisition 2026-08-04','PBF is held but not decoded in this audit. Completeness and tag conventions vary; not a traffic-volume measurement.'),
 'zh_sitzbankkataster':('C09','Bench locations for opportunities to stop/rest.','Zürich municipal point inventory','Local maintenance inventory; visibility, availability and private benches are not fully represented.'),
 'zh_oeffentliche_beleuchtung':('C13','Public-lighting locations.','Zürich point inventory','Locations are not luminance, skyglow or operating state at the study time.'),
 'zh_baumhoehen_chm_2022':('C04','Intended 2022 canopy-height raster.','Zürich raster','Ledger says OK but its recorded TIFF is absent. No usable canopy-height file is established by this entry.'),
 'zh_gruenflaechen':('C04','Mapped green-space areas.','Zürich polygons','Management/use inventory, not necessarily all vegetation or eye-level visible green.'),
 'zh_baumkataster':('C04','Tree species/genus, planting year, crown diameter and geometry; crown layer.','Zürich municipal trees','Selective tree population; planting year is not always age. Duplicate representations require stable tree keys.'),
 'zh_bauminventar':('C04','Tree inventory and 3D representation.','Zürich trees, separate from Baumkataster','Reconcile overlap/coverage before merging. Geometry/schema presence does not certify all 3D attributes.'),
 'zh_spielplaetze':('C09','Playground locations and associated attributes.','Zürich public facilities','Two layers may describe the same facilities; count unique entities, not files.'),
 'zh_bevoelkerungsbefragung':('C14','Resident survey with years, districts/quarters, weights and coded questions; code list and questionnaire.','Zürich respondents / reporting areas','Item availability changes across waves. Derive area summaries with appropriate weights; no exact-site respondent linkage established.'),
 'ge_arbres_isoles':('C04','Isolated-tree inventory.','Geneva mapped trees','Regional coverage and inventory population; no assumption of nationwide completeness.'),
 'ge_mobilier_urbain':('C08','Regulated street furniture/marking inventory.','Geneva road-related objects','Do not equate the filename with an exhaustive amenity, seating or streetscape-quality inventory.'),
 'ge_cad_batiment_histo':('C03','EGID, construction/alteration/demolition years, period, height, levels and area.','Geneva historical cadastral building records','Historical includes changed/demolished records, not heritage status. Status/time filtering and duplicate EGIDs require checks.'),
 'ge_cad_bati_projet':('C03','Projected building geometries/attributes.','Geneva planned structures','Planned is not built at capture or visit date.'),
 'ge_cad_batiment_horsol':('C02','Above-ground building geometries/attributes.','Geneva cadastral buildings','Local precision supplement; spatial reconciliation with GWR/TLM is required.'),
 'ge_gmo_carrefour':('C08','Intersection geometry/inventory.','Geneva intersections','Not national traffic, pedestrian safety or crossing permeability.'),
 'wikidata_ch_geo_entities':('C12','Geolocated entities, type statements and German-Wikipedia sitelinks.','Mapped knowledge-base entities; acquired August 2026','Uneven editorial/language coverage; missing entries are not absent cultural meaning. Pageviews have not been acquired.'),
 'bs_schallpegel_measured':('C13','station_id, timestamp, value and station coordinates for measured sound.','Basel sensor locations × time','Confirm units, integration period and calibration before sound metrics; no national interpolated exposure field.'),
 'swissalti3d_05m':('C06','Terrain surface intended at 0.5 m.','Tile-dependent national product','Not acquired through this proxy ledger. Existing terrain sidecars remain available; local dem_cache is empty because enrichment deletes tiles after sampling.'),
 'swissalti3d_2m':('C06','Terrain surface intended at 2 m.','Tile-dependent national product','Not acquired through this ledger. DEM URL index exists; it is not a resident raster mosaic.'),
 'swisssurface3d_lidar':('C02','3D point clouds for height, enclosure and visibility.','Tile-dependent spatial product','No bulk delivery in this ledger; separate project LiDAR holdings are scoped below, not certified as a national candidate layer.'),
 'vhm_lfi_1m':('C04','Vegetation-height surface.','National product proposed in acquisition manifest','No delivery in this ledger; a national canopy-height predictor is not ready.'),
 'habitat_map_v1_1':('C04','Habitat classes.','National product proposed in acquisition manifest','No delivery in this ledger; greenness is not a substitute for biodiversity or habitat composition.'),
 'swissimage_10cm':('C04','Aerial imagery supporting overhead-cover mapping.','Tile-dependent orthophotos','No delivery in this ledger. Orthophotos would require measured features; image availability alone is not a site variable.'),
 'sonbase_noise':('C13','Modeled transport-noise exposure.','National modeled sound product','No delivery in this ledger; road distance and Basel sensors do not supply this measure.'),
 'av_parcels_bulk':('C02','Parcel geometry for parcel grain and subdivision.','Cantonal cadastral coverage','Deferred. Service directories do not establish a held, harmonized national parcel layer.'),
 'gemeindemonitoring':('C11','Municipal monitoring context.','Municipal, source/version unspecified in this audit','Deferred; no additional indicators should be treated as held on the basis of the manifest alone.'),
 'wikipedia_pageviews':('C12','Attention to named entities online.','Entity × time','Deferred; sitelinks are held, usage counts are not. Online attention is a selective cultural proxy.'),
 'swiss_sep':('C11','Socioeconomic-position index.','Source neighborhood support','Deferred; education is not an interchangeable income/deprivation index.'),
 'bfs_unclustered_hectare':('C11','Unclassed detailed statistical counts.','Restricted statistical cells','Deferred/not held. Published classed counts must not be treated as exact tiny-cell counts.'),
 'kgs_b_objects':('C12','Additional cultural-property inventory coverage.','Cantonal/category-specific objects','Deferred entry; inspect categories actually present in the held KGS export before declaring all B objects absent.'),
 'grundbuch_ownership':('C01','Land/building ownership and tenure.','Parcel/property records','Deferred/not held. GWR identifiers do not establish owner or participant tenure.')
}
holdings=read('proxy_holdings.json')
assert set(raw_specs)=={d['id'] for d in holdings}
for d in holdings:
    cid,meaning,support,caution=raw_specs[d['id']]
    present=[f for f in d['files'] if f['exists']]
    state='raw held; bounded schema inspection' if present else 'not held at recorded path'
    if d['id'] in ['oereb_access_points','geodienste_service_matrix']:state='directory only'
    add(d['id'],d['name'],cid,state,[],[f['path'] for f in d['files']],support,
        'See support/meaning and acquired_at; acquisition date is not observation date',meaning,caution,holding=d)

tlm=read('tlm_layers.json')
tlm_groups={
 'C01':['tlm_bauten_gebaeude_footprint'],
 'C04':['tlm_bb_bodenbedeckung','tlm_bb_einzelbaum','tlm_areale_schutzgebiet'],
 'C06':['tlm_bb_glamos'],
 'C07':['tlm_gewaesser_fliessgewaesser','tlm_gewaesser_stehendes_gewaesser','tlm_bauten_staubaute','tlm_oev_schifffahrt'],
 'C09':['tlm_areale_freizeitareal','tlm_areale_nutzungsareal','tlm_areale_nutzungsareal_schule','tlm_areale_schule','tlm_bauten_sportbaute_lin','tlm_bauten_sportbaute_ply','tlm_bauten_versorgungsbaute_pkt','tlm_oev_haltestelle'],
 'C12':['tlm_name_gelaendename','tlm_namen_flurname','tlm_namen_gebietsname','tlm_namen_name_pkt','tlm_namen_siedlungsname','tlm_namen_siedlungsname_zentrum'],
 'C08':['tlm_areale_verkehrsareal','tlm_bauten_leitung','tlm_bauten_leitung_stromtrasse','tlm_bauten_mauer','tlm_bauten_stromtrasse','tlm_bauten_verbauung','tlm_bauten_verkehrsbaute_lin','tlm_bauten_verkehrsbaute_ply','tlm_eo_einzelobjekt','tlm_oev_eisenbahn','tlm_oev_uebrige_bahn','tlm_strassen_aus_einfahrt','tlm_strassen_strasse','tlm_strassen_strasseninfo','tlm_strassen_strassenname','tlm_strassen_strassenname_strasse','tlm_strassen_strassenroute','tlm_strassen_strassenroute_strasse']}
tm={n:c for c,names in tlm_groups.items() for n in names}
assert set(tm)=={x['name'] for x in tlm['layers']}
for t in tlm['layers']:
    add(t['name'],t['name'],tm[t['name']],'raw layer; schema inspected',t['fields'],tlm['path'],
        'Native mapped feature or relation; join/aggregate to footprint','2026 edition; object update dates differ',
        'Mapped geometry/type/name/use attributes or a relation table; see exact schema.',
        'Check category codes, geometric coverage and topology. Feature creation/revision dates are not construction dates. Relation tables and parallel geometries do not add independent measurements.')

refs=[
 ('swiss_landscape_concept_2020','LKS 2020','Policy documents held','National policy categories/goals','Text-only policy instrument, no spatial partition to join.'),
 ('stl_landscape_typology','STL','Mapped national classes and special evaluations held','2010/2011 national polygons','38 named types plus residual lake class 39; related cantonal maps are not independent validations.'),
 ('agroscope_agri_landscape_types','Agricultural landscape types','Mapped typology and underlying analysis held','2009/2010 national agricultural setting','A multivariable typology, not an independent measure of each underlying component.'),
 ('biogeographic_regions_opal','Biogeographic and OPAL regions','Mapped regions held','National biogeographic/agricultural regions','Broad setting and policy/ecological classifications; distinguish the two families.'),
 ('cantonal_landscape_concepts','Cantonal landscape concepts','Mixed polygons and documents held','Regional; heterogeneous vintages','Coverage is uneven; some maps derive from STL. Inventory each applicable canton rather than use absence as a class.'),
 ('labes_survey_external_reports','LABES reports','Reports held; survey handled in C14','National/regional survey context','Reports are interpretation/method sources, not new independent respondent data.'),
 ('regional_landscape_quality_typologies','Regional landscape-quality projects','Regional documents and selected maps held','Agricultural project perimeters','Partial geographic coverage; policy/management classes with heterogeneous mapping.'),
 ('rodewald_2014_sl_catalogue','Rodewald / SL landscape catalogue','Catalogue and a mapped Fribourg application held','2014 catalogue; regional application','The typological catalogue is not a national GIS partition.'),
 ('van_strien_gret_regamey_2022','Van Strien and Grêt-Regamey typology','Mapped classification and paper held','National learned landscape classes, 2022 publication','Method/input overlap needs checking before calling it independent visual evidence.'),
 ('wsl_landscape_characterization_prototype','WSL landscape prototype','Local Zug maps and reference documentation','Zug pilot','Prototype is regional; no national class assignment or public-release status is inferred.')
]
for slug,name,status,support,caution in refs:
    p=ROOT/'geodata/reference_typologies'/slug
    add(slug,name,'C15',status,[],str(p),support,'See reference manifest per dataset',
        'External categories/context for comparison with learned visual variation.',caution,
        documentation=str(ROOT/'v2/landscape_reference_datasets_manifest.md'))

extras=[
 ('arealstatistik','National land-use grid','C05','raw held; header and all observation years scanned', ['RELI','E_COORD','N_COORD','GMDE_ID','GMDE_HISTID','FJ','METHOD25','REVISION25','AS_72','AS_27','AS_17','AS_4','LC_27','LC_6','LU_46','LU_10','LU_4'], 'geodata/external/arealstatistik/arealstatistik_2056.csv.zip', '4,129,071 statistical points on a 100 m lattice','Held FJ values 2013–2023; specification says 2018','Land-use/cover classes distinguish settlement, farmland, forest and other cover at the statistical points.','Held file is a mosaic of observation years, not a panel of historical class columns. Do not infer a change rate. Reconcile the source vintage with existing joins; rasterized cells are not cadastral polygons.'),
 ('gwr_local','Local GWR snapshot','C03','full building scan in preceding audit',['EGID','GSTAT','GBAUJ','GBAUP','GAREA','GEXPDAT'],'geodata/ch/gebaeude_batiment_edificio.csv','Building registry points','2026-05-04','Existing-status buildings have much better period than exact-year coverage.','Retain status, missing area, and interval ambiguity; one code spans 1946–1960. August snapshot also held separately.'),
 ('buildings3d','swissBUILDINGS3D','C02','held; reader unresolved',[],'geodata/SWISSBUILDINGS3D_3_0.gdb','National 3D building product; edition requires metadata','Version/date not established by this audit','Potential building geometry/height support beyond floor proxies.','Installed reader rejects encountered geometry types; existence alone does not establish usable measured heights.'),
 ('visual_model','Frozen visual coordinates and geography','C16','new release required',[], '/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007','Views, captures and places with registered support','Release generation pending qualification','Supports visual coverage and conditional comparisons against environmental metadata.','Use the delivered identities, full retained representation and support information. Geographic predictions alone do not prove empirical local homogeneity.'),
 ('model_summaries','Local variation and distant recurrence','C16','candidate summaries not yet built',[], 'v2/FUTURE_WORK.md','Recording footprint, surrounding captures, geographically separated analogues','Must use new frozen release','Local visual dispersion and similarity to distant places are distinct quantities.','Define capture weights, support, geographic exclusion, visual metric and uncertainty. A nearby scene can be heterogeneous but nationally common.'),
 ('capture_context','Image/capture observation metadata','C17','schemas inspected; prior identity audit',['global_index','image_uid','source','capture_date','camera_type','fov','image_type','spatial_split'],'graph_pipeline/outputs_v2_vitl/manifest.parquet','Image and acquisition metadata','Mixed source/capture dates','Distinguishes source, camera, season/date and view-selection effects from environment.','Capture dates can be incomplete; date is not weather, source is not an independent visit and license is not an environmental predictor.'),
 ('canonical_capture','Canonical capture and support identities','C17','schemas inspected',['capture_id','group_id','capture_e','capture_n','season','year','coord_basis','coord_discrepancy_m','n_supported_views'],'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/captures_partition.parquet','Capture location and group context','Current model preparation generation','Canonical positions and group IDs support joins and observation accounting.','Some raw coordinates were repaired. Use these positions for candidate derivations; recorded groups are not automatically independent samples.'),
 ('view_support','Usable exterior views and cells','C17','schemas inspected',['global_index','capture_id','group_id','n_usable','usable_bits','capture_track'],'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002/views.parquet','View/cell support','Current model preparation generation','Distinguishes masked exterior observations and supported views.','Availability is not scene quality, environmental rarity, or a participant-attention score.'),
 ('new_field_recordings','Human-study visit conditions','C17','not yet observed',[],None,'Participant × visit × viewpoint','Planned study visits','New panorama, audio, LiDAR, weather/time, viewpoint, gaze, EEG and self-report measurements.','No metadata inventory supplies participant familiarity, purpose, personal history or attachment. These require study measurements.'),
]
for args in extras:add(*args)
for r in records:
    r['role']={'C11':'social context','C14':'external evaluations','C15':'context / coverage reference','C16':'learned visual description','C17':'observation / support'}.get(r['comparison'],'environmental descriptor')
    if r['id'].endswith('_name') or r['id']=='canton':r['role']='identifier / contextual label'
    if r['id'] in ('labes_ind11a_veraenderung_fliessgewaesser','labes_ind11b_veraenderung_stehende_gewaesser'):
        r['role']='national context only; no site contrast'
    if r['id']=='labes_ind2a_nutzungsvielfalt_lw':
        r['status']='joined; semantic field mismatch unresolved'
        r['support']='municipality; unit unresolved (registered as count)'
    if r['id'] in ('labes_ind1_wald','labes_ind17a_soemmerungsweiden'):
        r['epoch']='Specification: 2018. Held source FJ: 2013–2023; exact joined vintage unresolved.'
        r['caution']+=' Held source observation years conflict with the single 2018 label; reconcile provenance before date-sensitive comparisons.'
assert len({r['id'] for r in records})==len(records)
assert all(r['comparison'] in C for r in records)
catalog=dict(audit_date='2026-10-07',scope='Local environmental holdings and joined image metadata; no site selection',
 comparisons=list(C.values()),measurements=records,
 counts=dict(geodata_fields=len(geo['fields']),labes_fields=len(lab['fields']),proxy_entries=len(holdings),tlm_layers=len(tlm['layers']),reference_families=len(refs),catalog_entries=len(records)))
(OUT/'comparison_catalog.json').write_text(json.dumps(catalog,indent=2,ensure_ascii=False)+'\n')

intro='''# Environmental metadata for the 18-site human study

**Inventory date: 7 October 2026.** This is an inventory of held evidence and the comparisons it can support. The final site panel still depends on the new visual-geographic release. No sites, environmental score, predictor set, weights, radii or quotas are adopted here.

The available evidence extends far beyond buildings. It supports comparisons involving vegetation and management, terrain, water, infrastructure, daily services, population continuity, cultural recognition and external landscape evaluations. The principal preparation gap is a consistent **candidate-location table with compatible spatial support and dates**. An image row with a municipal value attached is still a municipal observation.

## What was checked

- Full streaming value scans of all **16,576,564 rows** in both environmental sidecars: **31 geodata fields and 36 LABES fields**. Both have exactly canonical sequential `global_index` values. Geodata also carries `image_uid`; the preceding identity audit verified its full correspondence with the manifest. LABES carries only `global_index`, so its lack of an image UID remains a provenance limitation.
- **48 acquisition-manifest entries** were reconciled with the live DISK_2 ledger and recorded paths. The ledger labels 34 OK; 33 have files present, and the Zürich canopy-height TIFF is missing. Two of the 33 are service directories, not environmental layers. Thus neither 34 nor 33 is a count of usable independent measurements.
- Archive members and bounded CSV/DBF/XML/GeoJSON headers were inspected; **41 TLM layer schemas** were read from SQLite. **397 local geodata assets in the enumerated formats** were catalogued, including directories treated as one FileGDB asset. These are file/schema checks, not complete audits of every raw dataset's values, spatial coverage, legal access or completeness.
- The official STATPOP, STATENT and service-access codebooks were read from the held archives. Their spreadsheet variable lists were extracted without changing the originals. Source-year and disclosure rules are retained below.
- Scope covers `geodata/`, the two sidecars, the model-preparation schemas and the acquisition ledger under `/media/jubooz/DISK_2/proxy_data`. It does not certify every spatial experiment or file on every external disk. Separate LiDAR experiments do not establish a national, current, candidate-ready visibility layer.

“Missing” below means null, nonfinite numeric value or empty string in the stored column. It does **not** include all masked backgrounds, out-of-date measurements, invalid category codes, imputation, distant nearest neighbors or semantic mismatches. Percentages use image rows as the denominator; they are not national land-area coverage or independent-capture coverage.

## Comparisons the evidence enables

Each row states a possible comparison, conditional on adequate overlap among candidate locations. A column's availability does not prove that a matched contrast exists in Switzerland or that 18 sites can identify every proposed association.

| ID | Comparison | Question | Evidence and scale |
|---|---|---|---|
'''
lines=[intro]
for cid,name,q,scope in comparisons:lines.append(f'| {cid} | {name} | {q} | {scope} |')
readiness=OUT/'column_readiness.md'
if readiness.exists():lines.append('\n'+readiness.read_text())
lines.append('''

## Findings that change how the metadata can be used

**Urbanity can be separated into testable dimensions.** Built amount, building grain, construction periods, municipal sprawl, accessibility, activities and residential continuity are distinct descriptions. None needs to be named “placelessness.” For example, older and newer environments can be compared at similar built intensity; similarly built environments can differ in vegetation or access; similar visual profiles can occur in places with different residential histories. Whether those contrasts are available must be evaluated in the eventual candidate population.

**Residential continuity is actually present.** STATPOP 2024 provides counts by duration of residence **in the municipality** (`BB41`–`BB46`), including less than one year, 1–5 years, 6–10 years, more than ten years, since birth and unknown. `BB51`–`BB56` describe residence one year earlier. These can characterize the social setting around a site. They do not measure a study participant's familiarity or an individual's attachment, and municipality residence does not establish residence at the exact address.

**Everyday access is more informative than nearest-road distance.** The held accessibility family has 35 service-distance fields. Official methodology uses shortest distance on a road network from inhabited hectare centres, excludes footpaths/1 m paths, and leaves points more than 500 m from the network unrouteable. Reference years are 2011, 2015, 2018 and 2021, with some later destination/network inputs. It is not walking time or a contemporary route from the precise recording position. The file labelled `bfs_erreichbarkeit_2018.zip` is readable delimited text with a misleading extension, not a damaged ZIP archive.

**The building source is much richer than the image join.** In the May GWR audit, 3,163,189 existing-status buildings have 59.80% exact-year coverage, **92.60% construction-period coverage**, and **99.78% positive ground-area coverage**. Existing image attributes omit period and status, take one nearest point and do not filter building status. Of all image rows, 56.73% have that registry point more than 50 m away. A second GWR export from 4 August 2026 is held separately. Use a deliberately chosen snapshot and retain unknown shares; do not silently combine dates. A period spanning 1946–1960 cannot be split at 1950 without bounds or an explicit assumption. Construction date alone does not identify modernist design or a homogenizing process.

**Several reassuring column names are misleading.** Road/building “density” is a count of intersecting geometries, not coverage or length density. `in_forest` includes everything within 25 m of forest geometry. `landcover_class` is the nearest TLM cover class. The LABES transport “area/length” field stores nearest distance; its agricultural “change” field stores a regional area total. Both LABES water-change fields are national constants. Municipal urban green, WUP, agricultural diversity and survey averages do not resolve within-municipality contrasts.

**The agricultural-diversity field needs semantic repair before use.** The join currently reads `DURCHSCHNI` from `karte_lw_2018t.shp`. Those fractional values reach 102.56. The official LABES protocol defines diversity as a count of use categories, and the separate `karte_anzahl_nutzungen_2018.shp` contains `FREQUENCY` alongside component counts. This evidence identifies an unresolved field-choice mismatch; the inventory does not certify a replacement column. The protocol also assigns farms and their cultivated land to the farm's tax municipality, limiting genuinely local interpretations.

**The held land-use grid is a mosaic of observation dates.** A complete scan of its 4,129,071 rows finds `FJ` years from 2013 through 2023, while the joined forest/pasture specification labels the source 2018. The raw header has `AS_72`, coarser land-use/cover schemes and one observation-year field, not multiple historical class columns. Reconcile the exact source generation used for the joins before claiming a 2018 measurement or a local land-use change rate.

**Missingness has different causes.** Nearest-building years are 40.03% missing, floors/height 48.42%, and dwellings 65.29%. LABES fragment area is 40.09% missing. The agriculture-masked intensity column is 56.35% missing partly because nonagricultural land is deliberately outside its domain; the raw twin is not a valid repair for this. The infrastructure raster includes class 0 despite a declared 1–4 range. These cases require different handling. Full numeric presence is not proof of valid coverage.

**Survey context requires special care.** All 12 joined LABES perception columns use municipality summaries with regional fallback in the join code; the fallback flag and respondent uncertainty are absent from the sidecar. Most are means, while landscape character/change are project-created majority-category strings. The joined “information content” composite is a survey response construct, not visual information measured by the model. These records can supply external comparisons, but selecting sites for high or low surveyed attachment and then presenting the same survey difference as independent confirmation would be circular. New participant responses remain the human-study outcomes.

**Raw availability has limits.** The Zürich canopy-height file recorded as acquired is absent. The cadastral-service JSONs contain endpoints, not parcel or zoning observations. National noise, vegetation height, habitat maps, ownership and socioeconomic-position data are not delivered in the audited proxy ledger. The local 3D-building GDB exists, but the installed reader failed on its geometry types. The DEM URL index and sampled terrain columns exist; the original enrichment deletes downloaded tiles after sampling, so an empty DEM cache is expected. Regional Zürich, Geneva and Basel supplements are valuable only inside their actual coverage.

The audited holdings also do not establish candidate-ready national measurements of air pollution, study-time temperature/weather, traffic volume, pedestrian activity, maintenance, visible enclosure or biodiversity. These are measurement gaps, not instructions to acquire every possible variable. Terrain, road distance and greenness are not interchangeable substitutes for them.

## Quantitative interpretation and redundancy

The inventory has three useful roles: a small set of explanatory measurements for distinguishing hypotheses; broader context for checking environmental coverage and interpreting omitted variation; and observation/quality variables for diagnosing capture and sampling effects. Assigning every available field equal weight in one distance would let datasets with many redundant columns dominate. The final candidate table and predictor choices are still unbuilt; their implementation requirements are tracked in [FUTURE_WORK](FUTURE_WORK.md#2026-10-07-implement-the-adopted-quantitative-18-site-selector).

Known dependencies include water distance = min(river, lake), height proxy = 3 × floors, paired radii, masked/unmasked LWI, vegetation indices sharing source inputs, overlapping tree representations, service distances sharing the same road network, and landscape typologies inheriting one another. Population and activity tables contain hierarchical totals and subgroup counts. These are not independent votes for a construct.

All candidate comparisons need a stated unit, footprint and date. Euclidean proximity does not establish visibility; mapped proximity does not establish accessible walking routes. Registry ground area, footprint area, floors, canopy height, cover and eye-level visible extent measure different things. Changing the support from a pixel to a neighborhood or municipality changes the question. Proportions require a valid denominator, categories require coding rather than arbitrary numeric distance, and aspect requires circular treatment. A missing source or unsupported location cannot safely become zero.

Raster headers supply actual cell size and CRS. The LWI and NDVI files have 10 m cells in EPSG:21781 even though their filenames end in `lv95`; the existing sampler transforms from LV95 using those headers. New joins must also respect actual CRS metadata and express candidate geometry in EPSG:2056. A fine output grid does not improve the effective resolution of a coarser input or mask.

With 18 sites, the environmental catalogue is a menu for a small number of prespecified competing explanatory models and sensitivity checks. Repeated participants or images do not turn 18 site-level exposures into hundreds of independent sites. The held metadata describe plausible associations and contrasts; they do not by themselves identify the causal effects of modernist urbanization, environmental information or social continuity.

## Joined fields: exact inventory

The tables include every environmental column in the two sidecars. Numeric ranges, counts, capped distinct values and original source identity are in the machine-readable receipts. The comparison IDs point to the questions above; they are not fitted models.

### Core geodata: 31 fields

| Field | Comparison | Actual measurement / support | Missing image rows | Interpretation limit |
|---|---|---|---:|---|
''')
for r in records[:31]:
    m=r['completeness'];lines.append(f"| `{r['id']}` | {r['comparison']} | {cell(r['meaning'])} {cell(r['support'])} | {m['missing']:,} ({m['missing_fraction']:.2%}) | {cell(r['caution'])} |")
lines.append('''

### LABES: 36 fields

Dates/support are from the registered source specification, checked against implementation where noted. They are not the dates of all corpus photographs. Missingness is freshly scanned.

| Field | Comparison | Actual measurement | Source support / year | Missing image rows | Interpretation limit |
|---|---|---|---|---:|---|
''')
for r in records[31:67]:
    m=r['completeness'];lines.append(f"| `{r['id']}` | {r['comparison']} | {cell(r['meaning'])} | {cell(r['support'])}; {r['epoch']} | {m['missing']:,} ({m['missing_fraction']:.2%}) | {cell(r['caution'])} |")
lines.append('''

## Raw acquisition holdings: all 48 entries

Raw measurements require geometry/key joins and site aggregation. The archived acquisition report's aggregate success count is superseded **for this inventory** by the fresh path/format checks below. A held archive is not a completed candidate predictor. For every file, the JSON receipt records actual path, size, modification time, detected format, source URL when present, and bounded schemas/archive members. Large OSM PBF content was not decoded, and most raw values were not fully scanned.

STATPOP published counts 1–3 are represented as 3; unlocated residents appear in collection cells documented by the NOLOC companion. STATENT has its own small-value disclosure classes and NOLOC records. Such values cannot be treated as exact low counts or ordinary local concentrations. Education has explicit imputation/classed-count fields. Source data should not be used to infer sensitive traits of individual study participants.

| Dataset ID | Comparison | Holdings status | Measurement / support | Specific limit |
|---|---|---|---|---|
''')
for r in records[67:115]:lines.append(f"| `{r['id']}` | {r['comparison']} | {r['status']} | {cell(r['meaning'])} {cell(r['support'])} | {cell(r['caution'])} |")
lines.append('''

## TLM geometry: all 41 layers

The 2026 GeoPackage enables new spatial summaries beyond the 31 existing geodata fields. Its raw feature schemas are retained in the JSON catalogue. A layer may be a relation table or an alternate geometry, so 41 layers do not imply 41 independent exposures. Neighborhood size distributions, cover fractions, edge/road lengths and connectivity are possible derivations, not existing image columns.

| Comparison | Held layers | Measurement opportunity |
|---|---|---|
''')
tlm_meanings={'C01':'Footprint cover, area distribution and arrangement. The inspected footprint schema has UUIDs, not a demonstrated EGID join.',
 'C04':'Land cover, individual mapped trees and protection designations; separate mapped protection from vegetation.',
 'C06':'Glacier features/context; not terrain relief or a comprehensive climatic exposure.',
 'C07':'Water bodies, waterways, dams and navigation; proximity, edge length and geometry.',
 'C09':'Mapped activity/recreation/education/service areas, structures and transport stops.',
 'C12':'Toponyms and settlement names/types; descriptive and cultural context, not attachment.',
 'C08':'Transport, barriers, utilities and network relations; lengths, intersections and fragmentation after topology/attribute checks.'}
for cid,names in tlm_groups.items():lines.append(f"| {cid} | {'; '.join('`'+n+'`' for n in names)} | {tlm_meanings[cid]} |")
lines.append('''

## External reference families and additional local assets

These references describe categories, context or evidence lineage. They must remain distinct from the visual model and human responses. Detailed source/version coverage is maintained in [the reference-dataset manifest](landscape_reference_datasets_manifest.md).

| Reference family | Holding / support | Comparison limit |
|---|---|---|
''')
for slug,name,state,support,caution in refs:lines.append(f'| {name} | {state}; {support} | {caution} |')
lines.append('''

| Additional asset | Comparison | Available content / support | Remaining qualification |
|---|---|---|---|
''')
for r in records[-len(extras):]:lines.append(f"| {r['name']} | {r['comparison']} | {cell(r['meaning'])} {cell(r['support'])} | {cell(r['caution'])} |")
lines.append('''

## Evidence files and reproducibility

The read-only audit is rerunnable with the repository's conda environment. It writes receipts, not source data, joins or model outputs:

```bash
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/inventory_environmental_metadata_20261007.py --stage all
/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python scripts/one_off/build_environmental_inventory_20261007.py
```

The catalogue carries exact field membership, comparison IDs, source paths, support, dates, meanings, caveats and scan results. File size/mtime identify the scanned artifacts; this audit does not claim fresh cryptographic hashes of every large source. Source/measurement documentation can be inspected without regenerating or changing the fitted model.

''')
for name,label in [
 ('comparison_catalog.json','Machine-readable comparison catalogue'),
 ('geodata_completeness.json','Complete geodata scan'),('labes_completeness.json','Complete LABES scan'),
 ('proxy_holdings.json','Live proxy paths, formats and schemas'),('tlm_layers.json','TLM layer schemas'),
 ('local_assets.json','Local geodata file inventory'),('schemas.json','Manifest and model-preparation schemas'),
 ('labes_spec_snapshot.json','LABES source-specification snapshot'),
 ('statistical_codebook_tables.json','Extracted official statistical variable lists'),
 ('arealstatistik_year_audit.json','Full land-use observation-year audit'),
 ('labes2a_source_audit.json','Agricultural-diversity source-field audit'),
 ('accessibility_year_audit.json','Full service-access year audit'),
 ('raster_metadata.json','Raster cell sizes, bounds, CRS and nodata metadata')]:lines.append('- '+link(OUT/name,label))
lines.append('- '+link(ROOT/'outputs/human_study_20261001/selection_metadata_audit_20261007','Preceding GWR and image-identity audit'))
lines.append('- '+link(ROOT/'graph_pipeline/geodata_enrich_v2.py','Core geodata implementation'))
lines.append('- '+link(ROOT/'graph_pipeline/labes_joins.py','LABES join and fallback implementation'))
lines.append('- '+link(ROOT/'config/labes_indicators.yaml','Registered LABES indicator definitions'))
document='\n'.join(lines)+'\n'
# Keep table headers contiguous with their first data row in CommonMark/GFM.
document=re.sub(r'(\n\|[-: |]+\|)\n{2,}(?=\|)',r'\1\n',document)
DOC.write_text(document)
print(json.dumps(dict(document=str(DOC),**catalog['counts'])))
