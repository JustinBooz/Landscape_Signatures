import unittest,tempfile,zipfile
from pathlib import Path
import pandas as pd,shapely
import derive_environment_supplements_20261007 as m
class Checks(unittest.TestCase):
    def test_invalid_and_conflicting_wikidata_coordinates(self):
        values=[('a','Point(8 47)'),('a','Point(8 47)'),('b','Point(8 46)'),('b','Point(9 46)'),('c','http://example.test/unknown')]
        d,invalid,ambiguous=m.wikidata_records({'bindings':[{'item':{'value':i},'coord':{'value':v}} for i,v in values]})
        self.assertEqual(d.source_id.tolist(),['a']);self.assertEqual(invalid,1);self.assertEqual(ambiguous,1)
    def test_regional_coverage_and_union(self):
        g=[shapely.box(0,0,2,2),shapely.box(1,0,3,2)];d=pd.DataFrame(dict(source_id=['a','b'],category=['x','x']))
        l=m.Layer(g,d,'polygons',shapely.box(0,0,3,2));r=l.query(shapely.box(0,0,6,2),shapely.Point(.5,.5))
        self.assertEqual(r['coverage_fraction'],.5);self.assertEqual(r['union_area_fraction_of_covered'],1);self.assertEqual(r['record_area_overlap_m2'],2)
        self.assertEqual(l.query(shapely.box(9,9,10,10),shapely.Point(9,9))['status'],'outside_documented_regional_support')
    def test_xtf_point_geometry_and_category(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('test.xtf','<TRANSFER xmlns="http://www.interlis.ch/INTERLIS2.3"><x.KGS_Objekt TID="one"><Punktkoordinate><COORD><C1>2600000</C1><C2>1200000</C2></COORD></Punktkoordinate><KGS_Kategorie>A.A</KGS_Kategorie></x.KGS_Objekt></TRANSFER>')
            g,d=m.xtf_records(p,'kgs');self.assertEqual(g[0],shapely.Point(2600000,1200000));self.assertEqual(d.category.tolist(),['A.A'])
    def test_point_nearest_and_counts(self):
        l=m.Layer([shapely.Point(0,0),shapely.Point(10,0)],pd.DataFrame(dict(source_id=['a','b'],category=['x','y'])),'points')
        r=l.query(shapely.Point(1,0).buffer(2),shapely.Point(1,0));self.assertEqual(r['record_count'],1);self.assertEqual(r['nearest_representative_point_m'],1)
if __name__=='__main__':unittest.main(verbosity=2)
