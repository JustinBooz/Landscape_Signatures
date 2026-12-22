import unittest
from prepare_study_zh_survey_v2_20261007 import response_identity
class Tests(unittest.TestCase):
 def test_label_reverse_lookup(self):
  r=response_identity('Sehr gerne',{'1':'Sehr gerne','99':'Keine Angabe'});self.assertEqual(r['response_code'],'1');self.assertEqual(r['response_label'],'Sehr gerne')
 def test_duplicate_label_does_not_invent_code(self):
  r=response_identity('Unknown',{'98':'Unknown','99':'Unknown'});self.assertIsNone(r['response_code']);self.assertEqual(r['codebook_match'],'native_label_exact')
 def test_unmapped_native_text_retained(self):
  r=response_identity('Native text',{});self.assertEqual(r['response_label'],'Native text');self.assertEqual(r['codebook_match'],'unmapped_native_value')
 def test_numeric_label_precedes_code(self):
  r=response_identity('1',{'1':'Not one','2':'1'});self.assertEqual(r['response_code'],'2')
if __name__=='__main__':unittest.main()
