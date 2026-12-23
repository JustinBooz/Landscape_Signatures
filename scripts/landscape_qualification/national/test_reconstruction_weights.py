"""Mass conservation and missingness counterexamples, entirely generated."""
from dataclasses import replace
from fractions import Fraction as F
import copy
import unittest

from . import reconstruction_weights as W


def frac(d):
    return F(d["numerator"], d["denominator"])


class CensusTests(unittest.TestCase):
    def build(self, rows=None, masses=None, **kwargs):
        if rows is None:
            rows = [W.ImageSupport(0,"a","repeat",7,3), W.ImageSupport(1,"b","repeat",15,0),
                    W.ImageSupport(2,"c","other",0, W.ALL_CELLS)]
        return W.build_census(rows, masses if masses is not None else {"repeat":(3,1),"other":(2,1)},
                             population_id="generated_panel_only", metadata_sha256="a"*64,
                             support_policy=kwargs.pop("support_policy","frozen_primary_mask"), **kwargs)

    def test_missing_image_and_empty_support_do_not_renormalize(self):
        d=self.build();t={k:frac(v) for k,v in d["totals"].items()}
        self.assertEqual(t["requested"],5)
        self.assertEqual(t["observed"],1)
        self.assertEqual(t["missing"],2)
        self.assertEqual(t["no_support"],2)
        self.assertEqual(d["images"][0]["weights"]["capture"][:3],[.5]*3)
        self.assertEqual(d["images"][1]["weights"]["capture"][:4],[.375]*4)
        self.assertEqual(d["token_counts"],dict(declared=7,observed=2,missing=5))

    def test_empty_image_keeps_its_share_within_capture(self):
        rows=[W.ImageSupport(0,"a","x",1,1),W.ImageSupport(1,"b","x",0,0)]
        d=self.build(rows,{"x":(1,1)})
        self.assertEqual(frac(d["totals"]["observed"]),F(1,2))
        self.assertEqual(frac(d["totals"]["no_support"]),F(1,2))

    def test_independent_expanded_rational_oracle(self):
        # Unequal capture masses, image counts, support and missing cells.
        rows=[W.ImageSupport(i,str(i),"a" if i<3 else "b", (1<<(i+1))-1,0x55) for i in range(7)]
        d=self.build(rows,{"a":(7,3),"b":(11,5)})
        exact=F(0); actual=F(0)
        for row in d["images"]:
            cap=row["capture_key"]
            mass=F(7,3)/3 if cap=="a" else F(11,5)/4
            cells=[c for c in range(64) if row["support_bits"] & (1<<c)]
            for c in cells:
                if row["present_bits"] & (1<<c):
                    exact+=mass/len(cells)
                    actual+=F.from_float(row["weights"]["capture"][c])
        self.assertEqual(exact,frac(d["totals"]["observed"]))
        self.assertEqual(actual-exact,frac(d["totals"]["observed_fp64_error"]))

    def test_all_cells_includes_present_zero_cells_without_code_inputs(self):
        rows=[W.ImageSupport(0,"zero_codes_allowed","x",W.ALL_CELLS,W.ALL_CELLS)]
        d=self.build(rows,{"x":(1,1)},support_policy="all_original_cells")
        self.assertEqual(d["token_counts"]["observed"],64)
        self.assertEqual(d["images"][0]["weights"]["capture"],[1/64]*64)
        self.assertEqual(d["contract"]["zero_target_policy"],"include_present_zero")

    def test_zero_mass_explicit_and_nonnegative(self):
        rows=[W.ImageSupport(0,"a","x",3,3)]
        d=self.build(rows,{"x":(0,3)})
        self.assertEqual(frac(d["totals"]["requested"]),0)
        self.assertEqual(d["token_counts"]["observed"],2)

    def test_mask_bit63_and_missing_bit_are_exact(self):
        row=W.ImageSupport(0,"a","x",(1<<63)|1,1<<63)
        d=self.build([row],{"x":(1,1)})
        self.assertEqual(d["images"][0]["weights"]["capture"][63],.5)
        self.assertEqual(frac(d["totals"]["missing"]),F(1,2))

    def test_changed_support_stops_without_reweighting(self):
        d=self.build(); saved=copy.deepcopy(d)
        W.verify_observed_support(d,0,present_bits=3,retained_bits=7)
        for present,retained in [(1,7),(3,3),(True,7),(3,-1)]:
            with self.subTest(present=present,retained=retained),self.assertRaises(ValueError):
                W.verify_observed_support(d,0,present_bits=present,retained_bits=retained)
        self.assertEqual(d,saved)

    def test_exact_binding_changes_on_denominator_or_mask(self):
        a=self.build();rows=[W.ImageSupport(**r) for r in a["contract"]["records"]]
        rows[0]=replace(rows[0],present_bits=1)
        self.assertNotEqual(a["contract_sha256"],self.build(rows)["contract_sha256"])
        self.assertNotEqual(a["contract_sha256"],self.build(masses={"repeat":(2,1),"other":(2,1)})["contract_sha256"])

    def test_bad_census_inputs(self):
        rows=[W.ImageSupport(0,"a","x",3,3)]
        cases=[([],{}), (rows,{}), (rows,{"x":(1,1),"extra":(1,1)}),
               (rows,{"x":(1.,1)}),(rows,{"x":(True,1)}),(rows,{"x":(-1,1)}),
               (rows,{"x":(1,0)}),(rows,{"x":(1,1<<64)}),
               ([replace(rows[0],ordinal=True)],{"x":(1,1)}),
               ([replace(rows[0],support_bits=-1)],{"x":(1,1)}),
               ([replace(rows[0],present_bits=1<<64)],{"x":(1,1)}),
               ([rows[0],replace(rows[0],ordinal=1)],{"x":(1,1)}),
               ([replace(rows[0],ordinal=i,image_uid=str(i)) for i in range(9)],{"x":(1,1)})]
        for rs,ms in cases:
            with self.subTest(rows=rs,masses=ms),self.assertRaises(ValueError): self.build(rs,ms)

    def test_support_policy_does_not_change_masks_silently(self):
        with self.assertRaises(ValueError): self.build(support_policy="all_original_cells")
        with self.assertRaises(ValueError): self.build(support_policy="positive_codes")


if __name__ == "__main__":
    unittest.main()
