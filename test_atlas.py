import json
import unittest
from pathlib import Path
from salary_analysis import load, TARGET
from salary_atlas_data import cube, standardise, MINIMUM
from salary_atlas import render

class AtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=load(Path("data/salaries_2023-07-02.csv"))
        cls.cube=cube(cls.frame,["US","GB"])
    def test_total(self):
        self.assertEqual(self.cube["*|*|*|*"]["n"],5586)
        self.assertEqual(self.cube["2023|*|*|*"]["median"],149600)
    def test_filtered_quantiles(self):
        f=self.frame.query("work_year==2023 and company_location=='US' and experience_level=='SE' and remote_ratio==100")
        c=self.cube["2023|US|SE|100"]
        self.assertEqual(c["n"],len(f))
        self.assertEqual(c["median"],f[TARGET].median())
        self.assertEqual(c["q25"],f[TARGET].quantile(.25))
    def test_minimum_and_no_identifiers(self):
        for c in self.cube.values():
            self.assertGreaterEqual(c["n"],MINIMUM)
            self.assertTrue(all(r["n"]>=MINIMUM for r in c["roles"]))
        self.assertNotIn("salary_currency",json.dumps(self.cube))
        self.assertNotIn("employee_residence",json.dumps(self.cube))
    def test_standardisation(self):
        s=standardise(self.frame)
        self.assertAlmostEqual(sum(r["weight"] for r in s["rows"]),1)
        self.assertAlmostEqual(s["common22"],sum(r["weight"]*r["mean22"] for r in s["rows"]))
        self.assertAlmostEqual(s["standardised23"],sum(r["weight"]*r["mean23"] for r in s["rows"]))
        self.assertTrue(0<s["coverage22"]<=1 and 0<s["coverage23"]<=1)
    def test_script_escaping(self):
        self.assertIn(r"\u003c/script>",render({"test":"</script>"}))
