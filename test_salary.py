import tempfile
import unittest
from pathlib import Path
import pandas as pd
from salary_analysis import load,split_year,cohorts,model_set,CATEGORIES,TARGET,REMOTE,GroupMedian,evaluation

SOURCE=Path(__file__).parent/"data/salaries_2023-07-02.csv"

class SalaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=load(SOURCE)

    def test_snapshot(self):
        self.assertEqual(len(self.frame),5586)
        self.assertEqual(self.frame.work_year.value_counts().to_dict(),{2020:73,2021:218,2022:1646,2023:3649})

    def test_year_split(self):
        tr,te=split_year(self.frame,2023)
        self.assertEqual(len(tr),1937)
        self.assertEqual(len(te),3649)
        self.assertLess(tr.work_year.max(),te.work_year.min())

    def test_remote_codes(self):
        self.assertEqual(REMOTE,{0:"On-site",50:"Hybrid",100:"Remote"})

    def test_features_exclude_pay(self):
        self.assertNotIn(TARGET,CATEGORIES)
        self.assertNotIn("salary",CATEGORIES)
        self.assertNotIn("salary_currency",CATEGORIES)

    def test_unseen_categories(self):
        tr,te=split_year(self.frame,2021)
        sample=te[CATEGORIES].head(2).copy()
        sample["job_title"]="Unseen title"
        for model in model_set().values():
            model.fit(tr[CATEGORIES],tr[TARGET])
            self.assertEqual(len(model.predict(sample)),2)

    def test_small_cohort_not_reported(self):
        self.assertEqual(cohorts(self.frame.head(2),["job_title"],30),[])

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"input.csv"
            for key,value in [("salary_in_usd",-1),("remote_ratio",10),("work_year",2024)]:
                f=self.frame.head(1).copy();f[key]=value;f.to_csv(p,index=False)
                with self.assertRaises(ValueError):
                    load(p)

    def test_group_median_fallback(self):
        tr,te=split_year(self.frame,2021)
        model=GroupMedian(minimum=100000).fit(tr[CATEGORIES],tr[TARGET])
        self.assertTrue((model.predict(te[CATEGORIES])==tr[TARGET].median()).all())

    def test_group_median_matches_supported_group(self):
        data=pd.DataFrame({"job_title":["A"]*3+["B"],"experience_level":["SE"]*4,
                           "company_location":["US"]*4})
        model=GroupMedian(minimum=3).fit(data,[10,20,30,1000])
        self.assertEqual(model.predict(data.iloc[:1])[0],20)
        self.assertEqual(model.predict(data.iloc[-1:])[0],25)

    def test_future_pay_does_not_change_model_selection_or_error_band(self):
        original=evaluation(self.frame)
        altered=self.frame.copy()
        altered.loc[altered.work_year==2023,TARGET]*=2
        new=evaluation(altered)
        self.assertEqual(original["selected"],new["selected"])
        for name, folds in original["validation"].items():
            for before, after in zip(folds, new["validation"][name]):
                self.assertEqual(before.keys(),after.keys())
                for metric in before:
                    self.assertAlmostEqual(before[metric],after[metric],places=7)
        name=original["selected"]
        self.assertAlmostEqual(original["test"][name]["historical_error_band"]["radius_usd"],
                               new["test"][name]["historical_error_band"]["radius_usd"],places=7)
        self.assertNotEqual(original["test"][name]["mae"],new["test"][name]["mae"])

if __name__=="__main__":
    unittest.main()
