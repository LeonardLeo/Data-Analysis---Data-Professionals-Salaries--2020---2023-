"""Historical compensation analysis and salary prediction on a fixed survey snapshot."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "salary_in_usd"
CATEGORIES = ["experience_level", "employment_type", "job_title",
              "employee_residence", "remote_ratio", "company_location", "company_size"]
FIELDS = ["work_year", *CATEGORIES, TARGET, "salary", "salary_currency"]
EXPERIENCE = {"EN":"Entry","MI":"Mid-level","SE":"Senior","EX":"Executive"}
REMOTE = {0:"On-site",50:"Hybrid",100:"Remote"}


def load(path):
    f = pd.read_csv(path)
    missing = set(FIELDS)-set(f.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    f = f[FIELDS].copy()
    if f.isna().any().any():
        raise ValueError("Missing values in required fields")
    for key in ("work_year", "remote_ratio", TARGET, "salary"):
        f[key] = pd.to_numeric(f[key],errors="raise")
        if not np.isfinite(f[key]).all() or not (f[key] == np.floor(f[key])).all():
            raise ValueError(f"Invalid integer field: {key}")
    if not f.work_year.isin(range(2020,2024)).all() or not f.remote_ratio.isin(REMOTE).all():
        raise ValueError("Unexpected year or remote ratio")
    if not f.experience_level.isin(EXPERIENCE).all() or not f.employment_type.isin(["FT","PT","CT","FL"]).all() or not f.company_size.isin(["S","M","L"]).all():
        raise ValueError("Unknown category code")
    if (f[[TARGET,"salary"]] <= 0).any().any():
        raise ValueError("Salary must be positive")
    for key in ("job_title","employee_residence","company_location","salary_currency"):
        f[key] = f[key].astype(str).str.strip()
        if f[key].eq("").any():
            raise ValueError(f"Blank category: {key}")
    return f


def describe(values):
    return {"n":int(len(values)), "median":float(values.median()),
            "q25":float(values.quantile(.25)), "q75":float(values.quantile(.75)),
            "mean":float(values.mean())}


def cohorts(frame, keys, minimum=30):
    out=[]
    for name,group in frame.groupby(keys,observed=True):
        if len(group)<minimum:
            continue
        values = name if isinstance(name,tuple) else (name,)
        out.append({**{k: int(v) if isinstance(v,np.integer) else v for k,v in zip(keys,values)},
                    **describe(group[TARGET])})
    return out


class GroupMedian:
    """Training-only median benchmark with minimum support and explicit fallback."""
    levels = (("job_title","experience_level","company_location"),
              ("experience_level","company_location"), ("experience_level",))

    def __init__(self, minimum=10):
        self.minimum=minimum

    def fit(self, X, y):
        data=X.copy()
        data["_target"]=np.asarray(y)
        self.overall=float(np.median(y))
        self.tables=[]
        for keys in self.levels:
            group=data.groupby(list(keys),observed=True)["_target"].agg(["size","median"])
            self.tables.append({k:float(v) for k,v in group.loc[group["size"]>=self.minimum,"median"].items()})
        return self

    def predict(self,X):
        result=[]
        for row in X.to_dict("records"):
            value=self.overall
            for keys,table in zip(self.levels,self.tables):
                key=tuple(row[k] for k in keys) if len(keys)>1 else row[keys[0]]
                if key in table:
                    value=table[key]
                    break
            result.append(value)
        return np.asarray(result)


def model_set():
    def encoder():
        return ColumnTransformer([("categories",OneHotEncoder(handle_unknown="ignore"),CATEGORIES)],
                                 remainder="drop")
    return {
        "median":make_pipeline(encoder(),DummyRegressor(strategy="median")),
        "group_median":GroupMedian(),
        "ridge":make_pipeline(encoder(),Ridge(alpha=10)),
        "random_forest":make_pipeline(encoder(),RandomForestRegressor(
            n_estimators=120,min_samples_leaf=8,max_features=.8,random_state=42,n_jobs=2)),
    }


def split_year(frame, year):
    train=frame[frame.work_year<year].copy()
    test=frame[frame.work_year==year].copy()
    if not len(train) or not len(test):
        raise ValueError(f"Cannot hold out {year}")
    assert train.work_year.max()<test.work_year.min()
    return train,test


def errors(y,p):
    return {"n":len(y),"mae":float(mean_absolute_error(y,p)),
            "median_absolute_error":float(median_absolute_error(y,p)),
            "rmse":float(np.sqrt(mean_squared_error(y,p))),
            "mean_error":float(np.mean(p-np.asarray(y)))}


def evaluation(frame):
    # Choose model using 2021 and 2022 forward validation only.
    scores={name:[] for name in model_set()}
    residuals={name:[] for name in scores}
    for year in (2021,2022):
        train,test=split_year(frame,year)
        for name,model in model_set().items():
            model.fit(train[CATEGORIES],train[TARGET])
            predictions=model.predict(test[CATEGORIES])
            scores[name].append({"year":year,**errors(test[TARGET],predictions)})
            residuals[name].extend(np.abs(predictions-test[TARGET].to_numpy()).tolist())
    selected=min(scores,key=lambda name:np.mean([v["mae"] for v in scores[name]]))
    train,test=split_year(frame,2023)
    results={}
    for name,model in model_set().items():
        model.fit(train[CATEGORIES],train[TARGET])
        predictions=model.predict(test[CATEGORIES])
        result=errors(test[TARGET],predictions)
        if name==selected:
            group_results=[]
            for column in ("experience_level","company_location","remote_ratio"):
                for label, group in test.reset_index(drop=True).groupby(column):
                    if len(group)>=30:
                        group_results.append({"field":column,"group":str(label),
                                              **errors(group[TARGET],predictions[group.index])})
            result["subgroups"]=group_results
            radius=float(np.quantile(residuals[name],.9,method="higher"))
            result["historical_error_band"]={"nominal_historical_coverage":.9,
                "radius_usd":radius,
                "observed_2023_coverage":float(np.mean(np.abs(predictions-test[TARGET].to_numpy())<=radius)),
                "validation_reports":len(residuals[name])}
        results[name]=result
    return {"validation":scores,"selected":selected,"train_rows":len(train),
            "test_rows":len(test),"test":results,
            "unseen_job_titles":int((~test.job_title.isin(train.job_title)).sum()),
            "unseen_company_locations":int((~test.company_location.isin(train.company_location)).sum())}


def analyse(frame):
    # Identical rows can describe different survey participants; show both assumptions.
    unique=frame.drop_duplicates()
    report={"records":len(frame),"identical_rows":len(frame)-len(unique),
            "years":cohorts(frame,["work_year"],1),
            "deduplicated_years":cohorts(unique,["work_year"],1),
            "us_share_by_year":[{"year":int(year),"n":len(group),
                "us_share":float(group.company_location.eq("US").mean())}
                for year,group in frame.groupby("work_year")],
            "us_full_time_senior_by_year":cohorts(frame[(frame.company_location=="US")&
                (frame.employee_residence=="US")&(frame.employment_type=="FT")&
                (frame.experience_level=="SE")],["work_year"]),
            "experience":cohorts(frame,["experience_level"]),
            "remote":cohorts(frame,["remote_ratio"]),
            "countries":cohorts(frame,["company_location"]),
            "jobs":cohorts(frame,["job_title"]),
            "us_full_time_2023_remote_by_experience":cohorts(frame[
                (frame.work_year==2023)&(frame.company_location=="US")&(frame.employee_residence=="US")&
                (frame.employment_type=="FT")],["experience_level","remote_ratio"]),
            "prediction":evaluation(frame),
            "deduplicated_prediction":evaluation(unique)}
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("data/salaries_2023-07-02.csv"))
    p.add_argument("--output",type=Path,default=Path("results"))
    args=p.parse_args()
    frame=load(args.source)
    report=analyse(frame)
    report["source_sha256"]=hashlib.sha256(args.source.read_bytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    from salary_charts import render
    render(report,args.output)
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
