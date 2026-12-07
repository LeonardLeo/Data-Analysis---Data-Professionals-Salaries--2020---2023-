"""Aggregate historical survey cohorts and audit the selected salary model."""
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from salary_analysis import load, describe, CATEGORIES, TARGET, model_set, split_year

MINIMUM = 30
DIMS = ["work_year", "company_location", "experience_level", "remote_ratio"]
SOURCE = Path("data/salaries_2023-07-02.csv")

def cube(frame, locations):
    """Exact quantiles calculated within each slice; never combine group medians."""
    result = {}
    for size in range(len(DIMS)+1):
        for fields in itertools.combinations(DIMS,size):
            groups = frame.groupby(list(fields), observed=True) if fields else [((),frame)]
            for values, group in groups:
                if len(group)<MINIMUM:
                    continue
                values = values if isinstance(values,tuple) else (values,)
                filters = dict(zip(fields,values))
                if "company_location" in filters and filters["company_location"] not in locations:
                    continue
                key = "|".join(str(filters.get(k,"*")) for k in DIMS)
                roles = [{"title":str(name), **describe(g[TARGET])}
                         for name,g in group.groupby("job_title",observed=True) if len(g)>=MINIMUM]
                result[key] = {**describe(group[TARGET]), "roles": sorted(roles,key=lambda r:(-r["n"],r["title"])),
                               "us_share":float(group.company_location.eq("US").mean())}
    return result

def standardise(frame, minimum=10):
    """Compare 2022/23 means within common-support US-status/experience strata.
    Both years use 2022 stratum weights; this is a descriptive sensitivity check."""
    data = frame[frame.work_year.isin([2022,2023])].copy()
    data["employer_group"] = np.where(data.company_location.eq("US"),"US","Non-US")
    stats = data.groupby(["work_year","employer_group","experience_level"])[TARGET].agg(["size","mean"])
    rows=[]
    for location, level in itertools.product(["US","Non-US"],["EN","MI","SE","EX"]):
        a,b=(2022,location,level),(2023,location,level)
        if a in stats.index and b in stats.index and min(stats.loc[a,"size"],stats.loc[b,"size"])>=minimum:
            rows.append({"location":location,"experience":level,"n22":int(stats.loc[a,"size"]),
                         "n23":int(stats.loc[b,"size"]),"mean22":float(stats.loc[a,"mean"]),
                         "mean23":float(stats.loc[b,"mean"])})
    n22=sum(r["n22"] for r in rows); n23=sum(r["n23"] for r in rows)
    if not n22: return None
    for r in rows: r["weight"]=r["n22"]/n22
    return {"rows":rows,"coverage22":n22/int(data.work_year.eq(2022).sum()),
            "coverage23":n23/int(data.work_year.eq(2023).sum()),
            "observed22":float(data.loc[data.work_year.eq(2022),TARGET].mean()),
            "observed23":float(data.loc[data.work_year.eq(2023),TARGET].mean()),
            "common22":sum(r["weight"]*r["mean22"] for r in rows),
            "common23":sum(r["n23"]/n23*r["mean23"] for r in rows),
            "standardised23":sum(r["weight"]*r["mean23"] for r in rows),
            "minimum":minimum}

def model_audit(frame, p):
    selected=p["selected"]
    train,test=split_year(frame,2023)
    model=model_set()[selected]; model.fit(train[CATEGORIES],train[TARGET])
    pred=model.predict(test[CATEGORIES]); y=test[TARGET].to_numpy()
    residual=pred-y
    radius=p["test"][selected]["historical_error_band"]["radius_usd"]
    if not np.isclose(np.abs(residual).mean(),p["test"][selected]["mae"]):
        raise ValueError("Recomputed predictions disagree with recorded evaluation")
    audit=test.reset_index(drop=True).copy()
    audit["_abs"]=np.abs(residual); audit["_error"]=residual
    audit["_covered"]=np.abs(residual)<=radius
    audit["_unseen"]=~audit.job_title.isin(train.job_title)
    rows=[]
    for field in ["experience_level","company_location","remote_ratio","_unseen"]:
        for name,g in audit.groupby(field):
            if len(g)>=MINIMUM:
                rows.append({"field":field,"group":str(name),"n":len(g),
                             "mae":float(g._abs.mean()),"bias":float(g._error.mean()),
                             "coverage":float(g._covered.mean())})
    return {"rows":rows,"radius":radius,"coverage":float(audit._covered.mean()),
            "selected":selected,"n":len(audit)}

def build(frame, metrics):
    locations=sorted(frame.company_location.value_counts().loc[lambda s:s>=MINIMUM].index.tolist())
    unique=frame.drop_duplicates()
    return {"locations":locations,"minimum":MINIMUM,"full":cube(frame,locations),
            "unique":cube(unique,locations),"standardisation":standardise(frame),
            "metrics":{k:metrics[k] for k in ["years","deduplicated_years","us_share_by_year","prediction","deduplicated_prediction","records","identical_rows"]},
            "audit":{"prediction":model_audit(frame,metrics["prediction"]),
                     "deduplicated_prediction":model_audit(unique,metrics["deduplicated_prediction"])}}

def from_files(source=SOURCE, metrics_path=Path("results/metrics.json")):
    metrics=json.loads(metrics_path.read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=metrics.get("source_sha256"):
        raise ValueError("Source does not match the recorded analysis")
    return build(load(source),metrics)
