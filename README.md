# Data Science Salary Analysis and Prediction

The median salary in the survey rose from $79,833 in 2020 to $149,600 in 2023. During that period, the share of reports from US employers also rose from 45% to 88%. That makes the salary figures difficult to compare without looking at who reported their pay. I built a compensation explorer to examine those differences and tested whether employment information from earlier years could predict salaries in 2023.

![Compensation explorer with survey filters and job title salary distributions](docs/screenshots/desktop-explore.jpg)

[Survey trends](docs/screenshots/desktop-trends.jpg) | [Model audit](docs/screenshots/desktop-models.jpg)

Mobile: [Pay explorer](docs/screenshots/mobile-explore.jpg) | [Survey trends](docs/screenshots/mobile-trends.jpg) | [Model audit](docs/screenshots/mobile-models.jpg)

## The survey

The analysis uses 5,586 salary reports from the [2 July 2023 snapshot of the aijobs.net survey](https://github.com/foorilla/ai-jobs-net-salaries/tree/23cb40f42448c8a2bb6d061acf99f75d420842c3), published under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The [CSV](data/salaries_2023-07-02.csv) includes job title, experience, employment type, employee residence, employer location, company size, remote working ratio and salary in both local currency and USD.

All comparisons use nominal USD. The 2023 data covers the period up to 2 July, not the full year.

The pay explorer calculates the median and middle 50% of salaries for each selected combination of year, employer location, experience and work arrangement. Job titles and salary summaries require at least 30 matching reports. Quantiles are calculated directly from the matching records rather than by averaging existing group medians.

## Salary changes and survey composition

| Year | Reports | Median salary | Middle 50% | US employer share |
| --- | ---: | ---: | ---: | ---: |
| 2020 | 73 | $79,833 | $47,899 to $118,000 | 45.2% |
| 2021 | 218 | $83,872 | $54,094 to $138,750 | 45.4% |
| 2022 | 1,646 | $132,100 | $95,000 to $172,282 | 81.3% |
| 2023 | 3,649 | $149,600 | $110,680 to $195,000 | 88.1% |

![Survey trends and compensation reweighting analysis](docs/screenshots/desktop-trends.jpg)

I compared mean pay in 2022 and 2023 by grouping reports according to employer location (US or non-US) and experience. Seven groups had at least ten reports in both years, covering 99.6% of the 2022 sample and 99.7% of the 2023 sample.

Within those groups, the reported mean increased from $134,774 to $156,002. Applying the 2022 group proportions to the 2023 salaries gives a reweighted mean of $149,687. The increase is then $14,913 rather than $21,228.

This comparison holds two recorded characteristics fixed. Job titles, employers and other factors can still differ, and the voluntary survey does not measure national wage growth.

## Roles, experience and working arrangements

| Experience | Reports | Median salary |
| --- | ---: | ---: |
| Entry | 362 | $75,000 |
| Mid-level | 1,083 | $103,000 |
| Senior | 3,961 | $152,500 |
| Executive | 180 | $195,150 |

Senior employees account for most of the survey. The differences between experience groups are not estimates of the pay increase someone would receive after a promotion.

For a more specific comparison of remote and on-site work, I restricted the 2023 records to full-time employees whose residence and employer were both in the US.

| Experience | On-site median (reports) | Remote median (reports) |
| --- | ---: | ---: |
| Entry | $120,000 (87) | $71,908 (47) |
| Mid-level | $128,000 (320) | $120,000 (118) |
| Senior | $160,000 (1,642) | $160,000 (864) |
| Executive | $189,750 (74) | $225,000 (38) |

The senior groups have the same median, while the entry and executive comparisons point in different directions. The groups differ in other ways and do not establish a causal effect of remote work. Hybrid groups were too small to include in this comparison. The explorer filters by employer location, not employee residence or employment type, so its results need not match this restricted table.

## Predicting salaries from earlier reports

I used forward validation on 2021 and 2022 to select between four models, then trained on all reports before 2023 and evaluated the selected method on the 2023 holdout. Salary, local currency and year are excluded from the input features.

![Model audit showing chronological validation, holdout error and subgroup coverage](docs/screenshots/desktop-models.jpg)

| Model | 2021 MAE | 2022 MAE | 2023 MAE (approx.) |
| --- | ---: | ---: | ---: |
| Historical median | $49,257 | $62,049 | $53,000 |
| Group median | $44,464 | $39,481 | $43,900 |
| Ridge regression | $35,200 | $35,360 | $41,700 |
| Random forest | $38,819 | $39,020 | $42,600 |

Ridge regression had the lowest mean validation MAE. Its holdout error was about $2,200 lower than the group-median benchmark, but it underestimated salaries by approximately $11,700 on average. The historical error band of around $69,807 either side of a prediction covered 82% of the 2023 reports, below its 90% historical target.

The model audit shows how the error and band coverage vary by experience, employer location, work arrangement and whether a title was seen in training. Coverage among entry-level reports was 93.5%, compared with 72.0% for executive reports. These are descriptive comparisons, not evidence of fairness or causal differences. The model is not suitable for precise individual salary estimates.

## Identical records and sample coverage

There are 2,048 repeated rows beyond the first occurrence of each identical record. Identical reports may describe different people, so I retain them in the primary analysis. Removing them leaves 3,538 records, reduces the 2023 median to $147,100 and increases ridge's holdout MAE to about $43,500.

The explorer and model audit both let you switch between these assumptions. The data does not contain respondent identifiers and is concentrated in the US. Results describe the historical survey and are not current salary recommendations.

## Run locally

Requires Python 3.11.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_salary test_atlas
python salary_analysis.py
python salary_atlas.py
```

Open `results/atlas.html` in a browser. The report works offline and uses aggregate statistics only. The input file fingerprint must match the analysis metrics before the report can be generated.

| File | Purpose |
| --- | --- |
| `salary_analysis.py` | Data validation, descriptive analysis, model training and chronological evaluation |
| `salary_atlas_data.py` | Filtered cohort statistics, reweighting and model coverage diagnostics |
| `salary_atlas.py` | Offline interactive report |
| `results/metrics.json` | Full analysis and prediction metrics |
| `results/atlas.json` | Aggregate statistics for the explorer |

The [automated validation](https://github.com/LeonardLeo/Data-Science-Salary-Analysis-and-Prediction/actions/runs/47947146488) runs 16 Python tests, the original dataset analysis and Chromium browser checks. All screenshots above come from that run. Small differences in rounded model errors can occur between computing environments.
