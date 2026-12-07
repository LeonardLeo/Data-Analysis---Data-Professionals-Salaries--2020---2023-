# Data Science Salaries from 2020 to 2023

This project examines salary reports from people working in data science and related fields. The analysis compares pay across job titles, experience levels, employer locations and working arrangements. It also tests how accurately salary can be estimated from employment characteristics using data from earlier years.

## Dataset

The analysis uses 5,586 anonymous salary reports from the [2 July 2023 snapshot of the aijobs.net survey](https://github.com/foorilla/ai-jobs-net-salaries/tree/23cb40f42448c8a2bb6d061acf99f75d420842c3), published under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The snapshot is included in `data/salaries_2023-07-02.csv`.

The source provides salary in local currency and its USD equivalent, job title, experience, employment type, employee residence, employer location, company size and remote working ratio. All monetary comparisons use the supplied USD values without adjustment for inflation. The 2023 figures cover only the period up to 2 July.

## Reported salaries by year

| Year | Reports | Median salary | Middle 50% | US employer share |
| --- | ---: | ---: | ---: | ---: |
| 2020 | 73 | $79,833 | $47,899 to $118,000 | 45.2% |
| 2021 | 218 | $83,872 | $54,094 to $138,750 | 45.4% |
| 2022 | 1,646 | $132,100 | $95,000 to $172,282 | 81.3% |
| 2023 | 3,649 | $149,600 | $110,680 to $195,000 | 88.1% |

![Median salary and interquartile range by year](docs/results/salary_by_year.jpg)

The median rose from $79,833 in 2020 to $149,600 in 2023. Over the same period, the share of reports from US employers increased from 45.2% to 88.1%. The change in the survey population makes it difficult to separate actual salary growth from a change in who submitted salary reports.

![Share of reports from US employers](docs/results/survey_composition.jpg)

Among full-time senior employees living and working for companies in the US, the median was $170,000 in 2021, $146,000 in 2022 and $160,000 in 2023. There were only 33 reports in this group in 2021, compared with 2,506 in 2023.

## Job titles and experience

![Median and middle half of reported salaries by job title](docs/results/salary_by_role.jpg)

| Experience | Reports | Median salary |
| --- | ---: | ---: |
| Entry | 362 | $75,000 |
| Mid-level | 1,083 | $103,000 |
| Senior | 3,961 | $152,500 |
| Executive | 180 | $195,150 |

Senior employees account for most of the survey reports. The differences between experience levels are descriptive and do not measure the increase in pay an individual would receive after a promotion.

## Remote and on-site work

The comparison below is restricted to full-time employees in 2023 whose residence and employer are both in the US. The results are grouped by experience to make the comparison more useful.

| Experience | On-site median (reports) | Remote median (reports) |
| --- | ---: | ---: |
| Entry | $120,000 (87) | $71,908 (47) |
| Mid-level | $128,000 (320) | $120,000 (118) |
| Senior | $160,000 (1,642) | $160,000 (864) |
| Executive | $189,750 (74) | $225,000 (38) |

Remote and on-site senior employees both had a median of $160,000. Executive salaries were higher among the remote reports, while entry-level salaries were higher among the on-site reports. Differences in job roles, employers and individual circumstances remain, so these figures do not establish a salary effect from working remotely. Hybrid groups were too small to include in this comparison.

## Salary prediction

I used reports from earlier years to select a model through two forward validation periods, 2021 and 2022. The selected method was then trained on all reports before 2023 and evaluated against the 3,649 reports from 2023. Salary, currency and year were not used as input features.

| Model | 2021 MAE | 2022 MAE | 2023 MAE |
| --- | ---: | ---: | ---: |
| Historical median | $49,257 | $62,049 | $52,973 |
| Group median | $44,464 | $39,481 | $43,941 |
| Ridge regression | $35,200 | $35,360 | $41,735 |
| Random forest | $38,819 | $39,020 | $42,641 |

![Mean absolute error on the 2023 holdout](docs/results/prediction_error.jpg)

Ridge regression produced the lowest average validation error. Its 2023 mean absolute error was $41,735, compared with $43,941 for a benchmark based on historical salary medians within employment groups. The model underestimated salaries by $11,679 on average. The median absolute error was $31,534.

An error band calculated using the 90th percentile of earlier validation errors extended about $69,807 either side of each estimate. Only 82.0% of the 2023 reports fell within that band. The model is therefore not suitable for making precise salary estimates, particularly when used outside the period represented in the data.

## Repeated records and sample coverage

There are 2,048 repeated rows beyond the first occurrence of each identical record. Identical reports may come from different individuals, so the primary analysis retains them. Removing them leaves 3,538 records. The 2023 median falls from $149,600 to $147,100 and the ridge model's mean absolute error increases from $41,735 to $43,520. Both versions of the analysis are available in the results.

The survey is voluntary, is concentrated in the US and does not contain respondent identifiers. It cannot establish national salary distributions, individual pay trajectories or causal effects. These findings concern historical survey reports rather than current market rates.

## Running the analysis

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_salary
python salary_analysis.py
```

The script writes the full aggregate analysis to `results/metrics.json` and generates the four charts. The [recorded results](docs/results/metrics.json) and [test run](https://github.com/LeonardLeo/Data-Analysis---Data-Professionals-Salaries--2020---2023-/actions/runs/47896986910) are also available.
