# Data Science Salaries from 2020 to 2023

This project compares reported salaries in data science and related roles, using the July 2023 snapshot of the aijobs.net salary survey. It examines differences by job title, experience, location and working arrangement, and tests salary prediction on a later year.

## Data

The dataset is the [2 July 2023 snapshot](https://github.com/foorilla/ai-jobs-net-salaries/blob/23cb40f42448c8a2bb6d061acf99f75d420842c3/salaries.csv) published by aijobs.net under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The file contains 5,586 anonymous salary reports, not a representative sample of all employees. The 2023 records cover only the period up to the snapshot date. Amounts use the supplied USD conversion and are not inflation adjusted.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_salary
python salary_analysis.py
```

The analysis compares median salaries and interquartile ranges for groups with at least 30 reports. It retains identical records in the primary analysis because there are no respondent IDs, and repeats the analysis after removing exact duplicates. The prediction models are chosen using earlier-year validation and evaluated on 2023 records, with all salary fields excluded from the predictors.
