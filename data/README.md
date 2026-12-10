# Dataset Source & Provenance

- **Dataset:** Agency for Healthcare Research and Quality (AHRQ) — Medical Expenditure Panel Survey (MEPS), Household Component **HC-251 (2023 Full-Year Consolidated Data File)**
- **Official Portal:** https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251
- **Direct Public-Use Stata Archive:** https://meps.ahrq.gov/mepsweb/data_files/pufs/h251/h251dta.zip
- **Access Date:** `2026-12-08`
- **License / Terms:** U.S. Federal Public-Use Microdata File (AHRQ MEPS PUF; free for academic/research use, no confidential personal identifiers; follow AHRQ citation guidelines).
- **Reproducibility:** Rather than committing the raw 5 MB archive or large Stata file into version control, run:

```bash
python scripts/fetch_data.py
```

This downloads `h251dta.zip` directly from AHRQ into `data/raw/`, filters the **18,919** respondents (`1,374` raw columns) down to **14,768** full-year in-scope adult respondents (`AGE23X >= 18` and `PERWT23F > 0`), decodes AHRQ missing reserve codes (`-1, -7, -8, -15`), verifies exclusion of all post-event utilization and payer-component leakage variables, and writes `data/processed/meps_2023_adults.csv` alongside `data/processed/cohort_audit.json`.
