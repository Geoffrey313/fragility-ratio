# Data

This directory is intentionally empty in the repository.

## QSE level-1 order-book data (primary sample)

Full cross-section of the Qatar Stock Exchange, 216 trading sessions (January 2025 to
April 2026), raw MITCH session logs. Provided by Dimtech SAS; proprietary and not
redistributable. Researchers seeking access should contact the corresponding author
(jll@tsinghua.edu.cn).

Once the raw logs are available, point `code/config.yaml -> data.mitch_log_dir` at them and run
`make clean-data`. This populates:

```
data/clean/<session>/<symbol>_l1.parquet
```

which is the only input the analysis scripts read.

## External corroboration data

- **Crypto** (BTC, ETH, ADA level-1): public exchange data; clean with `code/02_clean_crypto.py`.
- **US mega-cap day**: one LOBSTER sample day (https://lobsterdata.com); clean with
  `code/02_clean_lobster.py`.

## No data? You can still verify the paper

Every aggregate number quoted in the manuscript is committed as CSV under `output/tables/`, and
all final figures are committed under `paper/figures/`, so `make paper` rebuilds the PDF without
any data access.
