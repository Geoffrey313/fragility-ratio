# The fragility ratio Λ: when order-book imbalance fails

Empirical code and results for a study by Geoffrey Ducournau (Dimtech SAS) and Jinliang Li
(PBC School of Finance, Tsinghua University).

Order-book imbalance is one of the most widely used short-horizon directional signals, but its
reliability is state-dependent. We show that a simple book-side ratio, the relative bid–ask
spread over top-of-book depth (Λ = S/ν, the **fragility ratio**), forecasts impending
imbalance-signal failure better than realized volatility at every horizon tested, while
flow-toxicity (VPIN, OFI) and classical illiquidity measures sit at chance. Used as an abstention
gate, Λ raises acted directional accuracy from 0.556 to 0.601 at 30% coverage.

## Repository layout

```
code/             the full empirical pipeline (Python 3, flat directory, config-driven)
output/tables/    committed result CSVs: every headline number can be checked here
data/             NOT committed (proprietary); see data/README.md for access
```

## Reproducing the results

The committed CSVs in `output/tables/` already contain every headline number, so the results can
be inspected directly. To regenerate them from raw data (requires the QSE L1 data; see
`data/README.md`):

```
# edit code/config.yaml -> data.mitch_log_dir, then:
make clean-data     # raw session logs -> data/clean/<session>/<symbol>_l1.parquet
make tables         # all result CSVs   -> code/output/tables/
make figures        # regenerate plots  -> output/figures/  (local only, not committed)
```

Python dependencies: `numpy`, `pandas`, `pyarrow`, `pyyaml`, `matplotlib`, `scikit-learn`.

## Result map

| Result | Script |
|---|---|
| AUC benchmark horse-race | `code/benchmark_horserace.py` |
| Classical illiquidity comparison | `code/m4_classical_illiquidity.py` |
| Gating accuracy vs coverage | `code/signal_gating_decision.py` |
| Gating economics | `code/m3_gating_pnl.py` |
| Reliability law, fragility time series | `code/m_qf_novel_figs.py` |
| Micro-price filtration curve | `code/m_quoting_microprice.py` |
| Horizon plateau + move-rate terciles | `code/m5_m9_robustness.py` |
| No-discrete-threshold falsification | `code/20_threshold_estimation.py` |
| Velocity-composite null | `code/re_vs_lambda_incremental.py` |
| Iran-war window comparison / onset RDD | `code/iran_war_event_study.py`, `code/iran_war_rdd.py` |
| VPIN construction check | `code/vpin_benchmark.py` |
| Crypto corroboration | `code/02_clean_crypto.py`, `code/crypto_analysis.py` |
| US mega-cap day | `code/02_clean_lobster.py` |

All headline comparisons use a strict chronological hold-out (late 40% of sessions), used once,
with instrument-clustered bootstrap inference throughout.

## Data availability

The QSE level-1 order-book data were provided by Dimtech SAS and cannot be redistributed.
Researchers seeking access should contact the corresponding author (jll@tsinghua.edu.cn). The
committed CSVs in `output/tables/` contain every aggregate result. External corroboration uses
public crypto exchange data and one LOBSTER sample day (both obtainable from their providers).
