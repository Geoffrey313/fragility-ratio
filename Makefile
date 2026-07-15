# Reproduction driver. The pipeline targets need the QSE data (see data/README.md);
# the committed CSVs in output/tables/ let you verify results without it.

PY   := python3
CODE := code

.PHONY: clean-data tables figures

clean-data:
	cd $(CODE) && $(PY) 02_clean_qse.py

tables:
	cd $(CODE) && $(PY) benchmark_horserace.py
	cd $(CODE) && $(PY) m4_classical_illiquidity.py
	cd $(CODE) && $(PY) signal_gating_decision.py
	cd $(CODE) && $(PY) m3_gating_pnl.py
	cd $(CODE) && $(PY) m5_m9_robustness.py
	cd $(CODE) && $(PY) 20_threshold_estimation.py
	cd $(CODE) && $(PY) re_vs_lambda_incremental.py
	cd $(CODE) && $(PY) iran_war_event_study.py
	cd $(CODE) && $(PY) iran_war_rdd.py
	cd $(CODE) && $(PY) vpin_benchmark.py
	cd $(CODE) && $(PY) m_quoting_microprice.py

figures:
	cd $(CODE) && $(PY) m_qf_figures.py
	cd $(CODE) && $(PY) m_qf_novel_figs.py
	cd $(CODE) && $(PY) m_quoting_microprice.py
