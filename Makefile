PY ?= python

.PHONY: dump evaluate tables figures deploy lint

dump:            ## per-frame predictions of the pipeline and the variance head (GPU)
	$(PY) scripts/dump_predictions.py
	$(PY) scripts/dump_variance.py

evaluate:        ## synthetic levels A, B and C, the shift study and the calibration files (CPU)
	$(PY) scripts/run_level_a.py
	$(PY) scripts/run_level_b.py
	$(PY) scripts/run_level_c.py
	$(PY) scripts/run_shift_matrix.py
	$(PY) scripts/build_calibration.py

deploy:          ## ONNX export, comparison with PyTorch, latency (GPU)
	$(PY) scripts/export_onnx.py --fp16
	$(PY) scripts/check_onnx_parity.py
	$(PY) scripts/bench.py

tables:          ## results/TABLES.md
	$(PY) scripts/make_tables.py

figures:         ## assets/*.png
	$(PY) scripts/make_figures.py

lint:
	ruff check src scripts
	ruff format --check src scripts
