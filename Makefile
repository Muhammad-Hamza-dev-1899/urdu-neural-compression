PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PYTEST := $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)
RUFF := $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)

.PHONY: test lint data baselines reproduce demo extensions attention

test:
	$(PYTEST) --cov=urducomp --cov-report=term-missing

lint:
	$(RUFF) check .
	$(RUFF) format --check .

data:
	$(PYTHON) scripts/download_data.py
	$(PYTHON) scripts/prepare_data.py
	$(PYTHON) scripts/make_edge_cases.py
	sha256sum -c data/SPLITS.sha256

baselines:
	$(PYTHON) scripts/baselines.py

reproduce:
	@if [ ! -f data/processed/test/test_combined.txt ]; then \
		$(PYTHON) scripts/download_data.py && \
		$(PYTHON) scripts/prepare_data.py --verify-existing; \
	fi
	$(PYTHON) scripts/make_edge_cases.py
	sha256sum -c data/SPLITS.sha256
	$(PYTHON) scripts/baselines.py
	$(PYTHON) scripts/benchmark.py --include-mixture --workers 6
	$(PYTHON) scripts/verify_determinism.py
	$(PYTHON) scripts/plot_results.py
	$(PYTHON) scripts/verify_report.py

demo:
	$(PYTHON) scripts/demo.py

# Attention analysis on validation text: entropy, distance, word-boundary and diacritic tracking,
# and the effective rank of each head's query-key product.
attention:
	$(PYTHON) scripts/analyze_attention.py
	$(PYTHON) scripts/plot_attention.py
	$(PYTHON) scripts/verify_report.py

# M8 extensions: int8 weights, escape ablation, online learning / gated mixture on held-out test,
# parallel block coding speed, summary tables, figures, and the interactive surprisal page.
extensions:
	$(PYTHON) scripts/quantize_model.py
	$(PYTHON) scripts/ngram_smoothing_ablation.py --workers 4
	$(PYTHON) scripts/benchmark_extensions.py --adapt-lr 3e-5 --mix-lr 0.005 --workers 8 --skip-done
	$(PYTHON) scripts/chunked_speed.py
	$(PYTHON) scripts/summarize_extensions.py
	$(PYTHON) scripts/plot_extensions.py
	$(PYTHON) scripts/surprisal_map.py
	$(PYTHON) scripts/surprisal_map.py --file data/processed/val/val_wiki.txt --out results/surprisal_sample_wiki.json
	$(PYTHON) scripts/build_surprisal_page.py
	$(PYTHON) scripts/verify_report.py
