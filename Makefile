PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PYTEST := $(if $(wildcard .venv/bin/pytest),.venv/bin/pytest,pytest)
RUFF := $(if $(wildcard .venv/bin/ruff),.venv/bin/ruff,ruff)

.PHONY: test lint data baselines reproduce demo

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
