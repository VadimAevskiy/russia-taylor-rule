PYTHON ?= python
VENV ?= .venv

.PHONY: help install install-test install-dev setup doctor data estimate tables figures strategies report all test clean

help:
	@echo "Available targets"
	@echo "  install        Install runtime dependencies only"
	@echo "  install-test   Install runtime plus pytest extras"
	@echo "  install-dev    Install runtime plus every optional group"
	@echo "  doctor         Report which optional groups are present"
	@echo "  setup          Bootstrap the environment with setup.sh"
	@echo "  data           Download and process input series"
	@echo "  estimate       Estimate all fifteen specifications on all samples"
	@echo "  tables         Write tables 2.2 to 2.6"
	@echo "  figures        Write figures 2.1 to 2.3"
	@echo "  strategies     Backtest the three systematic strategies"
	@echo "  report         Assemble LaTeX source and compile the PDF report"
	@echo "  all            Full pipeline including the report"
	@echo "  test           Run the pytest suite"
	@echo "  clean          Remove artefacts under results and caches"

install:
	pip install -e .

install-test:
	pip install -e ".[test]"

install-dev:
	pip install -e ".[dev]"

doctor:
	$(PYTHON) -m taylor_rule_ru.cli doctor

setup:
	bash setup.sh

data:
	$(PYTHON) scripts/01_download_data.py

estimate:
	$(PYTHON) scripts/02_estimate_all.py

tables:
	$(PYTHON) scripts/03_make_tables.py

figures:
	$(PYTHON) scripts/04_make_figures.py

strategies:
	$(PYTHON) scripts/05_run_strategies.py

report:
	$(PYTHON) scripts/06_make_report.py

all: data estimate tables figures strategies report

test:
	pytest -q

clean:
	rm -rf results/tables/*.csv results/figures/*.png results/strategies/*.csv
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
