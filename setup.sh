#!/usr/bin/env bash
#
# setup.sh. One shot bootstrap script for the project.
# Creates a virtual environment, installs pinned dependencies,
# compiles numba kernels ahead of time, and sanity checks network.
#
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

echo "Step one. Creating virtual environment in ${VENV_DIR}"
${PYTHON_BIN} -m venv "${VENV_DIR}"
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools

echo "Step two. Installing pinned dependencies"
pip install -r requirements.txt

echo "Step three. Installing the package in editable mode"
pip install -e .

echo "Step four. Warming up numba kernels"
python -c "from taylor_rule_ru.econometrics.hp_filter import hp_filter; from taylor_rule_ru.econometrics.hac import newey_west_hac; import numpy as np; x=np.sin(np.linspace(0,10,120)); hp_filter(x, 129600.0); newey_west_hac(np.random.randn(100,3), 4); print('numba kernels ready')"

echo "Step five. Sanity checking network connectivity to data providers"
python -c "import requests; [requests.head(u, timeout=5) for u in ['https://fred.stlouisfed.org', 'https://www.cbr.ru', 'https://www.eia.gov', 'https://rosstat.gov.ru']]; print('data providers reachable')" || echo "At least one provider is not reachable. Cached snapshots under data/raw/ will be used."

echo "Done. Activate the environment with: source ${VENV_DIR}/bin/activate"
