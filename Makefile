PYTHON ?= python

.PHONY: test data-synth

test:
	$(PYTHON) -m pytest --cov --cov-report=term-missing

# Stand-in data until the instructor's real CSV is supplied. NOT market data.
data-synth:
	$(PYTHON) scripts/make_synthetic_csv.py data/raw/nvda.csv
