PYTHON ?= python

.PHONY: test train data-synth

test:
	$(PYTHON) -m pytest --cov --cov-report=term-missing

train:
	$(PYTHON) scripts/train.py

# Stand-in data until the instructor's real CSV is supplied. NOT market data.
data-synth:
	$(PYTHON) scripts/make_synthetic_csv.py data/raw/nvda.csv

.PHONY: api mock-market
api:
	$(PYTHON) -m nvda.api

mock-market:
	$(PYTHON) -m nvda.mock_market --port 9000
