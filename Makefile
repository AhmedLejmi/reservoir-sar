ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

.PHONY: install test serve api aoi scenes dashboard validate portfolio clean

install:
	$(PYTHON) -m pip install -e ".[dev,pipeline]"

serve:
	$(PYTHON) -m http.server 8000 --directory web

api:
	$(PYTHON) -m uvicorn reservoir_sar.serve:app --host 127.0.0.1 --port 8080

aoi:
	$(PYTHON) scripts/create_shasta_aoi.py

scenes:
	$(PYTHON) scripts/test.py

test:
	$(PYTHON) -m pytest -q
	$(PYTHON) -m ruff check src scripts tests
	$(PYTHON) -m ruff format --check src scripts tests

dashboard:
	$(PYTHON) scripts/build_dashboard.py

validate:
	$(PYTHON) scripts/run_shasta_temporal_validation.py

portfolio:
	$(PYTHON) scripts/build_dashboard.py
	$(PYTHON) scripts/generate_portfolio_assets.py
	$(PYTHON) scripts/build_pages_assets.py

clean:
	@echo "Clean generated dashboard data only:"
	@echo "Remove web/data/shasta.json manually if needed."
