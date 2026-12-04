PYTHON ?= .\\.conda-env\\python.exe

.PHONY: test dashboard validate portfolio clean

test:
	$(PYTHON) -m pytest -q
	$(PYTHON) -m ruff check src scripts tests test.py
	$(PYTHON) -m ruff format --check src scripts tests test.py

dashboard:
	$(PYTHON) scripts/build_dashboard.py

validate:
	$(PYTHON) scripts/run_shasta_temporal_validation.py

portfolio:
	$(PYTHON) scripts/build_dashboard.py
	$(PYTHON) scripts/generate_portfolio_assets.py

clean:
	@echo "Clean generated dashboard data only:"
	@echo "Remove web/data/shasta.json manually if needed."
