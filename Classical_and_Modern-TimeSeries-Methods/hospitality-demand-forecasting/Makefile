PYTHON ?= python

.PHONY: setup pipeline quick api app screenshots test readme all

setup:
	$(PYTHON) -m pip install -e ".[test]"
	$(PYTHON) -m playwright install chromium

pipeline:
	$(PYTHON) scripts/run_pipeline.py

quick:
	$(PYTHON) scripts/run_pipeline.py --quick

api:
	$(PYTHON) src/api/flask_app.py

app:
	$(PYTHON) -m streamlit run src/app/streamlit_app.py

screenshots:
	$(PYTHON) scripts/capture_screenshots.py

test:
	$(PYTHON) -m pytest -q

readme:
	$(PYTHON) scripts/update_readme.py

all: pipeline test screenshots readme
