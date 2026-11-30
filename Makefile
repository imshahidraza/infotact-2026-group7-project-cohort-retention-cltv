# Cohort Retention & CLTV - common tasks
export PYTHONPATH := src
PY ?= python

.PHONY: help install demo-data demo run notebooks test clean

help:
	@echo "make install     install dependencies"
	@echo "make demo        run the whole pipeline on the SYNTHETIC demo data -> reports/demo"
	@echo "make run         run the whole pipeline on the REAL data/events.csv -> reports/real"
	@echo "make notebooks   execute the four notebooks in place (uses real data if present, else demo)"
	@echo "make test        run the test-suite"

install:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

demo-data:
	$(PY) -m cohort_cltv.synthetic

demo:
	@test -f data/synthetic_events.csv || $(PY) -m cohort_cltv.synthetic
	$(PY) -m cohort_cltv.pipeline --data data/synthetic_events.csv

run:
	@test -f data/events.csv || (echo "data/events.csv not found. Download the Kaggle dataset first (see README)." && exit 1)
	$(PY) -m cohort_cltv.pipeline --data data/events.csv

notebooks:
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb

test:
	$(PY) -m pytest -q

clean:
	rm -rf outputs .pytest_cache notebooks/.ipynb_checkpoints
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
