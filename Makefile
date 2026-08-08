.DEFAULT_GOAL := help
SHELL := /bin/bash

VENV    := .venv
PY      := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
INGEST  := $(VENV)/bin/prism-ingest
UVICORN := $(VENV)/bin/uvicorn

.PHONY: help setup solr-install solr-start solr-stop solr-restart solr-create solr-recreate \
        solr-status solr-logs abo-download abo-normalize abo-load abo abo-smoke abo-images \
        search-api test lint clean clean-all up

help:
	@echo "Prism — multimodal product discovery"
	@echo ""
	@echo "  make up             one-shot: venv, Solr, core, ABO smoke load, API"
	@echo ""
	@echo "  Setup"
	@echo "    setup             create .venv and install all packages"
	@echo ""
	@echo "  Solr"
	@echo "    solr-start        download (first run) and start Solr 9.10.1"
	@echo "    solr-create       create/sync the prism_catalog core from solr/configsets"
	@echo "    solr-recreate     wipe the core and rebuild it (after a schema change)"
	@echo "    solr-status       is it up, and how many docs"
	@echo "    solr-stop         stop it"
	@echo "    solr-logs         tail the log"
	@echo ""
	@echo "  Data"
	@echo "    abo-smoke         download + index 2,000 ABO products (fast, ~2 min)"
	@echo "    abo               download + index the full ~147k catalog"
	@echo "    abo-images        fetch the 3.25GB image archive (Phase 2 only)"
	@echo ""
	@echo "  Services"
	@echo "    search-api        run prism-search on :$(SEARCH_PORT)"
	@echo "    test              run the test suite"

$(VENV):
	python3 -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip

setup: $(VENV)
	@echo "==> installing packages (editable)"
	$(PIP) install --quiet -e packages/contracts
	$(PIP) install --quiet -e services/ingest
	$(PIP) install --quiet -e "services/search[dev]"
	@echo "==> ready"

# ---------------------------------------------------------------- Solr

solr-install:  ; @scripts/solr.sh install
solr-start:    ; @scripts/solr.sh start
solr-stop:     ; @scripts/solr.sh stop
solr-restart:  ; @scripts/solr.sh restart
solr-create:   ; @scripts/solr.sh create
solr-recreate: ; @scripts/solr.sh recreate
solr-status:   ; @scripts/solr.sh status
solr-logs:     ; @scripts/solr.sh logs

# ---------------------------------------------------------------- Data

abo-download:  setup ; $(INGEST) download  --dataset abo
abo-normalize: setup ; $(INGEST) normalize --dataset abo
abo-load:      setup ; $(INGEST) load      --dataset abo --replace
abo-images:    setup ; $(INGEST) images    --dataset abo

abo: setup
	$(INGEST) run --dataset abo

# 2k products is enough to exercise the whole path — schema, facets, ranking — without
# waiting on the full parse. Use this while iterating on the schema.
abo-smoke: setup
	$(INGEST) download  --dataset abo
	$(INGEST) normalize --dataset abo --limit 2000
	$(INGEST) load      --dataset abo --replace

# ---------------------------------------------------------------- Services

# 8010 rather than 8000: 8000 is the most-squatted port on any dev machine, and a silent
# clash with someone else's server is a confusing way to lose ten minutes.
SEARCH_PORT ?= 8010

search-api: setup
	$(UVICORN) prism_search.app:app --reload --port $(SEARCH_PORT) --app-dir services/search

test: setup
	$(VENV)/bin/pytest -q services packages

# ---------------------------------------------------------------- Meta

up:
	@$(MAKE) setup
	@$(MAKE) solr-start
	@$(MAKE) solr-create
	@$(MAKE) abo-smoke
	@$(MAKE) solr-status
	@echo ""
	@echo "Solr admin:  http://localhost:8983/solr/#/prism_catalog/query"
	@echo "Next:        make search-api    then    curl 'localhost:$(SEARCH_PORT)/search?q=leather+chair'"

clean:
	rm -rf $(VENV) .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

# Also drops the Solr distribution, its index, and every downloaded dataset.
clean-all: clean
	-@scripts/solr.sh stop
	rm -rf .solr data
