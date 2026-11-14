.DEFAULT_GOAL := help
.PHONY: help install test demo check regenerate clean

PYTHON ?= python3
VENV   := .venv
# Use the project virtualenv once `make install` has created it; otherwise the
# current interpreter (which is what CI uses).
PY     := $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,$(PYTHON))
CLI    := $(PY) -m polyflow_eval

SEED       := data/seed/ht_seed_v0.jsonl
SYNTHETIC  := data/synthetic/ht_synthetic_v0.jsonl
VALIDATION := data/validation/ht_synthetic_v0.validation.jsonl
EXAMPLE    := examples/demo_report.md
# Must match the command recorded in data/README.md and the manifest.
GENERATE_ARGS := --count 100 --seed 0 --created-at 2026-11-10
BUILD      := build/make

help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install: ## Create .venv and install the package with pytest
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --upgrade pip
	$(VENV)/bin/python -m pip install -e ".[dev]"

test: ## Run the test suite
	$(PY) -m pytest

demo: ## Run the whole pipeline and write demo/report.md
	$(CLI) demo

check: ## Validate the committed data and confirm saved results are current
	$(CLI) inspect $(SEED)
	$(CLI) inspect $(SYNTHETIC)
	@mkdir -p $(BUILD)
	$(CLI) validate $(SYNTHETIC) --output $(BUILD)/validation.jsonl
	@cmp -s $(BUILD)/validation.jsonl $(VALIDATION) || \
		{ echo "$(VALIDATION) is out of date; run 'make regenerate'"; exit 1; }
	@echo "Committed data is valid and its saved validation results are current."

regenerate: ## Rebuild the committed generated files (synthetic set, validation, example report)
	$(CLI) generate $(GENERATE_ARGS)
	$(CLI) validate $(SYNTHETIC)
	@rm -rf $(BUILD)/demo
	$(CLI) demo --output $(BUILD)/demo
	cp $(BUILD)/demo/report.md $(EXAMPLE)
	@echo "Regenerated. If the report changed, re-copy the excerpt in README.md section 11."

clean: ## Remove generated and cached files
	rm -rf build demo runs reports .pytest_cache
	find . -name __pycache__ -type d -prune -not -path './$(VENV)/*' -exec rm -rf {} +
