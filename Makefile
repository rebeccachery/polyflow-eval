.DEFAULT_GOAL := help
.PHONY: help install test demo agent-demo check rescore asr-report regenerate clean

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
AGENT_SEED    := data/seed/ht_agent_seed_v0.jsonl
AGENT_CONFIG  := configs/agent_demo.json
AGENT_EXAMPLE := examples/agent_demo_report.md
# Must match the command recorded in data/README.md and the manifest.
GENERATE_ARGS := --count 100 --seed 0 --created-at 2026-11-10
BUILD      := build/make
ASR_DATA   := data/exports/cmu_ht_v0.jsonl
ASR_RUNS   := runs/asr/cmu_ht_v0
ASR_REPORT := reports/asr/cmu_ht_v0
ASR_REPORT_ARGS := --baseline facebook/mms-1b-all \
	--spot-check data/review/cmu_ht_v0.spot_check.json --decisions data/review/cmu_ht_v0.decisions.jsonl \
	--spot-check-dataset data/external/cmu_ht_v0/tasks.jsonl
# $(1): folder to write the report to
define score_and_report
	@rm -rf $(ASR_RUNS)/scored
	@for run in $(ASR_RUNS)/transcripts/*/; do \
		$(CLI) evaluate --model precomputed --predictions $${run}predictions.jsonl --dataset $(ASR_DATA) \
			--split test --allow-unreviewed --output $(ASR_RUNS)/scored/$$(basename $$run) > /dev/null || exit 1; \
	done
	$(CLI) asr-report $(ASR_RUNS)/scored/* --output $(1) $(ASR_REPORT_ARGS)
endef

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

agent-demo: ## Run the agent-evaluation pipeline (simulated tools) and write demo-agent/report.md
	$(CLI) demo --config $(AGENT_CONFIG) --output demo-agent

check: ## Validate the committed data and confirm saved results are current
	$(CLI) inspect $(SEED)
	$(CLI) inspect $(AGENT_SEED)
	$(CLI) inspect $(SYNTHETIC)
	@mkdir -p $(BUILD)
	$(CLI) validate $(SYNTHETIC) --output $(BUILD)/validation.jsonl
	@cmp -s $(BUILD)/validation.jsonl $(VALIDATION) || \
		{ echo "$(VALIDATION) is out of date; run 'make regenerate'"; exit 1; }
	@echo "Committed data is valid and its saved validation results are current."

rescore: ## Score the committed ASR transcripts again and confirm the committed report matches
	$(call score_and_report,$(BUILD)/asr)
	@for f in asr_report.md asr_report.json; do cmp $(BUILD)/asr/$$f $(ASR_REPORT)/$$f || \
		{ echo "$(ASR_REPORT)/$$f does not match; if transcripts were added, run 'make asr-report'"; exit 1; }; done
	@echo "The committed ASR report matches the committed transcripts."

asr-report: ## Rebuild the committed ASR report (after adding transcripts)
	$(call score_and_report,$(ASR_REPORT))

regenerate: ## Rebuild the committed generated files (synthetic set, validation, example report)
	$(CLI) generate $(GENERATE_ARGS)
	$(CLI) validate $(SYNTHETIC)
	@rm -rf $(BUILD)/demo
	$(CLI) demo --output $(BUILD)/demo
	cp $(BUILD)/demo/report.md $(EXAMPLE)
	@rm -rf $(BUILD)/agent-demo
	$(CLI) demo --config $(AGENT_CONFIG) --output $(BUILD)/agent-demo
	cp $(BUILD)/agent-demo/report.md $(AGENT_EXAMPLE)
	@echo "Regenerated. If the report changed, re-copy the excerpt in README.md section 11."

clean: ## Remove generated and cached files
	rm -rf build demo demo-agent runs reports .pytest_cache
	find . -name __pycache__ -type d -prune -not -path './$(VENV)/*' -exec rm -rf {} +
