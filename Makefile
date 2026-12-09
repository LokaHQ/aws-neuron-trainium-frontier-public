SHELL := /bin/bash
.DEFAULT_GOAL := help

# Local CPU tooling reuses an activated environment; otherwise uv uses the lockfile.
UV_RUN := $(if $(VIRTUAL_ENV),,uv run --locked )

# Official Round 2 full-server reference topology.
LAUNCH_CMD := NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --compile
BASELINE_LAUNCH_CMD := NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS='--logical-nc-config=2' torchrun --standalone --nproc_per_node=64 autoresearch/runs/00-baseline/train.py
NEURON_VENV ?= /home/ubuntu/workspace/native_venv
ACTIVATE := source "$(NEURON_VENV)/bin/activate" &&
CHECKPOINT ?= out/final.pt

.PHONY: help lint check autoresearch-check hooks research research-ui train eval

help:
	@echo "Local: make lint / check / autoresearch-check / hooks"
	@echo "       make research ARGS=status   (or ARGS=validate)"
	@echo "       make research-ui            (local UI at http://localhost:8765)"
	@echo "Server: make train ARGS='...'      (LNC2, 64 ranks, native venv)"
	@echo "        make eval CHECKPOINT=out/final.pt"
	@echo "See docs/commands.md for setup and explicit training flags."

lint:
	$(UV_RUN)ruff check train.py inference.py prepare.py core_eval autoresearch

check:
	$(UV_RUN)python prepare.py check --train-py train.py --inference-py inference.py --launch-command "$(LAUNCH_CMD)"

autoresearch-check: lint check
	$(UV_RUN)python autoresearch/runner.py validate
	$(UV_RUN)python prepare.py check --train-py autoresearch/runs/00-baseline/train.py --inference-py autoresearch/runs/00-baseline/inference.py --launch-command "$(BASELINE_LAUNCH_CMD)"
	$(UV_RUN)python autoresearch/runs/00-baseline/support/check_phase2.py

hooks:
	$(UV_RUN)pre-commit install --hook-type pre-commit

research:
	python3 autoresearch/runner.py $(ARGS)

# Installs missing local UI dependencies, builds if needed and opens the browser.
research-ui:
	python3 autoresearch/ui.py $(ARGS)

train:
	$(ACTIVATE)$(LAUNCH_CMD) --device-type neuron $(ARGS)

eval:
	$(ACTIVATE)python prepare.py eval-public --device neuron --train-py train.py --seq-len 1024 --checkpoint "$(CHECKPOINT)"
