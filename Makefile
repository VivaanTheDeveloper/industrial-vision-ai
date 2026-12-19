# One command per stage. Recipes are plain `uv run` calls so they work in cmd, PowerShell and bash.
# PyTorch comes in two builds. Use `make <target> TORCH=cpu` on a machine without an NVIDIA GPU.
TORCH ?= gpu
RUN = uv run --locked --extra $(TORCH)

.PHONY: help setup lint format test check-private gpu-check

help:
	@echo Targets: setup, lint, format, test, check-private, gpu-check

setup:
	uv sync --locked --extra $(TORCH)

lint:
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

test:
	$(RUN) pytest --cov=vision --cov-report=term-missing

# Look through the whole git history for private files, data and weights. Run before every push.
check-private:
	$(RUN) python scripts/check_private.py

# Show whether PyTorch can use the GPU.
gpu-check:
	$(RUN) python scripts/gpu_check.py
