# One command per stage. Recipes are plain `uv run` calls so they work in cmd, PowerShell and bash.
# PyTorch comes in two builds. Use `make <target> TORCH=cpu` on a machine without an NVIDIA GPU.
TORCH ?= gpu
RUN = uv run --locked --extra $(TORCH)

.PHONY: help setup lint format test check-private gpu-check notebooks data eda same-part splits shortcuts

help:
	@echo Targets: setup, lint, format, test, check-private, gpu-check, notebooks, data, eda, same-part, splits, shortcuts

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

# Re-run the learning notebooks in place. They use drawn images only, so their output may be committed.
notebooks:
	$(RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/00_opencv_basics.ipynb notebooks/01_cv_tasks_overview.ipynb

# Check and unpack the archive, list every image, then check the dataset. See data/README.md.
data:
	$(RUN) python -m vision.data.download
	$(RUN) python -m vision.data.manifest
	$(RUN) python -m vision.data.checks

# Run the dataset notebook. The copy with MVTec images goes to results/local/, which git ignores.
eda:
	$(RUN) jupyter nbconvert --to notebook --execute --output-dir results/local notebooks/02_mvtec_eda.ipynb

# Find photos of the same part. The result is committed, so this is rarely needed. Takes minutes.
same-part:
	$(RUN) python -m vision.data.same_part

# Decide which image is used for what. Stops if anything leaks.
splits:
	$(RUN) python -m vision.data.splits

# Try to tell good from defective with trivial numbers such as brightness. Takes minutes.
shortcuts:
	$(RUN) python -m vision.shortcuts
