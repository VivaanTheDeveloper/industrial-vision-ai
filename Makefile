# One command per stage. Recipes are plain `uv run` calls so they work in cmd, PowerShell and bash.
# PyTorch comes in two builds. Use `make <target> TORCH=cpu` on a machine without an NVIDIA GPU.
TORCH ?= gpu
RUN = uv run --locked --extra $(TORCH)

.PHONY: help setup lint format test check-private gpu-check notebooks data eda same-part splits shortcuts benchmark-accuracy compare-anomalib train localise readme-figure compare-supervised calibrate rehearse final-test export check-onnx benchmark conveyor serve dashboard demo-model smoke-test

help:
	@echo Targets: setup, lint, format, test, check-private, gpu-check, notebooks, data, eda, same-part, splits, shortcuts, benchmark-accuracy, compare-anomalib, train, localise, readme-figure, compare-supervised, calibrate, rehearse, final-test, export, check-onnx, benchmark, conveyor, serve, dashboard, demo-model, smoke-test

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

# Test the baseline and PatchCore on all 15 categories. Continues where it stopped.
benchmark-accuracy:
	$(RUN) python -m vision.standard_benchmark

# Check our PatchCore against anomalib's, in a temporary environment. Needs an NVIDIA GPU.
compare-anomalib:
	uv run --no-project --python 3.11 --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match --with torch==2.14.1+cu126 --with torchvision==0.29.1+cu126 --with anomalib==2.9.1 --with-editable . python scripts/compare_with_anomalib.py

# Build the memory banks that the demo uses. They are saved in models/, which git ignores.
train:
	$(RUN) python -m vision.train

# Choose pixel thresholds, measure the boxes on the calibration images and draw examples.
localise:
	$(RUN) python -m vision.localisation_report

# Draw the README example and the live demo. They use washers drawn in code, so they may be published.
readme-figure: demo-model
	$(RUN) python scripts/draw_readme_figure.py
	$(RUN) python -m scripts.draw_demo_gif

# Compare PatchCore with supervised models on the focus categories. Run `make train` first.
compare-supervised:
	$(RUN) python -m vision.supervised_comparison

# Choose all thresholds and train the final classifiers. Commit the result before the final test.
calibrate:
	$(RUN) python -m vision.freeze

# Run the final test on calibration images, to find mistakes without opening the held-out ones.
rehearse:
	$(RUN) python -m vision.final_test --rehearsal

# The final test on the held-out images. Never overwrites an existing result.
final-test:
	$(RUN) python -m vision.final_test

# Export the tested PatchCore models to ONNX, in models/onnx/.
export:
	$(RUN) python -m vision.models.export_onnx

# Check that the exported models give the same answers as PyTorch.
check-onnx:
	$(RUN) python -m vision.onnx_agreement

# Measure the time per image. Close other programs and plug in the laptop first.
benchmark:
	$(RUN) python -m vision.benchmark

# Watch the model inspect parts. Example: make conveyor CATEGORY=transistor RATE=3
CATEGORY ?= cable
RATE ?= 2
conveyor:
	$(RUN) python -m vision.stream --category $(CATEGORY) --rate $(RATE)

# Start the inspection service. Its description is at http://localhost:8000/docs
serve:
	$(RUN) uvicorn api.main:app --host 127.0.0.1 --port 8000

# Start the dashboard at http://localhost:8501. The service must run already.
dashboard:
	$(RUN) python -m streamlit run dashboard/app.py --server.address 127.0.0.1

# Train a small model on drawn washers, for the Docker demo without MVTec. Takes about a minute.
demo-model:
	$(RUN) python -m scripts.make_demo_model

# Check the running Docker demo.
smoke-test:
	$(RUN) python -m scripts.smoke_test
	docker compose -f docker-compose.yml -f docker-compose.demo.yml exec -T dashboard python - < scripts/check_pages.py
