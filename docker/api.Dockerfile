# The inspection service. It runs the exported models with ONNX Runtime, so PyTorch is not inside.
# Models and data are never copied into the image. docker-compose.yml connects their folders.

FROM python:3.11-slim AS packages
COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Only these two files decide which packages are needed. Docker repeats this slow step only when
# they change, not after every change to the code.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-cache --no-install-project --no-default-groups --group api

# A fresh start, so that uv and other tools for building do not stay in the final image.
FROM python:3.11-slim
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app:/app/src PYTHONUNBUFFERED=1 VISION_HISTORY=/history
# An ordinary user. If somebody breaks into the service, they are not the administrator.
RUN useradd --uid 1000 --no-create-home inspector && mkdir /history && chown inspector /history
WORKDIR /app
COPY --from=packages /app/.venv .venv
COPY configs configs
COPY results/thresholds.json results/final_test.json results/
COPY src src
COPY api api
USER inspector
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
