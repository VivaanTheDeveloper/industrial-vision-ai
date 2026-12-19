# The dashboard. It has no model and only talks to the API.

FROM python:3.11-slim AS packages
COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-cache --only-group dashboard

FROM python:3.11-slim
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app:/app/src PYTHONUNBUFFERED=1
RUN useradd --uid 1000 --create-home inspector
WORKDIR /app
COPY --from=packages /app/.venv .venv
COPY .streamlit .streamlit
COPY results results
# The pace of the conveyor is the only thing shared with the rest of the project.
COPY src/vision/__init__.py src/vision/pace.py src/vision/
COPY dashboard dashboard
USER inspector
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address", "0.0.0.0", "--server.headless", "true"]
