FROM ghcr.io/astral-sh/uv:0.13.5 AS uv
FROM python:3.11-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project
COPY dah ./dah
ENV DAH_DATABASE=/data/runs.sqlite3 DAH_FINQA=/data/finqa PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["/app/.venv/bin/python", "-m", "uvicorn", "dah.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
