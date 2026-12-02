
FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

RUN uv sync --frozen --no-dev

COPY app.py ./

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000 8501

CMD ["sh", "-c", "uvicorn fraud_detection.api:app --host 0.0.0.0 --port 8000 --app-dir src & streamlit run app.py --server.address 0.0.0.0 --server.port 8501"]
