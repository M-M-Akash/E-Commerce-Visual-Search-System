# Backend image, shared by the API, the indexing worker, migrations and the model export.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/data/huggingface \
    ML_ONNX_DIR=/data/models

WORKDIR /app

# Dependencies first, so editing the code does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv==0.11.28 \
    && uv sync --frozen --no-cache --no-default-groups --group export \
    && pip uninstall -y uv

COPY alembic.ini ./
COPY migrations ./migrations
COPY src ./src

# Not root. The volumes mounted on /data take this ownership when first created.
RUN useradd --uid 1000 --create-home app \
    && mkdir -p /data/models /data/huggingface \
    && chown -R app:app /data
USER app

EXPOSE 8000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
