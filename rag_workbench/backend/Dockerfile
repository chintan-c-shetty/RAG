FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/hf_cache

WORKDIR /app

# Dependencies first, so code changes don't reinstall torch.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml alembic.ini ./
COPY alembic ./alembic
COPY src ./src
RUN pip install --no-deps .

EXPOSE 8000
CMD ["uvicorn", "rag_workbench.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
