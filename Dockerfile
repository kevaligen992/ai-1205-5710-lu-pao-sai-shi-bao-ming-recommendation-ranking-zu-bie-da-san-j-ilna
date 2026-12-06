FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY requirements.txt ./
COPY pyproject.toml ./
COPY configs ./configs
COPY src ./src
COPY sample_data ./sample_data
COPY docs ./docs
COPY tests ./tests

EXPOSE 8000

CMD ["python3", "-m", "marathon_race_rank.server", "--host", "0.0.0.0", "--port", "8000"]
