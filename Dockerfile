FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
RUN python -m playwright install --with-deps chromium

COPY . /app
RUN chmod +x /app/start.sh

ENV PYTHONUNBUFFERED=1
ENV HEADLESS=true
ENV LOG_DIR=/data/logs
ENV LOG_ARCHIVE_DIR=/data/logs/archive
ENV JOURNAL_ARCHIVE_DIR=/data/logs/archive
ENV MODEL_DIR=/data/models

CMD ["/app/start.sh"]
