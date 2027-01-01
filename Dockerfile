FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NEUROREPAIR_ENABLE_CLOUD=0

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY ai-engine/requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-cache-dir \
    -r /tmp/requirements.txt \
    && python -m pip check

RUN useradd --create-home --uid 10001 neurorepair

COPY --chown=neurorepair:neurorepair ai-engine/ /app/ai-engine/
COPY --chown=neurorepair:neurorepair benchmarks/ /app/benchmarks/

USER neurorepair

WORKDIR /app/ai-engine

EXPOSE 8001

CMD ["python", "-m", "uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8001"]
