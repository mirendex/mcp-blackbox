FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[postgres,otel]"
COPY demo ./demo

RUN useradd --create-home --uid 10001 blackbox && mkdir -p /data && chown -R blackbox /data /app/demo
USER blackbox

ENV BLACKBOX_CONFIG=/app/demo/blackbox.yaml \
    BLACKBOX_DATABASE=sqlite:////data/blackbox.db

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/healthz')"
CMD ["blackbox", "serve", "--host", "0.0.0.0", "--port", "8765"]
