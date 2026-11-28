FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir httpx==0.28.1 pyyaml==6.0.2

COPY . /app/eval

RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER 10001

ENTRYPOINT ["python"]
