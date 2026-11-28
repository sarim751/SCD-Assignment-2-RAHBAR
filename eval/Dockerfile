FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir --only-binary=:all: httpx==0.28.1 pyyaml==6.0.2

COPY run_part_b.py release_gate.py embeddings.py golden.jsonl gate_thresholds.yaml /app/eval/
COPY datasets/embedding_pairs.json /app/eval/datasets/

RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER 10001

ENTRYPOINT ["python"]
