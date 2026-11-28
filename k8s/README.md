# RAHBAR RAGOps on Kubernetes — Fresh Cluster Deployment Guide

This guide brings a fresh Minikube cluster to a fully working RAGOps pipeline.

## Prerequisites
- Docker Desktop / Docker Engine running
- `minikube >= 1.32.0` and `kubectl`
- Ollama running on the host with `nomic-embed-text` and `qwen2.5:0.5b` (or `llama3.2:3b`) pulled:
  ```bash
  ollama pull nomic-embed-text
  ollama pull qwen2.5:0.5b
  ```

## 1. Start Minikube Cluster
```bash
minikube start --driver=docker --cni=calico --memory=6144 --cpus=4
minikube addons enable metrics-server
minikube addons enable ingress
```

## 2. Build & Load Container Images
```bash
docker build -t rahbar-api:latest api/
docker build -t rahbar-indexer:latest indexer/
docker build -t rahbar-ui:latest ui/
docker build -t rahbar-eval:latest eval/

minikube image load rahbar-api:latest
minikube image load rahbar-indexer:latest
minikube image load rahbar-ui:latest
minikube image load rahbar-eval:latest
```

## 3. Create Namespace & Secrets
```bash
kubectl create namespace rahbar --dry-run=client -o yaml | kubectl apply -f -
kubectl create secret generic rahbar-secret -n rahbar \
  --from-literal=LLM_API_KEY="${LLM_API_KEY:-placeholder}" \
  --dry-run=client -o yaml | kubectl apply -f -
```

## 4. Deploy Core Infrastructure & PVCs
```bash
kubectl apply -k k8s/overlays/dev
kubectl rollout status statefulset/chroma -n rahbar --timeout=180s
kubectl rollout status deployment/redis -n rahbar --timeout=120s
```

## 5. Seed the Data Lake PVC & Run Ingestion Job (Part A)
Copy `data/batch_a` and `data/batch_b` onto `rahbar-data-pvc` (using a temporary helper pod or `kubectl cp` into the indexer/helper pod), then run the ingestion Job:
```bash
kubectl delete job indexer -n rahbar --ignore-not-found
kubectl apply -f k8s/base/indexer-job.yaml
kubectl wait --for=condition=complete job/indexer -n rahbar --timeout=300s
kubectl logs job/indexer -n rahbar
```

Once indexed, verify the API is ready:
```bash
kubectl rollout status deployment/api -n rahbar --timeout=120s
```

## 6. Run Offline Evaluation & Release Gate Job (Part B & C)
```bash
kubectl delete job rahbar-eval -n rahbar --ignore-not-found
kubectl apply -f k8s/eval-job.yaml
kubectl wait --for=condition=complete job/rahbar-eval -n rahbar --timeout=300s
kubectl logs job/rahbar-eval -n rahbar
```

## 7. Controlled Candidate Release & Rollback (Part C3 & F3)
```bash
# 1. Index candidate collection (CHUNK_SIZE=250, CHROMA_COLLECTION=rahbar_candidate)
kubectl apply -f k8s/candidate-indexer-job.yaml
kubectl wait --for=condition=complete job/indexer-candidate -n rahbar --timeout=300s

# 2. Deploy candidate service
kubectl apply -f k8s/candidate-deployment.yaml -f k8s/candidate-service.yaml
kubectl rollout status deployment/api-candidate -n rahbar --timeout=120s

# 3. Roll out to live deployment with maxUnavailable: 0
kubectl set env deployment/api CHROMA_COLLECTION=rahbar_candidate CHUNK_SIZE=250 -n rahbar
kubectl rollout status deployment/api -n rahbar --timeout=120s

# 4. Rollback if needed
kubectl rollout undo deployment/api -n rahbar
kubectl rollout status deployment/api -n rahbar --timeout=120s
```

## 8. Cluster Observability (Part F4)
```bash
# View JSONL traces from stdout
kubectl logs -l app=api -n rahbar --tail=50

# Port-forward API for /metrics and /api/metrics/summary
kubectl port-forward svc/api 8000:8000 -n rahbar
```
