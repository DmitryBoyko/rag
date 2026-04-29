# HippoRAG UI App (E2E MVP)

This project is a React + FastAPI application for uploading text documents and querying them with a HippoRAG-based pipeline.

## Stack

- Frontend: React (Vite)
- Backend: FastAPI
- Retrieval/QA: HippoRAG wrapper (`index`, `retrieve`, `rag_qa`)
- Runtime: Docker Compose profiles (`cpu-dev`, `cpu-stable`, `gpu-local`)
- Local embeddings: model mode or local endpoint mode

## Dependencies

- Runtime includes full RAG stack in `backend/requirements.txt` (including `hipporag`) so the project is closer to out-of-the-box readiness for indexing/retrieval.

## Quick Start

1. Copy config:
   - `copy .env.example .env` (Windows) or `cp .env.example .env` (Linux/macOS)
2. Start local stack:
   - `docker compose --profile cpu-stable up -d --build`
3. Open UI:
   - `http://localhost:3100`
4. API health:
   - `http://localhost:3100/api/health`
5. Gateway stack health (frontend + backend):
   - `http://localhost:3100/healthz` with header `x-api-key: dev-key`

Default API key is `dev-key` and is passed from frontend via `VITE_API_KEY`.

## Runtime Profiles

- `cpu-stable` (recommended): fast startup, CPU-safe embedding/fallback path.
  - config template: `.env.cpu-stable.example`
  - start: `docker compose --profile cpu-stable up -d --build`
- `gpu-local`: NVIDIA `vllm` endpoint + `nvidia/NV-Embed-v2`.
  - config template: `.env.gpu-local.example`
  - start: `docker compose --profile gpu-local up -d --build`
  - external vLLM debug endpoint: `http://localhost:8101/v1/models`
  - robust startup with preflight + cache warmup: `powershell -ExecutionPolicy Bypass -File .\scripts\start-gpu-local.ps1`
- `ollama-local`: parallel stack with local `ollama` LLM service (not started unless this profile is selected).
  - config template: `.env.ollama-local.example`
  - start: `docker compose --profile ollama-local up -d --build`
  - local Ollama endpoint: `http://localhost:11434`

### GPU Readiness Checklist

- Free VRAM before startup (`nvidia-smi`) and keep at least ~7 GB available.
- Use mirror endpoint for model downloads: `HF_ENDPOINT=https://hf-mirror.com`.
- Keep vLLM settings conservative for stability:
  - `VLLM_GPU_MEMORY_UTILIZATION=0.70`
  - `VLLM_MAX_MODEL_LEN=8192`
- If Docker uses a corporate proxy, ensure model hosts are reachable from containers.
- Keep `cpu-stable` as the fallback profile when GPU preflight fails.

## Enterprise Storage Scheme

- Metadata DB: PostgreSQL (`postgres` service)
- Document Object Storage: MinIO S3 (`minio` service, bucket from `S3_BUCKET_NAME`)
- HippoRAG artifacts: filesystem path at `HIPPORAG_SAVE_DIR` (mounted in `backend/data/hipporag`)

## Main Flows

- Upload `.txt`/`.md` files from UI.
- Backend stores files in MinIO and metadata in PostgreSQL.
- Backend attempts HippoRAG indexing and falls back to mock behavior if HippoRAG runtime is unavailable.
- Ask questions in UI and receive answer + source documents.

## Project Docs

- `docs/architecture.md`
- `docs/api.md`
- `docs/operations.md`
- `docs/datasets.md`
- `docs/modeling.md`
- `docs/embeddings-local.md`

## Как теперь пользоваться внешними LLM

Поднять/обновить модель отдельно:
   `docker compose -f docker-compose.vllm.yml up -d`
Остановить только модель:
   `docker compose -f docker-compose.vllm.yml down`
Основной стек без трогания модели:
   `docker compose --profile gpu-local up -d --build api worker frontend gateway`
