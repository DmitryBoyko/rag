# Infrastructure Scaffold

This project uses Docker Compose for local development with minimal defaults.

## Profiles

- `cpu-dev`: Starts the baseline local stack (`frontend`, `api`, `worker`) for fast local iteration.
- `gpu-local`: Enables GPU-oriented services, including `vllm`.
- `embedding`: Optional profile to run the separate embedding API service.

## Quick Start

1. Copy environment template:
   - `cp .env.example .env` (Linux/macOS) or `copy .env.example .env` (Windows CMD)
2. Bring up CPU dev stack:
   - `make up` (or run `docker compose --profile cpu-dev up -d`)
3. Follow logs:
   - `make logs`
4. Stop everything:
   - `make down`

## Notes

- API data is persisted under `backend/data` via bind mount.
- `model_cache` is a named volume for model/download caches.
- Service commands are scaffolds and may need adjustment once app code is added.
