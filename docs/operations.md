# Operations

## Start

- `docker compose --profile cpu-dev up -d --build`
- UI will be available at `http://localhost:3100`.
- PostgreSQL is exposed on `localhost:5433`.
- MinIO API/Console are exposed on `localhost:9000` and `localhost:9001`.
- Backend image is built once (`hbot-backend:local`) and reused by both `api` and `worker`.
- Python dependency downloads are cached in Docker BuildKit cache (`/root/.cache/pip`) to avoid re-downloading heavy wheels on repeated builds.
- Additional persistent build cache is configured via `cache_from/cache_to` to local directories:
  - `.docker/buildx-cache/backend`
  - `.docker/buildx-cache/frontend`
- This cache remains useful across repeated builds and different compose profiles unless these folders are manually removed.

## Stop

- `docker compose down`

## Logs

- `docker compose logs -f --tail=100`

## Smoke Check

- `docker compose --profile cpu-dev up -d --build`
- `docker compose exec -T api python scripts/smoke_test.py`

## GPU Runtime

Use `gpu-local` profile for vLLM and optional embedding endpoint:

- `docker compose --profile gpu-local --profile embedding up -d --build`

## Ollama Runtime

Use `ollama-local` profile for a parallel stack with local Ollama service:

- `docker compose --profile ollama-local up -d --build`

## Typical Issues

- **401 errors**: incorrect `x-api-key` header.
- **Upload errors**: non-UTF-8 files or unsupported extension.
- **Model failures**: backend falls back to mock mode when HippoRAG runtime cannot initialize.
