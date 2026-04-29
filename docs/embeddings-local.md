# Local Embeddings

This project supports local embeddings in two modes.

## 1) `local_model` mode (default)

- Embedding model is initialized inside backend HippoRAG runtime.
- Configure:
  - `EMBEDDING_MODE=local_model`
  - `EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2`

## 2) `local_endpoint` mode

- Use OpenAI-compatible local embedding endpoint.
- Configure:
  - `EMBEDDING_MODE=local_endpoint`
  - `EMBEDDING_BASE_URL=http://embedding:8002/v1`
  - `EMBEDDING_API_KEY=local`

## Tuning

- `EMBEDDING_DEVICE=cpu|cuda`
- `EMBEDDING_BATCH_SIZE=<int>`

## Validation Checklist

- Backend `/models/status` shows expected embedding mode/model.
- Uploading documents triggers indexing without embedding initialization errors.
- Chat response returns grounded sources.
