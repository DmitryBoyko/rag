# Modeling Notes

## LLM Configuration

- `LLM_MODEL_NAME`: model name passed to HippoRAG.
- `LLM_BASE_URL`: OpenAI-compatible vLLM endpoint, typically `http://vllm:8000/v1`.
- `LLM_API_KEY`: API key for compatible endpoint.

## HippoRAG Modes

- **Online mode**: query-time retrieval and QA against running vLLM endpoint.
- **Offline OpenIE mode** (future extension): faster bulk indexing, then online QA path.

## Embedding Configuration

- `EMBEDDING_MODEL_NAME`
- `EMBEDDING_MODE`: `local_model` or `local_endpoint`
- `EMBEDDING_BASE_URL`: used when endpoint mode is enabled

## Resource Guidelines

- Separate GPU allocation for vLLM and embedding runtime when possible.
- Tune batch sizes to avoid OOM during indexing.
