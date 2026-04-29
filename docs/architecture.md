# Architecture

## Components

- `frontend`: browser UI for upload, status, and chat.
- `backend`: FastAPI service for document ingestion and QA requests.
- `worker`: placeholder process for future async indexing jobs.
- `postgres`: primary metadata database.
- `minio`: S3-compatible object storage for source documents.
- `vllm`: local OpenAI-compatible LLM endpoint (GPU profile).
- `embedding`: optional local embedding endpoint (GPU/embedding profile).

## Data Flow

1. User uploads text files in UI.
2. Backend validates UTF-8 and writes raw files to MinIO and metadata to PostgreSQL.
3. Backend calls HippoRAG wrapper:
   - `index(docs=...)`
4. User sends question.
5. Backend runs:
   - `retrieve(query)`
   - `rag_qa(query, retrieved_docs)`
6. UI renders answer and sources.

## Storage

- Document files: MinIO bucket (`S3_BUCKET_NAME`, default `documents`)
- Metadata: PostgreSQL tables (`documents`, `index_versions`)
- HippoRAG artifacts: `backend/data/hipporag`
