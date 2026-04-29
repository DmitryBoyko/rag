# API Contract

All protected endpoints require `x-api-key`.

## `GET /health`

- Public health endpoint.
- Response:
  - `{"status":"ok"}`

## `GET /models/status`

- Returns current model configuration and indexing status.

## `POST /documents/upload`

- Multipart form with repeated `files` field.
- Supported extensions: `.txt`, `.md`.
- Response:
  - `documents`: uploaded metadata list
  - `indexed`: boolean

## `GET /documents`

- Returns uploaded documents metadata.

## `POST /chat/ask`

- Body:
  - `{"question":"..."}`
- Response:
  - `answer`: generated answer
  - `source_documents`: list of supporting document identifiers
  - `mode`: `indexed` or `mock`
