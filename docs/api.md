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
  - `{"question":"...","session_id":"...","use_memory":true,"use_web_search":true,"answer_style":"detailed","include_diagnostics":false}`
  - `session_id` optional, recommended for multi-turn continuity.
  - `use_memory` optional toggle (per user request); when `false`, backend bypasses memory read/write.
- Response:
  - `answer`: generated answer
  - `source_documents`: list of supporting document identifiers
  - `mode`: `indexed` or `mock`
  - `session_id`: effective session id used by backend (or `null` when memory disabled)

## `GET /memory/{session_id}`

- Returns session memory (messages + summary) for the current API key owner.

## `POST /memory/{session_id}/forget-last-turn`

- Deletes the latest turn (`user` + `assistant`) in the session for the current owner.

## `DELETE /memory/{session_id}`

- Hard-deletes memory session (messages + summary) for the current owner.

## `POST /memory/{session_id}/export-token`

- Issues short-lived one-time export token for memory export.

## `GET /memory/{session_id}/export?token=...`

- Exports full memory payload when valid one-time token is provided.
