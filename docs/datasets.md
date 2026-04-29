# Datasets and Ingestion

## UI Upload Format

- Current MVP supports `.txt` and `.md`.
- Files must be UTF-8 encoded.

## HippoRAG-Compatible Corpus (Reference)

For external evaluation-style ingestion, use the corpus JSON shape:

```json
[
  {
    "title": "Passage title",
    "text": "Passage text",
    "idx": 0
  }
]
```

Optional query dataset format:

```json
[
  {
    "id": "dataset/question_1.json",
    "question": "QUESTION",
    "answer": ["ANSWER"],
    "answerable": true,
    "paragraphs": [
      {
        "title": "Supporting title",
        "text": "Supporting text",
        "is_supporting": true,
        "idx": 0
      }
    ]
  }
]
```

## Naming Convention

- Corpus file: `<dataset>_corpus.json`
- Query file (optional): `<dataset>.json`
