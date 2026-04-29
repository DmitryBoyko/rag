from app.core.config import Settings
from app.services.hipporag_client import HippoRagClient


def test_markdown_is_split_by_headings_and_sanitized() -> None:
    client = HippoRagClient(Settings())
    markdown = """
# Overview
This **module** handles [search](https://example.com/search).

## Details
- first item
- second item
```python
print("debug")
```
"""
    sections = client._preprocess_document_for_chunking(markdown)

    assert len(sections) >= 2
    assert any("Overview:" in item for item in sections)
    assert any("Details:" in item for item in sections)
    assert all("```" not in item for item in sections)
    assert any("module handles search" in item.lower() for item in sections)


def test_plain_text_is_not_treated_as_markdown() -> None:
    client = HippoRagClient(Settings())
    plain = "Telemetry packet retransmission is controlled by delivery ACK status."

    sections = client._preprocess_document_for_chunking(plain)

    assert sections == [plain]
