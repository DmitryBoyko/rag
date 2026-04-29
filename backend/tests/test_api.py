from fastapi.testclient import TestClient

from app.main import app
from app.services.web_retriever import WebDoc


client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_documents_requires_api_key() -> None:
    response = client.get("/documents")
    assert response.status_code == 401


def test_chat_ask_enriches_with_web_docs(monkeypatch) -> None:
    class _FakeStore:
        def __init__(self, _db):
            pass

        def list_documents(self):
            return [{"id": "doc-1"}]

    monkeypatch.setattr("app.main.DocumentStore", _FakeStore)
    monkeypatch.setattr("app.main._rehydrate_index_from_storage", lambda _db, force=False: 0)
    monkeypatch.setattr("app.main.hipporag_client.retrieve", lambda _q: ["local chunk"])
    monkeypatch.setattr(
        "app.main.hipporag_client.rag_qa",
        lambda _q, docs, answer_style="detailed", **kwargs: f"docs:{len(docs)}",
    )
    monkeypatch.setattr("app.main.settings.web_enrichment_enabled", True)
    monkeypatch.setattr(
        "app.main.web_retriever_with_trace",
        lambda _q, _settings: (
            [WebDoc(title="Fresh", url="https://example.com", content="web snippet")],
            {"web_search": 11.0, "web_expand": 7.0},
        ),
    )

    response = client.post(
        "/chat/ask",
        headers={"x-api-key": "dev-key"},
        json={"question": "What is new?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "docs:2"
    assert len(data["source_documents"]) == 2
    assert any("[WEB] Fresh" in item for item in data["source_documents"])
    assert data["diagnostics"] is None


def test_chat_ask_web_retriever_error_falls_back_to_local(monkeypatch) -> None:
    class _FakeStore:
        def __init__(self, _db):
            pass

        def list_documents(self):
            return [{"id": "doc-1"}]

    monkeypatch.setattr("app.main.DocumentStore", _FakeStore)
    monkeypatch.setattr("app.main._rehydrate_index_from_storage", lambda _db, force=False: 0)
    monkeypatch.setattr("app.main.hipporag_client.retrieve", lambda _q: ["local chunk"])
    monkeypatch.setattr("app.main.settings.web_enrichment_enabled", True)
    monkeypatch.setattr(
        "app.main.web_retriever_with_trace",
        lambda _q, _settings: (_ for _ in ()).throw(RuntimeError("search down")),
    )

    captured = {}

    def _fake_rag(_q, docs, answer_style="detailed", **kwargs):
        captured["docs"] = docs
        return "local-only"

    monkeypatch.setattr("app.main.hipporag_client.rag_qa", _fake_rag)

    response = client.post(
        "/chat/ask",
        headers={"x-api-key": "dev-key"},
        json={"question": "Fallback?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "local-only"
    assert captured["docs"] == ["local chunk"]


def test_chat_ask_returns_diagnostics_when_requested(monkeypatch) -> None:
    class _FakeStore:
        def __init__(self, _db):
            pass

        def list_documents(self):
            return [{"id": "doc-1"}]

    monkeypatch.setattr("app.main.DocumentStore", _FakeStore)
    monkeypatch.setattr("app.main._rehydrate_index_from_storage", lambda _db, force=False: 0)
    monkeypatch.setattr("app.main.hipporag_client.retrieve", lambda _q: ["local chunk"])
    monkeypatch.setattr(
        "app.main.hipporag_client.rag_qa",
        lambda _q, docs, answer_style="detailed", **kwargs: f"docs:{len(docs)}",
    )
    monkeypatch.setattr("app.main.settings.web_enrichment_enabled", True)
    monkeypatch.setattr(
        "app.main.web_retriever_with_trace",
        lambda _q, _settings: (
            [WebDoc(title="Fresh", url="https://example.com", content="web snippet data")],
            {"web_search": 12.5, "web_expand": 18.0},
        ),
    )

    response = client.post(
        "/chat/ask",
        headers={"x-api-key": "dev-key"},
        json={"question": "What is new?", "include_diagnostics": True},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "docs:2"
    assert isinstance(data["diagnostics"], dict)
    assert data["diagnostics"]["diagnostics_version"] == "1.2"
    assert "timings_ms" in data["diagnostics"]
    assert data["diagnostics"]["timings_ms"]["web_search"] == 12.5
    assert data["diagnostics"]["timings_ms"]["web_expand"] == 18.0
    assert data["diagnostics"]["timings_ms"]["web_distill"] == 0.0
    assert data["diagnostics"]["llm"]["executed"] is True
    assert "model" in data["diagnostics"]["llm"]
    assert "endpoint" in data["diagnostics"]["llm"]
    assert data["diagnostics"]["llm"]["answer_chars"] > 0
    assert "web_search_text" in data["diagnostics"]
    assert "web_distill_results" in data["diagnostics"]
    assert data["diagnostics"]["timings_ms"]["total"] >= 0
    assert data["diagnostics"]["retrieval"]["local_found_count"] == 1
    assert data["diagnostics"]["retrieval"]["web_found_count"] == 1
    assert data["diagnostics"]["retrieval"]["combined_count"] == 2
    assert "web_reserved_slots" in data["diagnostics"]["retrieval"]
    assert "web_used_slots" in data["diagnostics"]["retrieval"]
    assert data["diagnostics"]["web_found"][0]["url"] == "https://example.com"
    assert data["diagnostics"]["web_found"][0]["mixed_into_context"] is True


def test_chat_ask_reserves_slots_for_web_docs(monkeypatch) -> None:
    class _FakeStore:
        def __init__(self, _db):
            pass

        def list_documents(self):
            return [{"id": "doc-1"}]

    monkeypatch.setattr("app.main.DocumentStore", _FakeStore)
    monkeypatch.setattr("app.main._rehydrate_index_from_storage", lambda _db, force=False: 0)
    monkeypatch.setattr("app.main.settings.web_enrichment_enabled", True)
    monkeypatch.setattr("app.main.settings.qa_top_k", 5)
    monkeypatch.setattr("app.main.settings.web_min_mix_docs", 2)
    monkeypatch.setattr(
        "app.main.hipporag_client.retrieve",
        lambda _q: [f"local-{idx}" for idx in range(1, 8)],
    )
    monkeypatch.setattr(
        "app.main.web_retriever_with_trace",
        lambda _q, _settings: (
            [
                WebDoc(title="W1", url="https://w1.example", content="web-1"),
                WebDoc(title="W2", url="https://w2.example", content="web-2"),
            ],
            {"web_search": 1.0, "web_expand": 1.0, "web_distill": 0.0, "search_results": []},
        ),
    )
    monkeypatch.setattr(
        "app.main.hipporag_client.rag_qa",
        lambda _q, docs, answer_style="detailed", **kwargs: f"docs:{len(docs)}",
    )

    response = client.post(
        "/chat/ask",
        headers={"x-api-key": "dev-key"},
        json={"question": "mix web", "include_diagnostics": True},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "docs:5"
    assert len(data["source_documents"]) == 5
    assert sum(1 for item in data["source_documents"] if item.startswith("[WEB]")) >= 2


def test_chat_ask_surfaces_web_search_error_from_trace(monkeypatch) -> None:
    class _FakeStore:
        def __init__(self, _db):
            pass

        def list_documents(self):
            return [{"id": "doc-1"}]

    monkeypatch.setattr("app.main.DocumentStore", _FakeStore)
    monkeypatch.setattr("app.main._rehydrate_index_from_storage", lambda _db, force=False: 0)
    monkeypatch.setattr("app.main.settings.web_enrichment_enabled", True)
    monkeypatch.setattr("app.main.hipporag_client.retrieve", lambda _q: ["local chunk"])
    monkeypatch.setattr(
        "app.main.hipporag_client.rag_qa",
        lambda _q, docs, answer_style="detailed", **kwargs: f"docs:{len(docs)}",
    )
    monkeypatch.setattr(
        "app.main.web_retriever_with_trace",
        lambda _q, _settings: (
            [],
            {
                "web_search": 10.0,
                "web_expand": 0.0,
                "web_distill": 0.0,
                "search_results": [],
                "search_error": "ddgs search failed: timeout",
                "providers": [
                    {
                        "name": "langchain_duckduckgo",
                        "ok": False,
                        "count": 0,
                        "error": "langchain invoke failed: missing ddgs",
                    },
                    {
                        "name": "ddgs_fallback",
                        "ok": False,
                        "count": 0,
                        "error": "ddgs search failed: timeout",
                    },
                ],
            },
        ),
    )

    response = client.post(
        "/chat/ask",
        headers={"x-api-key": "dev-key"},
        json={"question": "Что такое самосвал?", "include_diagnostics": True},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["diagnostics"]["retrieval"]["web_error"] == "ddgs search failed: timeout"
    assert len(data["diagnostics"]["web_search_providers"]) == 2


def test_chat_ask_memory_toggle_off_bypasses_memory(monkeypatch) -> None:
    class _FakeStore:
        def __init__(self, _db):
            pass

        def list_documents(self):
            return [{"id": "doc-1"}]

    monkeypatch.setattr("app.main.DocumentStore", _FakeStore)
    monkeypatch.setattr("app.main._rehydrate_index_from_storage", lambda _db, force=False: 0)
    monkeypatch.setattr("app.main.hipporag_client.retrieve", lambda _q: ["local chunk"])
    monkeypatch.setattr(
        "app.main.hipporag_client.rag_qa",
        lambda _q, docs, answer_style="detailed", **kwargs: "ok",
    )

    history_called = {"value": False}
    append_called = {"value": False}

    def _get_history(*args, **kwargs):
        history_called["value"] = True
        return None

    def _append(*args, **kwargs):
        append_called["value"] = True

    monkeypatch.setattr("app.main.chat_memory.get_history", _get_history)
    monkeypatch.setattr("app.main.chat_memory.append_message", _append)

    response = client.post(
        "/chat/ask",
        headers={"x-api-key": "dev-key"},
        json={"question": "test", "use_memory": False, "include_diagnostics": True},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["diagnostics"]["memory"]["enabled"] is False
    assert history_called["value"] is False
    assert append_called["value"] is False


def test_chat_ask_memory_toggle_on_uses_memory(monkeypatch) -> None:
    class _FakeStore:
        def __init__(self, _db):
            pass

        def list_documents(self):
            return [{"id": "doc-1"}]

    monkeypatch.setattr("app.main.DocumentStore", _FakeStore)
    monkeypatch.setattr("app.main._rehydrate_index_from_storage", lambda _db, force=False: 0)
    monkeypatch.setattr("app.main.hipporag_client.retrieve", lambda _q: ["local chunk"])
    monkeypatch.setattr(
        "app.main.hipporag_client.rag_qa",
        lambda _q, docs, answer_style="detailed", **kwargs: "ok",
    )
    monkeypatch.setattr("app.main.settings.memory_feature_enabled", True)
    monkeypatch.setattr("app.main.settings.memory_default_enabled", False)

    class _History:
        messages = [{"role": "user", "content": "prev", "meta": {}}]
        summary = "sum"
        semantic_snippets = ["snippet"]
        turn_count = 2
        session_started_at = None

    events = {"history": 0, "append": 0}

    def _get_history(*args, **kwargs):
        events["history"] += 1
        return _History()

    def _append(*args, **kwargs):
        events["append"] += 1

    monkeypatch.setattr("app.main.chat_memory.get_history", _get_history)
    monkeypatch.setattr("app.main.chat_memory.append_message", _append)

    response = client.post(
        "/chat/ask",
        headers={"x-api-key": "dev-key"},
        json={"question": "test", "use_memory": True, "session_id": "abcABC0123456789", "include_diagnostics": True},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["diagnostics"]["memory"]["enabled"] is True
    assert data["session_id"]
    assert events["history"] == 1
    assert events["append"] == 2


def test_memory_export_requires_valid_token(monkeypatch) -> None:
    monkeypatch.setattr("app.main.chat_memory.normalize_session_id", lambda sid: sid)
    monkeypatch.setattr("app.main.chat_memory.hash_owner", lambda raw: "owner")
    monkeypatch.setattr("app.main.chat_memory.validate_export_token", lambda **kwargs: False)

    response = client.get("/memory/session123/export?token=bad", headers={"x-api-key": "dev-key"})
    assert response.status_code == 403


def test_memory_endpoints_happy_path(monkeypatch) -> None:
    monkeypatch.setattr("app.main.chat_memory.normalize_session_id", lambda sid: sid)
    monkeypatch.setattr("app.main.chat_memory.hash_owner", lambda raw: "owner")
    monkeypatch.setattr(
        "app.main.chat_memory.get_or_create_session",
        lambda db, session_id, owner_key: type("S", (), {"summary": "sum"})(),
    )
    monkeypatch.setattr(
        "app.main.chat_memory.list_session_messages",
        lambda db, session_id, owner_key, limit=100: [{"id": 1, "role": "user", "content": "q", "meta": {}}],
    )
    monkeypatch.setattr("app.main.chat_memory.forget_last_turn", lambda db, session_id, owner_key: 2)
    monkeypatch.setattr("app.main.chat_memory.forget_session", lambda db, session_id, owner_key: 4)
    monkeypatch.setattr("app.main.chat_memory.create_export_token", lambda session_id, owner_key: "token123")
    monkeypatch.setattr("app.main.chat_memory.validate_export_token", lambda **kwargs: True)

    view = client.get("/memory/session123", headers={"x-api-key": "dev-key"})
    assert view.status_code == 200
    assert view.json()["summary"] == "sum"

    forget_turn = client.post("/memory/session123/forget-last-turn", headers={"x-api-key": "dev-key"})
    assert forget_turn.status_code == 200
    assert forget_turn.json()["deleted_messages"] == 2

    forget_all = client.delete("/memory/session123", headers={"x-api-key": "dev-key"})
    assert forget_all.status_code == 200
    assert forget_all.json()["deleted_messages"] == 4

    token = client.post("/memory/session123/export-token", headers={"x-api-key": "dev-key"})
    assert token.status_code == 200
    assert token.json()["token"] == "token123"

    export = client.get("/memory/session123/export?token=token123", headers={"x-api-key": "dev-key"})
    assert export.status_code == 200
    assert export.json()["session_id"] == "session123"
