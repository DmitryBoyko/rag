from app.core.config import Settings
from app.services.hipporag_client import HippoRagClient


def test_russian_query_forces_regeneration_when_hipporag_answer_is_english(monkeypatch) -> None:
    client = HippoRagClient(Settings())

    class _FakeSolution:
        answer = "Discrete-event simulation synthesis or discrete event modeling."

    class _FakeHippo:
        def rag_qa(self, queries):
            return [[_FakeSolution()]]

    monkeypatch.setattr(client, "_get_client", lambda: _FakeHippo())
    monkeypatch.setattr(
        client,
        "_generate_answer_from_context",
        lambda _query, _docs: "Дискретно-событийная модель — это подход, где система описывается событиями во времени.",
    )
    monkeypatch.setattr(client, "_polish_answer_style", lambda _q, a, _d: a)

    answer = client.rag_qa("Что такое модель дискретно-событийного моделирования?", ["source"])

    assert "Дискретно-событийная модель" in answer


def test_short_english_answer_is_not_accepted_for_russian_query() -> None:
    client = HippoRagClient(Settings())
    assert client._should_force_russian_answer(
        "Что такое модель дискретно-событийного моделирования?",
        "Discrete-event simulation synthesis.",
    )
