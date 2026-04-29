from app.core.config import Settings
import app.services.web_retriever as web_retriever_module
from app.services.web_retriever import (
    WebDoc,
    _build_search_queries,
    _distill_web_docs,
    _postprocess_web_docs,
    merge_context_docs,
    web_retriever_with_trace,
)

def test_merge_context_docs_dedups_and_respects_max_docs() -> None:
    local_docs = ["alpha fact", "alpha fact", "beta fact"]
    web_docs = [
        WebDoc(title="T1", url="https://a.example", content="alpha fact"),
        WebDoc(title="T2", url="https://b.example", content="fresh gamma"),
        WebDoc(title="T3", url="https://b.example", content="duplicate url"),
    ]

    combined = merge_context_docs(local_docs, web_docs, max_docs=4)

    assert len(combined) == 4
    assert combined[0] == "alpha fact"
    assert combined[1] == "beta fact"
    assert any(item.startswith("[WEB] T2") for item in combined)
    assert not any(item.startswith("[WEB] T3") for item in combined)


def test_merge_context_docs_truncates_to_max_docs() -> None:
    local_docs = ["a", "b", "c"]
    web_docs = [WebDoc(title="T1", url="https://a.example", content="d")]

    combined = merge_context_docs(local_docs, web_docs, max_docs=2)

    assert combined == ["a", "b"]


def test_postprocess_web_docs_filters_seo_noise_and_ranks_relevant() -> None:
    settings = Settings(WEB_MAX_RESULTS=5)
    question = "Что такое модель дискретно-событийного моделирования?"
    docs = [
        WebDoc(
            title="Анализ сайта онлайн",
            url="https://seo.example",
            content="Бесплатный SEO аудит и проверка позиций сайта",
        ),
        WebDoc(
            title="Дискретно-событийное моделирование — Википедия",
            url="https://ru.wikipedia.org/wiki/Дискретно-событийное_моделирование",
            content="Вид имитационного моделирования для описания систем через события.",
        ),
        WebDoc(
            title="Simulation basics",
            url="https://en.example/sim",
            content="General simulation article unrelated to discrete-event model definition.",
        ),
    ]

    processed = _postprocess_web_docs(question, docs, settings)

    assert len(processed) == 2
    assert all("seo" not in f"{item.title} {item.content}".lower() for item in processed)
    assert processed[0].url.startswith("https://ru.wikipedia.org/")


def test_web_retriever_falls_back_to_ddgs_when_langchain_results_filtered(monkeypatch) -> None:
    settings = Settings(WEB_ENRICHMENT_ENABLED=True, WEB_MAX_RESULTS=5, WEB_EXPAND_TOP_N=0)

    def _fake_langchain(_query, _settings, _max_results=None):
        return [WebDoc(title="Анализ сайта онлайн", url="https://seo.example", content="SEO аудит сайта")]

    def _fake_ddgs(_query, _settings, _max_results=None):
        return [
            WebDoc(
                title="Дискретно-событийное моделирование — Википедия",
                url="https://ru.wikipedia.org/wiki/Дискретно-событийное_моделирование",
                content="Вид имитационного моделирования.",
            )
        ]

    def _fake_html(_query, _settings, _max_results=None):
        return [], "html disabled in test"

    monkeypatch.setattr(web_retriever_module, "_search_langchain", _fake_langchain)
    monkeypatch.setattr(web_retriever_module, "_search_ddgs", _fake_ddgs)
    monkeypatch.setattr(web_retriever_module, "_search_duckduckgo_html_provider", _fake_html)

    docs, trace = web_retriever_with_trace("Что такое дискретно-событийное моделирование?", settings)

    assert len(docs) == 1
    assert docs[0].url.startswith("https://ru.wikipedia.org/")
    assert trace["web_search"] >= 0
    assert trace["selected_provider"] == "ddgs"


def test_distill_web_docs_applies_to_top_n_only(monkeypatch) -> None:
    settings = Settings(WEB_DISTILL_ENABLED=True, WEB_DISTILL_TOP_N=1, WEB_MAX_CHARS_PER_DOC=1000)
    docs = [
        WebDoc(title="Doc A", url="https://a.example", content="raw a"),
        WebDoc(title="Doc B", url="https://b.example", content="raw b"),
    ]
    monkeypatch.setattr(
        web_retriever_module,
        "_distill_with_llm",
        lambda _q, doc, _s: f"distilled::{doc.title}",
    )

    distilled, trace = _distill_web_docs("question", docs, settings)

    assert distilled[0].content == "distilled::Doc A"
    assert distilled[1].content == "raw b"
    assert trace[0]["distilled"] is True
    assert trace[1]["distilled"] is False


def test_postprocess_web_docs_prefers_anchor_term_coverage() -> None:
    settings = Settings(WEB_MAX_RESULTS=5)
    question = "Оптимизация маршрутизации карьерных самосвалов"
    docs = [
        WebDoc(
            title="Общая статья про оптимизацию",
            url="https://example.com/general-optimization",
            content="Материал об общих подходах к оптимизации без прикладной области.",
        ),
        WebDoc(
            title="Маршрутизация карьерного транспорта",
            url="https://example.com/mining-routing",
            content="Алгоритмы маршрутизации и диспетчеризации самосвалов в карьере.",
        ),
        WebDoc(
            title="Планирование логистики",
            url="https://example.com/logistics-planning",
            content="Логистика поставок и складские операции общего назначения.",
        ),
    ]

    processed = _postprocess_web_docs(question, docs, settings)

    assert len(processed) == 3
    assert any(item.url == "https://example.com/mining-routing" for item in processed[:2])


def test_postprocess_web_docs_ambiguous_query_prefers_discriminative_terms() -> None:
    settings = Settings(WEB_MAX_RESULTS=5)
    question = "динамическое распределение самосвалов"
    docs = [
        WebDoc(
            title="Динамическое распределение памяти",
            url="https://example.com/memory-allocation",
            content="Техники управления памятью: malloc, calloc, realloc.",
        ),
        WebDoc(
            title="Динамическое распределение самосвалов в карьере",
            url="https://example.com/truck-dispatch",
            content="Алгоритмы маршрутизации и диспетчеризации самосвалов.",
        ),
        WebDoc(
            title="Динамическое распределение ресурсов",
            url="https://example.com/generic-resource-allocation",
            content="Общая постановка задачи распределения в менеджменте.",
        ),
    ]

    processed = _postprocess_web_docs(question, docs, settings)

    assert len(processed) == 3
    assert processed[0].url == "https://example.com/truck-dispatch"


def test_build_search_queries_adds_ru_expansions() -> None:
    settings = Settings(WEB_QUERY_EXPANSION_ENABLED=True, WEB_QUERY_EXPANSION_VARIANTS=3)
    queries = _build_search_queries("Динамическое распределения самосвалов", settings)

    assert len(queries) == 3
    assert queries[0] == "Динамическое распределения самосвалов"
    assert any("определение" in item for item in queries)
