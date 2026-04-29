import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.services.web_retriever import (
    _build_search_queries,
    _clean_text,
    _rank_web_docs,
    _search_ddgs,
    _search_duckduckgo_html_provider,
    _search_langchain,
    _search_provider_multiquery,
)


def _load_dataset(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _term_relevance_score(doc_text: str, relevant_terms: list[str]) -> float:
    if not relevant_terms:
        return 0.0
    text = _clean_text(doc_text).lower()
    hits = sum(1 for term in relevant_terms if term.lower().strip() and term.lower().strip() in text)
    return hits / max(1, len(relevant_terms))


def _evaluate_provider(query: str, docs, relevant_terms: list[str], settings) -> float:
    ranked = _rank_web_docs(query, docs, settings, top_k=settings.web_rerank_top_k)
    ranked_docs = [doc for doc, _ in ranked]
    if relevant_terms:
        return max(
            (_term_relevance_score(f"{doc.title} {doc.content}", relevant_terms) for doc in ranked_docs),
            default=0.0,
        )
    return sum(score for _, score in ranked[: settings.web_rerank_top_k]) / max(1, len(ranked[: settings.web_rerank_top_k]))


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B compare web search providers on a query set.")
    parser.add_argument("--dataset", required=True, help="Path to JSONL dataset with {query, relevant_terms?}.")
    args = parser.parse_args()

    settings = get_settings()
    settings.web_max_results = max(settings.web_max_results, 20)
    settings.web_rerank_top_k = 5

    dataset_path = Path(args.dataset)
    rows = _load_dataset(dataset_path)
    providers = {
        "langchain_duckduckgo": _search_langchain,
        "ddgs": _search_ddgs,
        "duckduckgo_html": _search_duckduckgo_html_provider,
    }
    totals = {name: 0.0 for name in providers}
    counts = {name: 0 for name in providers}

    for row in rows:
        query = str(row.get("query", "")).strip()
        if not query:
            continue
        relevant_terms = [str(item) for item in row.get("relevant_terms", []) if str(item).strip()]
        queries = _build_search_queries(query, settings)
        candidates_target = max(settings.web_max_results, settings.web_rerank_top_k)
        for name, provider_fn in providers.items():
            docs, _error = _search_provider_multiquery(
                provider_fn=provider_fn,
                queries=queries,
                settings=settings,
                per_query_limit=candidates_target,
                total_limit=candidates_target,
            )
            score = _evaluate_provider(query, docs, relevant_terms, settings)
            totals[name] += score
            counts[name] += 1

    summary = []
    for name in providers:
        avg_score = totals[name] / max(1, counts[name])
        summary.append((name, avg_score, counts[name]))
    summary.sort(key=lambda item: item[1], reverse=True)

    print("Provider ranking (higher is better):")
    for idx, (name, avg_score, count) in enumerate(summary, start=1):
        print(f"{idx}. {name}: avg_score={avg_score:.4f} over {count} queries")


if __name__ == "__main__":
    main()
