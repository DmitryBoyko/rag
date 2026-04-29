from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass

from app.core.config import Settings


logger = logging.getLogger(__name__)


@dataclass
class WebDoc:
    title: str
    url: str
    content: str
    source: str = "web:duckduckgo"

    def to_context(self) -> str:
        title = self.title.strip() or "Untitled"
        body = self.content.strip()
        return f"[WEB] {title}\nURL: {self.url}\n{body}"


def web_retriever(question: str, settings: Settings) -> list[WebDoc]:
    docs, _trace = web_retriever_with_trace(question, settings)
    return docs


def web_retriever_with_trace(question: str, settings: Settings) -> tuple[list[WebDoc], dict[str, object]]:
    trace = {
        "web_search": 0.0,
        "web_expand": 0.0,
        "web_distill": 0.0,
        "search_results": [],
        "distill_results": [],
        "search_error": "",
        "providers": [],
        "search_queries": [],
        "selected_provider": "",
        "confidence_filtered_count": 0,
    }
    if not settings.web_enrichment_enabled:
        return [], trace
    query = question.strip()
    if not query:
        return [], trace

    search_started = time.perf_counter()
    search_queries = _build_search_queries(query, settings)
    trace["search_queries"] = search_queries
    candidates_target = max(settings.web_max_results, settings.web_rerank_top_k)
    provider_runs = [
        ("langchain_duckduckgo", _search_langchain),
        ("ddgs", _search_ddgs),
        ("duckduckgo_html", _search_duckduckgo_html_provider),
    ]
    provider_candidates: dict[str, list[WebDoc]] = {}
    provider_errors: dict[str, str] = {}
    for provider_name, provider_fn in provider_runs:
        docs, error = _search_provider_multiquery(
            provider_fn=provider_fn,
            queries=search_queries,
            settings=settings,
            per_query_limit=candidates_target,
            total_limit=candidates_target,
        )
        provider_candidates[provider_name] = docs
        provider_errors[provider_name] = error

    selected_provider = ""
    selected_ranked: list[tuple[WebDoc, float]] = []
    for provider_name, _ in provider_runs:
        ranked = _rank_web_docs(query, provider_candidates.get(provider_name, []), settings, top_k=candidates_target)
        score_sum = round(sum(score for _, score in ranked[: max(1, settings.web_rerank_top_k)]), 4)
        trace["providers"].append(
            {
                "name": provider_name,
                "ok": bool(provider_candidates.get(provider_name, [])),
                "count": len(provider_candidates.get(provider_name, [])),
                "ranked_count": len(ranked),
                "rank_score_sum": score_sum,
                "error": provider_errors.get(provider_name, ""),
            }
        )
        if ranked and (not selected_ranked or score_sum > sum(score for _, score in selected_ranked[: max(1, settings.web_rerank_top_k)])):
            selected_provider = provider_name
            selected_ranked = ranked

    filtered_ranked = _apply_confidence_gate(selected_ranked, settings)
    trace["confidence_filtered_count"] = max(0, len(selected_ranked) - len(filtered_ranked))
    web_docs = [doc for doc, _ in filtered_ranked[: settings.web_rerank_top_k]]
    trace["selected_provider"] = selected_provider
    trace["search_results"] = _to_search_results(provider_candidates.get(selected_provider, []))

    if not web_docs:
        errors = [
            str(error).strip() for error in provider_errors.values() if str(error).strip()
        ]
        trace["search_error"] = " | ".join(errors)
    trace["web_search"] = round((time.perf_counter() - search_started) * 1000, 2)
    if not web_docs:
        return [], trace

    expand_started = time.perf_counter()
    expanded = _expand_content_budgeted(question, web_docs, settings)
    trace["web_expand"] = round((time.perf_counter() - expand_started) * 1000, 2)
    distill_started = time.perf_counter()
    distilled, distill_trace = _distill_web_docs(question, expanded, settings)
    trace["web_distill"] = round((time.perf_counter() - distill_started) * 1000, 2)
    trace["distill_results"] = distill_trace
    return distilled, trace


def merge_context_docs(local_docs: list[str], web_docs: list[WebDoc], max_docs: int) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _append(doc: str) -> None:
        normalized = " ".join(doc.split())
        if not normalized:
            return
        fingerprint = hashlib.sha1(normalized.lower().encode("utf-8")).hexdigest()
        if fingerprint in seen:
            return
        seen.add(fingerprint)
        ordered.append(normalized)

    for local in local_docs:
        _append(local)
        if len(ordered) >= max_docs:
            return ordered[:max_docs]

    seen_urls: set[str] = set()
    for web_doc in web_docs:
        url = web_doc.url.strip().lower()
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        _append(web_doc.to_context())
        if len(ordered) >= max_docs:
            return ordered[:max_docs]
    return ordered[:max_docs]


def _search_langchain(question: str, settings: Settings, max_results: int | None = None) -> tuple[list[WebDoc], str]:
    try:
        from langchain_community.tools import DuckDuckGoSearchResults
    except Exception as exc:
        logger.info("LangChain DuckDuckGo unavailable, fallback to DDGS: %s", exc)
        return [], f"langchain unavailable: {exc}"

    try:
        limit = max_results or settings.web_max_results
        tool = DuckDuckGoSearchResults(num_results=limit, output_format="list")
        raw = tool.invoke(question)
    except Exception as exc:
        logger.warning("LangChain DuckDuckGo failed, fallback to DDGS: %s", exc)
        return [], f"langchain invoke failed: {exc}"

    docs: list[WebDoc] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("link") or item.get("url") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        if not url or not snippet:
            continue
        docs.append(
            WebDoc(
                title=title or url,
                url=url,
                content=snippet[: settings.web_max_chars_per_doc],
            )
        )
    limit = max_results or settings.web_max_results
    return docs[:limit], ""


def _search_ddgs(question: str, settings: Settings, max_results: int | None = None) -> tuple[list[WebDoc], str]:
    limit = max_results or settings.web_max_results
    provider_errors: list[str] = []

    # Preferred provider: actively maintained `ddgs` package.
    try:
        from ddgs import DDGS as NewDDGS  # type: ignore[import-not-found]

        docs: list[WebDoc] = []
        with NewDDGS(timeout=settings.web_timeout_sec) as ddgs:
            results = ddgs.text(question, max_results=limit)
            for row in results:
                title = str(row.get("title") or "").strip()
                url = str(row.get("href") or row.get("url") or "").strip()
                snippet = str(row.get("body") or row.get("snippet") or "").strip()
                if not url or not snippet:
                    continue
                docs.append(
                    WebDoc(
                        title=title or url,
                        url=url,
                        content=snippet[: settings.web_max_chars_per_doc],
                    )
                )
        if docs:
            return docs[:limit], ""
    except Exception as exc:
        logger.warning("ddgs package search failed: %s", exc)
        provider_errors.append(f"ddgs search failed: {exc}")

    # Compatibility fallback for old package name.
    try:
        from duckduckgo_search import DDGS as LegacyDDGS  # type: ignore[import-not-found]

        docs = []
        with LegacyDDGS(timeout=settings.web_timeout_sec) as ddgs:
            results = ddgs.text(question, max_results=limit)
            for row in results:
                title = str(row.get("title") or "").strip()
                url = str(row.get("href") or row.get("url") or "").strip()
                snippet = str(row.get("body") or row.get("snippet") or "").strip()
                if not url or not snippet:
                    continue
                docs.append(
                    WebDoc(
                        title=title or url,
                        url=url,
                        content=snippet[: settings.web_max_chars_per_doc],
                    )
                )
        if docs:
            return docs[:limit], ""
    except Exception as exc:
        logger.warning("duckduckgo-search fallback failed: %s", exc)
        provider_errors.append(f"duckduckgo-search failed: {exc}")

    # Final no-dependency fallback: parse DuckDuckGo HTML results.
    html_docs = _search_duckduckgo_html(question, settings, max_results=limit)
    if html_docs:
        return html_docs[:limit], ""
    provider_errors.append("duckduckgo html fallback returned no results")
    return [], " | ".join(provider_errors)


def _search_duckduckgo_html(question: str, settings: Settings, max_results: int | None = None) -> list[WebDoc]:
    limit = max_results or settings.web_max_results
    encoded = urllib.parse.urlencode({"q": question})
    url = f"https://duckduckgo.com/html/?{encoded}"
    request = urllib.request.Request(
        url=url,
        headers={"User-Agent": "Mozilla/5.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.web_timeout_sec) as response:
            html = response.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        logger.warning("DuckDuckGo HTML fallback failed: %s", exc)
        return []

    docs: list[WebDoc] = []
    pattern = re.compile(
        r'<a[^>]+class="result__a"[^>]+href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>.*?'
        r'<a[^>]+class="result__snippet"[^>]*>(?P<snippet>.*?)</a>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(html):
        raw_url = re.sub(r"\s+", " ", match.group("url")).strip()
        title = re.sub(r"<[^>]+>", "", match.group("title"))
        snippet = re.sub(r"<[^>]+>", "", match.group("snippet"))
        clean_url = urllib.parse.unquote(raw_url)
        if clean_url.startswith("//"):
            clean_url = f"https:{clean_url}"
        if not clean_url or not snippet.strip():
            continue
        docs.append(
            WebDoc(
                title=_clean_text(title) or clean_url,
                url=clean_url,
                content=_clean_text(snippet)[: settings.web_max_chars_per_doc],
            )
        )
        if len(docs) >= limit:
            break
    return docs


def _expand_content_budgeted(question: str, web_docs: list[WebDoc], settings: Settings) -> list[WebDoc]:
    expanded_docs: list[WebDoc] = []
    query_stems = _stem_tokens(_tokenize(question))
    for idx, doc in enumerate(web_docs):
        should_expand = idx < settings.web_expand_top_n
        if settings.web_strict_source_verification_enabled:
            should_expand = should_expand or _doc_matches_query_terms(doc, query_stems)
        if not should_expand:
            expanded_docs.append(_truncate_doc(doc, settings))
            continue
        expanded = _load_full_page(doc.url, settings)
        if expanded:
            expanded_docs.append(
                WebDoc(
                    title=doc.title,
                    url=doc.url,
                    content=expanded[: settings.web_max_chars_per_doc],
                    source=doc.source,
                )
            )
        else:
            expanded_docs.append(_truncate_doc(doc, settings))
    return expanded_docs


def _doc_matches_query_terms(doc: WebDoc, query_stems: set[str]) -> bool:
    if not query_stems:
        return False
    doc_stems = set(_stemmed_tokens_for_doc(doc))
    # Expand additional sources only when at least two normalized query terms match.
    return len(query_stems.intersection(doc_stems)) >= 2


def _load_full_page(url: str, settings: Settings) -> str:
    try:
        from langchain_community.document_loaders import WebBaseLoader
    except Exception:
        return ""

    try:
        loader = WebBaseLoader(
            web_paths=[url],
            requests_kwargs={"timeout": settings.web_timeout_sec},
        )
        loaded_docs = loader.load()
    except Exception as exc:
        logger.info("Web page expansion failed for %s: %s", url, exc)
        return ""

    chunks: list[str] = []
    for item in loaded_docs:
        text = getattr(item, "page_content", "")
        cleaned = _clean_text(str(text))
        if cleaned:
            chunks.append(cleaned)
    return "\n".join(chunks).strip()


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _truncate_doc(doc: WebDoc, settings: Settings) -> WebDoc:
    cleaned = _clean_text(doc.content)
    return WebDoc(
        title=doc.title,
        url=doc.url,
        content=cleaned[: settings.web_max_chars_per_doc],
        source=doc.source,
    )


def _search_duckduckgo_html_provider(
    question: str,
    settings: Settings,
    max_results: int | None = None,
) -> tuple[list[WebDoc], str]:
    docs = _search_duckduckgo_html(question, settings, max_results=max_results)
    if docs:
        return docs, ""
    return [], "duckduckgo html returned no results"


def _search_provider_multiquery(
    provider_fn,
    queries: list[str],
    settings: Settings,
    per_query_limit: int,
    total_limit: int,
) -> tuple[list[WebDoc], str]:
    collected: list[WebDoc] = []
    seen_urls: set[str] = set()
    errors: list[str] = []
    for query in queries:
        result = provider_fn(query, settings, per_query_limit)
        if isinstance(result, tuple):
            docs, error = result
        else:
            docs, error = result, ""
        if error:
            errors.append(f"{query}: {error}")
        for doc in docs:
            url_key = doc.url.strip().lower()
            if not url_key or url_key in seen_urls:
                continue
            seen_urls.add(url_key)
            collected.append(doc)
            if len(collected) >= total_limit:
                return collected[:total_limit], " | ".join(errors)
    return collected[:total_limit], " | ".join(errors)


def _build_search_queries(question: str, settings: Settings) -> list[str]:
    base = " ".join(question.split())
    if not base:
        return []
    queries = [base]
    if not settings.web_query_expansion_enabled:
        return queries
    if not _contains_cyrillic(base):
        return queries
    lemma_tokens = [_normalize_token(token) for token in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", base.lower()) if len(token) >= 3]
    lemma_query = " ".join(dict.fromkeys(lemma_tokens))
    if lemma_query and lemma_query not in queries:
        queries.append(lemma_query)
    if len(queries) < settings.web_query_expansion_variants:
        definition_query = f"{base} определение методы"
        if definition_query not in queries:
            queries.append(definition_query)
    if len(queries) < settings.web_query_expansion_variants:
        overview_query = f"обзор {base}"
        if overview_query not in queries:
            queries.append(overview_query)
    return queries[: max(1, settings.web_query_expansion_variants)]


def _postprocess_web_docs(question: str, web_docs: list[WebDoc], settings: Settings) -> list[WebDoc]:
    ranked = _rank_web_docs(question, web_docs, settings, top_k=settings.web_max_results)
    return [doc for doc, _ in ranked]


def _rank_web_docs(
    question: str,
    web_docs: list[WebDoc],
    settings: Settings,
    top_k: int | None = None,
) -> list[tuple[WebDoc, float]]:
    if not web_docs:
        return []

    cleaned: list[WebDoc] = []
    seen_urls: set[str] = set()
    for doc in web_docs:
        url = doc.url.strip()
        title = _clean_text(doc.title)
        content = _clean_text(doc.content)
        if not url or not content:
            continue
        url_key = url.lower()
        if url_key in seen_urls:
            continue
        seen_urls.add(url_key)
        normalized = WebDoc(title=title or url, url=url, content=content, source=doc.source)
        if _is_spam_like_doc(normalized):
            continue
        cleaned.append(normalized)

    if not cleaned:
        return []

    query_tokens = _tokenize(question)
    query_stems = _stem_tokens(query_tokens)
    query_anchors = _select_anchor_stems(query_stems)
    docs_tokens = [_stemmed_tokens_for_doc(doc) for doc in cleaned]
    corpus_stats = _build_corpus_stats(docs_tokens)
    required_anchors = _select_required_anchors(query_stems, corpus_stats)
    required_min_coverage = 1.0 if len(required_anchors) >= 2 else 0.01
    prefer_cyrillic = _contains_cyrillic(question)

    def _score(doc: WebDoc) -> tuple[float, float, int]:
        doc_stems = _stemmed_tokens_for_doc(doc)
        if required_anchors and _anchor_coverage(required_anchors, set(doc_stems)) < required_min_coverage:
            return (-999.0, 0.0, 0)
        bm25_like = _bm25_like_score(query_stems, doc_stems, corpus_stats)
        in_title = sum(1 for token in query_tokens if token in _tokenize(doc.title))
        cyr_bonus = 1 if prefer_cyrillic and _contains_cyrillic(f"{doc.title} {doc.content}") else 0
        anchor_coverage = _anchor_coverage(query_anchors, doc_stems)
        trust_bonus = _domain_trust_score(doc.url) if settings.web_trust_scoring_enabled else 0.0
        return (
            bm25_like + in_title * 0.6 + cyr_bonus * 0.8 + anchor_coverage * 3.0 + trust_bonus,
            anchor_coverage,
            in_title,
        )

    ranked_all = sorted(((doc, _score(doc)[0]) for doc in cleaned), key=lambda item: item[1], reverse=True)
    ranked = [item for item in ranked_all if item[1] > -900.0]
    # Do not over-prune when corpus is small/noisy: fall back to full ranking.
    if len(ranked) < min(2, len(ranked_all)):
        ranked = ranked_all
    limit = top_k or settings.web_max_results
    return ranked[:limit]


def _is_spam_like_doc(doc: WebDoc) -> bool:
    text = f"{doc.title} {doc.content}".lower()
    spam_markers = (
        "анализ сайта",
        "seo-аудит",
        "seo аудит",
        "проверка сайта",
        "проверка позиций",
        "аудит сайта",
        "traffic checker",
    )
    return any(marker in text for marker in spam_markers)


def _domain_trust_score(url: str) -> float:
    host = urllib.parse.urlparse(url).netloc.lower()
    if not host:
        return -0.2
    high_trust = (
        "wikipedia.org",
        "cyberleninka.ru",
        "mining-media.ru",
        "kuzstu.ru",
        "komatsu.com",
    )
    low_trust = (
        "dzen.ru",
        "vk.com",
        "studizba.com",
        "spravochnick.ru",
        "ruwiki.ru",
    )
    if any(host.endswith(domain) for domain in high_trust):
        return 0.8
    if any(host.endswith(domain) for domain in low_trust):
        return -0.45
    return 0.0


def _apply_confidence_gate(ranked_docs: list[tuple[WebDoc, float]], settings: Settings) -> list[tuple[WebDoc, float]]:
    if not settings.web_confidence_gate_enabled or not ranked_docs:
        return ranked_docs
    gated = [item for item in ranked_docs if item[1] >= settings.web_confidence_min_score]
    if len(gated) >= settings.web_confidence_min_docs:
        return gated
    return ranked_docs[: settings.web_confidence_min_docs]


def _tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", text.lower()) if len(token) >= 3}


def _contains_cyrillic(text: str) -> bool:
    return bool(re.search(r"[А-Яа-яЁё]", text))


def _stem_tokens(tokens: set[str]) -> set[str]:
    return {_normalize_token(token) for token in tokens if token}


def _stemmed_tokens_for_doc(doc: WebDoc) -> list[str]:
    text = f"{doc.title} {doc.content}"
    tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", text.lower())
    return [_normalize_token(token) for token in tokens if len(token) >= 3]


def _build_corpus_stats(docs_tokens: list[list[str]]) -> dict[str, object]:
    doc_count = max(1, len(docs_tokens))
    avg_len = sum(len(tokens) for tokens in docs_tokens) / doc_count
    df: Counter[str] = Counter()
    for tokens in docs_tokens:
        for token in set(tokens):
            df[token] += 1
    return {"doc_count": doc_count, "avg_len": max(1.0, avg_len), "df": df}


def _bm25_like_score(query_terms: set[str], doc_tokens: list[str], corpus_stats: dict[str, object]) -> float:
    if not query_terms or not doc_tokens:
        return 0.0
    tf = Counter(doc_tokens)
    doc_len = len(doc_tokens)
    doc_count = int(corpus_stats["doc_count"])
    avg_len = float(corpus_stats["avg_len"])
    df: Counter[str] = corpus_stats["df"]  # type: ignore[assignment]
    k1 = 1.2
    b = 0.75
    score = 0.0
    for term in query_terms:
        term_tf = tf.get(term, 0)
        if term_tf == 0:
            continue
        term_df = df.get(term, 0)
        idf = math.log(1.0 + (doc_count - term_df + 0.5) / (term_df + 0.5))
        denom = term_tf + k1 * (1 - b + b * (doc_len / avg_len))
        score += idf * ((term_tf * (k1 + 1)) / max(denom, 1e-9))
    return score


def _normalize_token(token: str) -> str:
    value = token.lower()
    if len(value) <= 4:
        return value
    for suffix in (
        "иями",
        "ями",
        "ами",
        "иях",
        "ах",
        "иях",
        "ого",
        "его",
        "ому",
        "ему",
        "ыми",
        "ими",
        "ия",
        "ие",
        "ый",
        "ий",
        "ой",
        "ая",
        "яя",
        "ое",
        "ее",
        "ов",
        "ев",
        "ей",
        "ам",
        "ям",
        "ом",
        "ем",
        "у",
        "ю",
        "а",
        "я",
        "ы",
        "и",
        "о",
        "е",
        "s",
        "es",
        "ed",
        "ing",
    ):
        if value.endswith(suffix) and len(value) - len(suffix) >= 4:
            return value[: -len(suffix)]
    return value


def _select_anchor_stems(stems: set[str], max_anchors: int = 3) -> list[str]:
    return sorted(stems, key=len, reverse=True)[:max_anchors]


def _anchor_coverage(anchors: list[str], doc_stems: set[str]) -> float:
    if not anchors:
        return 0.0
    matched = 0
    for anchor in anchors:
        if anchor in doc_stems:
            matched += 1
            continue
        best = max((_token_similarity(anchor, token) for token in doc_stems), default=0.0)
        if best >= 0.72:
            matched += 1
    return matched / len(anchors)


def _select_required_anchors(query_stems: set[str], corpus_stats: dict[str, object]) -> list[str]:
    if not query_stems:
        return []
    df: Counter[str] = corpus_stats["df"]  # type: ignore[assignment]
    doc_count = int(corpus_stats["doc_count"])
    weighted: list[tuple[float, str]] = []
    for stem in query_stems:
        if len(stem) < 6:
            continue
        term_df = df.get(stem, 0)
        idf = math.log(1.0 + (doc_count - term_df + 0.5) / (term_df + 0.5))
        weighted.append((idf, stem))
    if not weighted:
        return []
    weighted.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    # Require top-2 discriminative anchors when available.
    return [item[1] for item in weighted[:2]]


def _token_similarity(left: str, right: str) -> float:
    left_ngrams = _char_ngrams(left, 3)
    right_ngrams = _char_ngrams(right, 3)
    if not left_ngrams or not right_ngrams:
        return 0.0
    inter = len(left_ngrams.intersection(right_ngrams))
    union = len(left_ngrams.union(right_ngrams))
    return inter / union if union else 0.0


def _char_ngrams(token: str, n: int) -> set[str]:
    if len(token) < n:
        return {token}
    return {token[idx : idx + n] for idx in range(len(token) - n + 1)}


def _to_search_results(docs: list[WebDoc]) -> list[dict[str, str]]:
    return [
        {
            "title": doc.title,
            "url": doc.url,
            "snippet": _clean_text(doc.content),
        }
        for doc in docs
    ]


def _distill_web_docs(
    question: str,
    web_docs: list[WebDoc],
    settings: Settings,
) -> tuple[list[WebDoc], list[dict[str, object]]]:
    distill_trace: list[dict[str, object]] = []
    if not settings.web_distill_enabled:
        for doc in web_docs:
            distill_trace.append(
                {
                    "title": doc.title,
                    "url": doc.url,
                    "before": _clean_text(doc.content),
                    "after": _clean_text(doc.content),
                    "distilled": False,
                }
            )
        return web_docs, distill_trace

    distilled_docs: list[WebDoc] = []
    top_n = max(0, settings.web_distill_top_n)
    for idx, doc in enumerate(web_docs):
        if idx >= top_n:
            distilled_docs.append(doc)
            distill_trace.append(
                {
                    "title": doc.title,
                    "url": doc.url,
                    "before": _clean_text(doc.content),
                    "after": _clean_text(doc.content),
                    "distilled": False,
                }
            )
            continue
        distilled_text = _distill_with_llm(question, doc, settings)
        if distilled_text:
            final_text = distilled_text[: settings.web_max_chars_per_doc]
            distilled_docs.append(
                WebDoc(
                    title=doc.title,
                    url=doc.url,
                    content=final_text,
                    source=doc.source,
                )
            )
            distill_trace.append(
                {
                    "title": doc.title,
                    "url": doc.url,
                    "before": _clean_text(doc.content),
                    "after": _clean_text(final_text),
                    "distilled": True,
                }
            )
        else:
            distilled_docs.append(doc)
            distill_trace.append(
                {
                    "title": doc.title,
                    "url": doc.url,
                    "before": _clean_text(doc.content),
                    "after": _clean_text(doc.content),
                    "distilled": False,
                }
            )
    return distilled_docs, distill_trace


def _distill_with_llm(question: str, doc: WebDoc, settings: Settings) -> str:
    base_url = (settings.llm_base_url or "").rstrip("/")
    if not base_url:
        return ""

    source_text = doc.content[: settings.web_distill_input_max_chars]
    if not source_text.strip():
        return ""

    target_lang = "русском" if _contains_cyrillic(question) else "том же языке, что и вопрос"
    system_prompt = (
        "Ты модуль дистилляции веб-контента для RAG. "
        "Очисти текст от мусора, рекламы, повторов и навигационных фрагментов. "
        "Оставь только факты, определения, шаги и ограничения, релевантные вопросу. "
        "Не добавляй фактов от себя. Не искажай смысл. "
        f"Верни результат на {target_lang}. "
        "Допустимы 1-4 абзаца, но нельзя терять ключевую суть."
    )
    user_prompt = (
        f"Вопрос:\n{question}\n\n"
        f"Источник:\n{doc.title}\nURL: {doc.url}\n\n"
        f"Сырой текст страницы:\n{source_text}\n\n"
        "Сформируй очищенный и дистиллированный фрагмент для RAG."
    )
    payload = {
        "model": settings.llm_model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
    }
    request = urllib.request.Request(
        url=f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.llm_api_key or 'local'}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=max(20, settings.web_timeout_sec * 2)) as response:
            raw = response.read().decode("utf-8")
        data = json.loads(raw)
        choices = data.get("choices", [])
        if not choices:
            return ""
        content = str(choices[0].get("message", {}).get("content", "")).strip()
        return _clean_text(content)
    except Exception as exc:
        logger.info("Web distillation failed for %s: %s", doc.url, exc)
        return ""
