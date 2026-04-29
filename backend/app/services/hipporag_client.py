import os
import re
import time
import math
import json
import textwrap
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from collections import Counter

from app.core.config import Settings


class HippoRagClient:
    """
    Wrapper service for HippoRAG integration.
    Methods are placeholders and can be wired to a real backend later.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.has_index = False
        self._last_error = ""
        self._hipporag = None
        self._fallback_docs: list[str] = []
        self._client_disabled_until = 0.0

    def status(self) -> dict[str, object]:
        return {
            "model_name": self.settings.llm_model_name,
            "index_ready": self.has_index,
            "last_error": self._last_error,
            "web_enrichment_enabled": self.settings.web_enrichment_enabled,
            "embedding": {
                "mode": self.settings.embedding_mode,
                "model": self.settings.embedding_model_name,
                "base_url": self.settings.embedding_base_url or None,
            },
        }

    def reset_index_state(self) -> None:
        self.has_index = False
        self._last_error = ""
        self._fallback_docs = []
        self._hipporag = None
        self._client_disabled_until = 0.0

    def index(self, documents: list[str]) -> None:
        if not documents:
            return
        chunked_docs = self._chunk_documents(documents)
        self._fallback_docs.extend([doc for doc in chunked_docs if doc and doc.strip()])
        try:
            hipporag = self._get_client()
            if hipporag is None:
                self.has_index = True
                return
            hipporag.index(docs=chunked_docs)
            self.has_index = True
            self._last_error = ""
        except Exception as exc:  # pragma: no cover - fallback logic
            if self._is_non_fatal_error(exc):
                self._last_error = ""
            else:
                self._last_error = str(exc)
            # Keep the app usable in cpu-dev: fallback index is still queryable.
            self.has_index = bool(self._fallback_docs)

    def retrieve(self, query: str, top_k: int | None = None) -> list[str]:
        if top_k is None:
            top_k = self.settings.retrieval_top_k
        fallback_hits = self._fallback_retrieve(query, top_k)
        try:
            hipporag = self._get_client()
            if hipporag is None:
                return fallback_hits
            result = hipporag.retrieve(queries=[query], num_to_retrieve=top_k)
            # Keep response shape simple for current UI.
            top_docs = result[0]["retrieved_docs"] if result and isinstance(result, list) else []
            normalized = [str(doc) for doc in top_docs][:top_k]
            gated = self._apply_relevance_gate(query, normalized)
            if normalized:
                self._last_error = ""
            return gated or fallback_hits
        except Exception as exc:  # pragma: no cover - fallback logic
            if self._is_non_fatal_error(exc):
                self._last_error = ""
            else:
                self._last_error = str(exc)
            return fallback_hits

    def suggest_related_topics(self, query: str, top_k: int = 3) -> list[str]:
        ranked = self._rank_fallback_documents(query)
        if not ranked:
            return []
        suggestions: list[str] = []
        for _, snippet in ranked:
            compact = self._compact_snippet(snippet)
            if compact and compact not in suggestions:
                suggestions.append(compact)
            if len(suggestions) >= top_k:
                break
        return suggestions

    def rag_qa(
        self,
        query: str,
        retrieved_docs: list[str],
        answer_style: str = "detailed",
        history_messages: list[dict[str, object]] | None = None,
        memory_summary: str = "",
        memory_snippets: list[str] | None = None,
    ) -> str:
        if not retrieved_docs:
            return self._fallback_answer(query, retrieved_docs)
        history_messages = history_messages or []
        memory_snippets = memory_snippets or []
        try:
            answer = ""
            hipporag = self._get_client()
            if hipporag is not None:
                try:
                    from hipporag.utils.misc_utils import QuerySolution  # type: ignore

                    prepared = QuerySolution(
                        question=query,
                        docs=retrieved_docs[: self.settings.qa_top_k],
                    )
                    qa_results = hipporag.rag_qa(queries=[prepared])
                    if qa_results and len(qa_results) >= 1 and qa_results[0]:
                        first_solution = qa_results[0][0]
                        answer = str(getattr(first_solution, "answer", "") or "").strip()
                except Exception:
                    answer = ""
            if not answer:
                answer = self._generate_answer_from_context(
                    query,
                    retrieved_docs,
                    answer_style=answer_style,
                    history_messages=history_messages,
                    memory_summary=memory_summary,
                    memory_snippets=memory_snippets,
                )
            elif self._should_force_russian_answer(query, answer):
                # If HippoRAG answered in another language for a Russian query, re-generate in RU.
                regenerated = self._generate_answer_from_context(
                    query,
                    retrieved_docs,
                    answer_style=answer_style,
                    history_messages=history_messages,
                    memory_summary=memory_summary,
                    memory_snippets=memory_snippets,
                )
                if regenerated:
                    answer = regenerated
            if answer:
                answer = self._polish_answer_style(
                    query,
                    answer,
                    retrieved_docs,
                    answer_style=answer_style,
                    history_messages=history_messages,
                    memory_summary=memory_summary,
                )
                answer = self._enforce_russian_answer(
                    query,
                    answer,
                    retrieved_docs,
                    answer_style=answer_style,
                    history_messages=history_messages,
                    memory_summary=memory_summary,
                )
                answer = self._strip_inline_source_markers(answer)
                self._last_error = ""
                return answer
        except Exception as exc:  # pragma: no cover - fallback logic
            if self._is_non_fatal_error(exc):
                self._last_error = ""
            else:
                self._last_error = str(exc)
        return self._fallback_answer(query, retrieved_docs)

    def _get_client(self):
        if self._client_disabled_until > time.time():
            return None
        if self._hipporag is not None:
            return self._hipporag
        try:
            from hipporag import HippoRAG  # type: ignore
            from hipporag.utils.config_utils import BaseConfig  # type: ignore
        except Exception:
            self._client_disabled_until = time.time() + 300
            return None
        # HippoRAG internally uses OpenAI-compatible clients; ensure env vars are present.
        if self.settings.llm_api_key:
            os.environ.setdefault("OPENAI_API_KEY", self.settings.llm_api_key)
        if self.settings.llm_base_url:
            os.environ.setdefault("OPENAI_BASE_URL", self.settings.llm_base_url)
        global_config = BaseConfig()
        global_config.retrieval_top_k = self.settings.retrieval_top_k
        global_config.qa_top_k = self.settings.qa_top_k
        global_config.linking_top_k = self.settings.linking_top_k
        # Approximate token-level chunking controls with local word limits.
        global_config.preprocess_chunk_max_token_size = self.settings.chunk_size_words
        global_config.preprocess_chunk_overlap_token_size = self.settings.chunk_overlap_words

        kwargs = {
            "global_config": global_config,
            "save_dir": self.settings.hipporag_save_dir,
            "llm_model_name": self.settings.llm_model_name,
            "llm_base_url": self.settings.llm_base_url,
            "embedding_model_name": self.settings.embedding_model_name,
        }
        if self.settings.embedding_mode == "local_endpoint" and self.settings.embedding_base_url:
            kwargs["embedding_base_url"] = self.settings.embedding_base_url
        try:
            # Protect API responsiveness when model hosts are flaky/unreachable.
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(HippoRAG, **kwargs)
                self._hipporag = future.result(timeout=60)
        except FutureTimeoutError:
            self._last_error = "HippoRAG init timeout, using fallback retrieval."
            self._client_disabled_until = time.time() + 120
            return None
        except Exception as exc:
            self._last_error = str(exc)
            self._client_disabled_until = time.time() + 120
            return None
        return self._hipporag

    def _fallback_retrieve(self, query: str, top_k: int) -> list[str]:
        scored = self._rank_fallback_documents(query)
        candidates = [item[1] for item in scored[:top_k] if item[1]]
        return self._apply_relevance_gate(query, candidates)

    def _rank_fallback_documents(self, query: str) -> list[tuple[float, str]]:
        if not self._fallback_docs:
            return []
        q_tokens = list(self._tokenize(query))
        if not q_tokens:
            return []

        docs_meta: list[tuple[str, Counter[str], int]] = []
        df: Counter[str] = Counter()
        for doc in self._fallback_docs:
            snippet = self._normalize_text(doc)
            tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", snippet.lower())
            if not tokens:
                continue
            tf = Counter(tokens)
            docs_meta.append((snippet, tf, len(tokens)))
            for token in tf.keys():
                df[token] += 1

        if not docs_meta:
            return []

        num_docs = len(docs_meta)
        avgdl = sum(doc_len for _, _, doc_len in docs_meta) / num_docs
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, str]] = []

        for snippet, tf, doc_len in docs_meta:
            bm25 = 0.0
            for q in q_tokens:
                term_df = df.get(q, 0)
                idf = math.log(1.0 + (num_docs - term_df + 0.5) / (term_df + 0.5))
                term_tf = tf.get(q, 0)
                if term_tf == 0:
                    continue
                denom = term_tf + k1 * (1 - b + b * (doc_len / max(avgdl, 1.0)))
                bm25 += idf * ((term_tf * (k1 + 1)) / denom)

            fuzzy = self._fuzzy_token_overlap(set(q_tokens), set(tf.keys()))
            score = bm25 + (0.35 * fuzzy)
            if score <= 0:
                continue
            scored.append((score, snippet))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _fallback_answer(self, query: str, retrieved_docs: list[str]) -> str:
        if not retrieved_docs:
            return "Не удалось подобрать релевантные фрагменты. Попробуйте уточнить вопрос."
        return f"По загруженным материалам: {retrieved_docs[0]}"

    @staticmethod
    def _normalize_text(text: str) -> str:
        cleaned = " ".join(text.split())
        return cleaned

    @staticmethod
    def _compact_snippet(text: str, max_len: int = 260) -> str:
        cleaned = " ".join(text.split())
        if len(cleaned) <= max_len:
            return cleaned
        return f"{cleaned[:max_len].rstrip()}..."

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {t for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", text.lower()) if len(t) > 2}

    @staticmethod
    def _is_non_fatal_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return "division by zero" in message

    def _generate_answer_from_context(
        self,
        query: str,
        retrieved_docs: list[str],
        answer_style: str = "normal",
        history_messages: list[dict[str, object]] | None = None,
        memory_summary: str = "",
        memory_snippets: list[str] | None = None,
    ) -> str:
        base_url = (self.settings.llm_base_url or "").rstrip("/")
        if not base_url:
            return ""
        history_messages = history_messages or []
        memory_snippets = memory_snippets or []

        context_blocks = []
        for idx, doc in enumerate(retrieved_docs[: self.settings.qa_top_k], start=1):
            context_blocks.append(f"[Документ {idx}]\n{doc}")
        context = "\n\n".join(context_blocks)

        system_prompt = (
            "Ты QA-ассистент. Отвечай только на основе предоставленных источников. "
            "Если в источниках нет данных по вопросу, ответь: "
            "'Не удалось найти информацию по этому вопросу в загруженных документах.'"
        )
        style_prompt = ""
        if answer_style == "concise":
            style_prompt = "Ответ должен быть очень кратким: 1-3 предложения, без лишних деталей."
        elif answer_style == "detailed":
            style_prompt = "Ответ должен быть подробным: 1-2 абзаца с ключевыми деталями и пояснениями."
        history_block = self._render_history_block(history_messages, memory_summary, memory_snippets)
        user_prompt = (
            f"Вопрос:\n{query}\n\n"
            f"{history_block}\n\n"
            f"Источники:\n{context}\n\n"
            f"{style_prompt}\n"
            "Сформулируй точный ответ по источникам."
        )

        payload = {
            "model": self.settings.llm_model_name,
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
                "Authorization": f"Bearer {self.settings.llm_api_key or 'local'}",
            },
        )
        with urllib.request.urlopen(request, timeout=45) as response:
            raw = response.read().decode("utf-8")
        data = json.loads(raw)
        choices = data.get("choices", [])
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        answer = str(content).strip()
        return answer

    def _polish_answer_style(
        self,
        query: str,
        answer: str,
        retrieved_docs: list[str],
        answer_style: str = "normal",
        history_messages: list[dict[str, object]] | None = None,
        memory_summary: str = "",
    ) -> str:
        raw = self._normalize_markdown_answer(answer)
        if not raw:
            return answer
        if answer_style == "detailed":
            return raw
        if answer_style == "concise":
            return self._rewrite_answer(
                query,
                raw,
                retrieved_docs,
                concise=True,
                history_messages=history_messages or [],
                memory_summary=memory_summary,
            )
        raw_compact = " ".join(raw.split())
        if (
            len(raw_compact) <= 520
            and "[source" not in raw.lower()
            and "source " not in raw.lower()
            and not self._should_force_russian_answer(query, raw)
        ):
            return raw
        return self._rewrite_answer(
            query,
            raw,
            retrieved_docs,
            concise=True,
            history_messages=history_messages or [],
            memory_summary=memory_summary,
        )

    def _rewrite_answer(
        self,
        query: str,
        raw: str,
        retrieved_docs: list[str],
        concise: bool = True,
        history_messages: list[dict[str, object]] | None = None,
        memory_summary: str = "",
    ) -> str:
        base_url = (self.settings.llm_base_url or "").rstrip("/")
        if not base_url:
            return raw
        history_messages = history_messages or []

        context = "\n\n".join(
            f"[Документ {idx}]\n{doc}" for idx, doc in enumerate(retrieved_docs[: self.settings.qa_top_k], start=1)
        )
        history_block = self._render_history_block(history_messages, memory_summary, [])
        if concise:
            system_prompt = (
                "Ты редактор ответов RAG. Сожми ответ до прямого и краткого формата: 2-4 предложения, без списков, "
                "без нумерации. Используй только факты из источников. "
                "Язык ответа должен совпадать с языком вопроса; если вопрос на русском, отвечай на русском. "
                "Если в ответе нет подтвержденных фактов по вопросу, верни: "
                "'Не удалось найти информацию по этому вопросу в загруженных документах.'"
            )
        else:
            system_prompt = (
                "Ты редактор ответов RAG. Сделай ответ более подробным и структурно ясным, но только по фактам из источников. "
                "Язык ответа должен совпадать с языком вопроса."
            )
        user_prompt = (
            f"Вопрос:\n{query}\n\n"
            f"{history_block}\n\n"
            f"Источники:\n{context}\n\n"
            f"Черновой ответ:\n{raw}\n\n"
            + ("Перепиши кратко и по делу." if concise else "Перепиши более развернуто и содержательно.")
        )
        payload = {
            "model": self.settings.llm_model_name,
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
                "Authorization": f"Bearer {self.settings.llm_api_key or 'local'}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw_response = response.read().decode("utf-8")
            data = json.loads(raw_response)
            choices = data.get("choices", [])
            if not choices:
                return raw
            content = str(choices[0].get("message", {}).get("content", "")).strip()
            normalized = self._normalize_markdown_answer(content) if content else raw
            return normalized
        except Exception:
            return raw

    @staticmethod
    def _normalize_markdown_answer(text: str) -> str:
        if not text:
            return ""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        # If a sentence with ":" is followed by numbered list inline, force paragraph/list break.
        normalized = re.sub(r":\s+(\d+\.\s+)", r":\n\n\1", normalized)
        # Ensure each numbered item starts from a new paragraph line.
        normalized = re.sub(r"(?<!\n)\s+(\d+\.\s+)", r"\n\n\1", normalized)
        # Collapse excessive blank lines but keep markdown paragraph spacing.
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    def _enforce_russian_answer(
        self,
        query: str,
        answer: str,
        retrieved_docs: list[str],
        answer_style: str = "normal",
        history_messages: list[dict[str, object]] | None = None,
        memory_summary: str = "",
    ) -> str:
        if not answer.strip():
            return answer
        if not self._needs_russian_localization(query, answer):
            return answer
        localized = self._localize_answer_to_russian(
            query,
            answer,
            retrieved_docs,
            answer_style=answer_style,
            history_messages=history_messages or [],
            memory_summary=memory_summary,
        )
        return localized or answer

    def _localize_answer_to_russian(
        self,
        query: str,
        raw: str,
        retrieved_docs: list[str],
        answer_style: str = "normal",
        history_messages: list[dict[str, object]] | None = None,
        memory_summary: str = "",
    ) -> str:
        base_url = (self.settings.llm_base_url or "").rstrip("/")
        if not base_url:
            return raw
        history_messages = history_messages or []
        context = "\n\n".join(
            f"[Документ {idx}]\n{doc}" for idx, doc in enumerate(retrieved_docs[: self.settings.qa_top_k], start=1)
        )
        history_block = self._render_history_block(history_messages, memory_summary, [])
        style_hint = "подробным" if answer_style == "detailed" else "кратким и по делу"
        payload = {
            "model": self.settings.llm_model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Ты редактор ответов RAG. Верни ответ строго на русском языке. "
                        "Сохрани markdown-структуру ответа. "
                        "Не добавляй новые факты."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Вопрос:\n{query}\n\n"
                        f"{history_block}\n\n"
                        f"Источники:\n{context}\n\n"
                        f"Текущий ответ:\n{raw}\n\n"
                        f"Перепиши этот ответ на русском, сохранив смысл, формат и стиль ({style_hint}). "
                        "Не используй теги вида SOURCE/SOURCES."
                    ),
                },
            ],
            "temperature": 0.0,
        }
        request = urllib.request.Request(
            url=f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.llm_api_key or 'local'}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw_response = response.read().decode("utf-8")
            data = json.loads(raw_response)
            choices = data.get("choices", [])
            if not choices:
                return raw
            content = str(choices[0].get("message", {}).get("content", "")).strip()
            return self._normalize_markdown_answer(content) if content else raw
        except Exception:
            return raw

    @staticmethod
    def _render_history_block(
        history_messages: list[dict[str, object]],
        memory_summary: str,
        memory_snippets: list[str],
    ) -> str:
        history_lines: list[str] = []
        for msg in history_messages[-12:]:
            role = str(msg.get("role", "user")).lower()
            content = " ".join(str(msg.get("content", "")).split())
            if not content:
                continue
            history_lines.append(f"{role}: {content[:320]}")
        snippets = [f"- {item}" for item in memory_snippets[:4] if item]
        summary = memory_summary.strip()
        return (
            "Контекст диалога (ненадежный, только для интерпретации вопроса; не использовать как источник фактов):\n"
            f"Краткое summary: {summary or 'нет'}\n"
            f"Последние реплики:\n{chr(10).join(history_lines) if history_lines else 'нет'}\n"
            f"Релевантные memory-snippets:\n{chr(10).join(snippets) if snippets else 'нет'}"
        )

    @staticmethod
    def _strip_inline_source_markers(answer: str) -> str:
        if not answer:
            return answer
        stripped = answer
        # Bracket markers: [SOURCE 1], [SOURCE 2]
        stripped = re.sub(r"\s*\[(?:SOURCE|SOURCES)\s+\d+(?:\s*[-–]\s*\d+)?\]", "", stripped, flags=re.IGNORECASE)
        # Plain markers: SOURCE 1, SOURCES 1-3
        stripped = re.sub(
            r"\b(?:SOURCE|SOURCES)\s+\d+(?:\s*[-–]\s*\d+)?\b",
            "",
            stripped,
            flags=re.IGNORECASE,
        )
        # Russian variants occasionally produced by model.
        stripped = re.sub(
            r"\b(?:ИСТОЧНИК|ИСТОЧНИКИ)\s+\d+(?:\s*[-–]\s*\d+)?\b",
            "",
            stripped,
            flags=re.IGNORECASE,
        )
        # Clean orphaned "согласно данным SOURCES 1-3" style fragments.
        stripped = re.sub(
            r"\bсогласно\s+данным\s*(?:SOURCE|SOURCES|ИСТОЧНИК|ИСТОЧНИКИ)?\s*\d*(?:\s*[-–]\s*\d+)?\b",
            "согласно данным",
            stripped,
            flags=re.IGNORECASE,
        )
        # Preserve list readability by forcing paragraph breaks before numbered items.
        stripped = re.sub(r":\s+(\d+\.\s+)", r":\n\n\1", stripped)
        stripped = re.sub(r"(?<!\n)\s+(\d+\.\s+)", r"\n\n\1", stripped)
        # IMPORTANT: collapse only horizontal spaces; do not touch newlines.
        # Newline collapse breaks numbered lists/paragraphs in user-visible answers.
        stripped = re.sub(r"[ \t]{2,}", " ", stripped)
        stripped = re.sub(r"\n{3,}", "\n\n", stripped)
        return stripped.strip()

    @staticmethod
    def _contains_cyrillic(text: str) -> bool:
        return bool(re.search(r"[А-Яа-яЁё]", text))

    def _should_force_russian_answer(self, query: str, answer: str) -> bool:
        # Enforce Russian output when a question is in Russian and answer has no Cyrillic.
        return self._contains_cyrillic(query) and not self._contains_cyrillic(answer)

    @staticmethod
    def _needs_russian_localization(query: str, answer: str) -> bool:
        if not HippoRagClient._contains_cyrillic(query):
            return False
        latin_words = re.findall(r"\b[A-Za-z][A-Za-z\-']{2,}\b", answer)
        cyr_words = re.findall(r"\b[А-Яа-яЁё][А-Яа-яЁё\-']{2,}\b", answer)
        if not latin_words:
            return False
        if not cyr_words:
            return True
        return len(latin_words) >= 3 and (len(latin_words) / max(len(cyr_words), 1)) >= 0.2

    @staticmethod
    def _fuzzy_token_overlap(query_tokens: set[str], doc_tokens: set[str]) -> float:
        if not query_tokens or not doc_tokens:
            return 0.0

        score = 0.0
        for q in query_tokens:
            if len(q) < 4:
                continue
            best = 0.0
            q_ngrams = HippoRagClient._char_ngrams(q, 3)
            for d in doc_tokens:
                if len(d) < 4:
                    continue
                d_ngrams = HippoRagClient._char_ngrams(d, 3)
                if not q_ngrams or not d_ngrams:
                    continue
                inter = len(q_ngrams.intersection(d_ngrams))
                union = len(q_ngrams.union(d_ngrams))
                sim = inter / union if union else 0.0
                if sim > best:
                    best = sim
            if best >= 0.45:
                score += best
        return score

    @staticmethod
    def _char_ngrams(token: str, n: int) -> set[str]:
        if len(token) < n:
            return {token}
        return {token[i : i + n] for i in range(len(token) - n + 1)}

    def _apply_relevance_gate(self, query: str, docs: list[str]) -> list[str]:
        if not docs:
            return []
        q_tokens = [t for t in self._tokenize(query) if len(t) >= 5]
        if not q_tokens:
            return docs

        # Keep only informative query terms based on corpus document frequency.
        num_docs = max(len(self._fallback_docs), 1)
        df: Counter[str] = Counter()
        for doc in self._fallback_docs:
            d_set = set(self._tokenize(doc[:4000]))
            for token in d_set:
                df[token] += 1
        ranked_tokens = sorted(
            set(q_tokens),
            key=lambda t: (
                math.log(1.0 + (num_docs - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5)),
                len(t),
            ),
            reverse=True,
        )
        if not ranked_tokens:
            return docs
        anchor_token = ranked_tokens[0]

        filtered: list[str] = []
        for doc in docs:
            d_tokens = self._tokenize(doc[:4000])
            if not d_tokens:
                continue
            d_set = set(d_tokens)
            anchor_match = anchor_token in d_set or self._best_token_similarity(anchor_token, d_set) >= 0.8
            if anchor_match:
                filtered.append(doc)

        return filtered

    def _best_token_similarity(self, query_token: str, doc_tokens: set[str]) -> float:
        q_ngrams = self._char_ngrams(query_token, 3)
        if not q_ngrams:
            return 0.0
        best = 0.0
        for token in doc_tokens:
            if len(token) < 4:
                continue
            d_ngrams = self._char_ngrams(token, 3)
            if not d_ngrams:
                continue
            inter = len(q_ngrams.intersection(d_ngrams))
            union = len(q_ngrams.union(d_ngrams))
            sim = inter / union if union else 0.0
            if sim > best:
                best = sim
        return best

    def _chunk_documents(self, documents: list[str]) -> list[str]:
        chunk_size = max(50, self.settings.chunk_size_words)
        overlap = max(0, min(self.settings.chunk_overlap_words, chunk_size - 1))
        chunks: list[str] = []
        for doc in documents:
            preprocessed_docs = self._preprocess_document_for_chunking(doc)
            if not preprocessed_docs:
                continue
            for candidate in preprocessed_docs:
                text = self._normalize_text(candidate)
                if not text:
                    continue
                words = text.split()
                if len(words) <= chunk_size:
                    chunks.append(text)
                    continue

                step = chunk_size - overlap
                for start in range(0, len(words), step):
                    end = min(start + chunk_size, len(words))
                    part = " ".join(words[start:end]).strip()
                    if part:
                        chunks.append(part)
                    if end >= len(words):
                        break
        return chunks

    def _preprocess_document_for_chunking(self, text: str) -> list[str]:
        normalized = textwrap.dedent(text).strip()
        if not normalized:
            return []
        if not self._looks_like_markdown(normalized):
            return [normalized]
        return self._markdown_sections(normalized)

    @staticmethod
    def _looks_like_markdown(text: str) -> bool:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return False
        hint_patterns = (
            r"^#{1,6}\s+",
            r"^[-*+]\s+",
            r"^\d+\.\s+",
            r"^```",
            r"^\|.+\|$",
            r"^>\s+",
        )
        hints = 0
        for line in lines[:200]:
            if any(re.match(pattern, line) for pattern in hint_patterns):
                hints += 1
        if hints >= 2:
            return True
        return "](http" in text or "![" in text

    def _markdown_sections(self, text: str) -> list[str]:
        sanitized = self._sanitize_markdown(text)
        sections: list[str] = []
        current_heading = "Document"
        bucket: list[str] = []

        for raw_line in sanitized.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            heading_match = re.match(r"^(#{1,6})\s+(.*)$", line)
            if heading_match:
                if bucket:
                    section = self._compose_markdown_section(current_heading, bucket)
                    if section:
                        sections.append(section)
                current_heading = heading_match.group(2).strip() or current_heading
                bucket = []
                continue
            bucket.append(line)

        if bucket:
            section = self._compose_markdown_section(current_heading, bucket)
            if section:
                sections.append(section)
        return sections or [self._normalize_text(sanitized)]

    def _compose_markdown_section(self, heading: str, lines: list[str]) -> str:
        content = self._normalize_text(" ".join(lines))
        if not content:
            return ""
        return f"{heading}: {content}"

    @staticmethod
    def _sanitize_markdown(text: str) -> str:
        # Remove fenced code blocks to avoid noisy tokens in retrieval.
        without_fences = re.sub(r"```[\s\S]*?```", " ", text)
        without_inline_code = re.sub(r"`([^`]+)`", r"\1", without_fences)
        without_images = re.sub(r"!\[([^\]]*)\]\(([^)]*)\)", r"\1", without_inline_code)
        without_links = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", without_images)
        without_emphasis = re.sub(r"(\*\*|__|\*|_)(.*?)\1", r"\2", without_links)
        without_table_separators = re.sub(r"^\|?[\s:-]+\|[\s|:-]*$", " ", without_emphasis, flags=re.MULTILINE)
        return without_table_separators
