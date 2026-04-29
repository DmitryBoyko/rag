from datetime import datetime, timezone
import logging
from pathlib import Path
import hashlib
import re
import time
import urllib.error
import urllib.request
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import require_api_key
from app.db import Base, engine, get_db
from app import models as _models  # noqa: F401  # Ensure metadata includes all ORM models.
from app.services.chat_memory import ChatMemoryService
from app.services.document_store import DocumentStore
from app.services.hipporag_client import HippoRagClient
from app.services.object_storage import ObjectStorage
from app.services.web_retriever import merge_context_docs, web_retriever_with_trace


settings = get_settings()
app = FastAPI(title=settings.app_name)
logger = logging.getLogger(__name__)

uploads_dir = Path(settings.uploads_dir)
hipporag_client = HippoRagClient(settings=settings)
object_storage = ObjectStorage(settings=settings)
chat_memory = ChatMemoryService(settings=settings)


class ChatAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    include_diagnostics: bool = False
    answer_style: str = "detailed"
    use_web_search: bool = True
    session_id: str | None = None
    use_memory: bool | None = None


class ChatAskResponse(BaseModel):
    answer: str
    source_documents: list[str]
    mode: str
    related_topics: list[str] = []
    session_id: str | None = None
    diagnostics: dict[str, object] | None = None


class ChatMemoryViewResponse(BaseModel):
    session_id: str
    messages: list[dict[str, object]]
    summary: str


class ExportTokenResponse(BaseModel):
    session_id: str
    token: str
    expires_in_sec: int


def _doc_fingerprint(text: str) -> str:
    normalized = " ".join(text.split()).lower().encode("utf-8")
    return hashlib.sha1(normalized).hexdigest()


def _preview(text: str, max_chars: int = 220) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[:max_chars].rstrip()}..."


def _looks_like_fallback_answer(answer: str) -> bool:
    text = (answer or "").strip().lower()
    if not text:
        return True
    markers = (
        "не удалось подобрать релевантные фрагменты",
        "по загруженным материалам:",
        "не удалось найти информацию по этому вопросу в загруженных документах",
    )
    return any(marker in text for marker in markers)


def _answer_has_citations(answer: str) -> bool:
    return bool((answer or "").strip()) and bool(re.search(r"\[SOURCE\s+\d+\]", answer, flags=re.IGNORECASE))


def _safe_memory_session(payload: ChatAskRequest, owner_key: str) -> tuple[bool, str | None]:
    if not settings.memory_feature_enabled:
        return False, None
    requested = payload.use_memory
    use_memory = requested if requested is not None else settings.memory_default_enabled
    if not use_memory:
        return False, None
    session_id = chat_memory.normalize_session_id(payload.session_id)
    if len(session_id) > 64:
        session_id = session_id[:64]
    return True, session_id


def _rehydrate_index_from_storage(db: Session, *, force: bool = False) -> int:
    if hipporag_client.has_index and not force:
        return 0
    if force:
        hipporag_client.reset_index_state()

    document_store = DocumentStore(db)
    docs = document_store.list_documents()
    if not docs:
        return 0

    restored_docs: list[str] = []
    for doc in docs:
        try:
            content = object_storage.get_document(str(doc.get("storage_key", "")))
            text = content.decode("utf-8", errors="ignore").strip()
            if text:
                restored_docs.append(text)
        except Exception:
            continue

    if restored_docs:
        hipporag_client.index(restored_docs)
    return len(restored_docs)


@app.on_event("startup")
def startup() -> None:
    Base.metadata.create_all(bind=engine)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    if settings.storage_mode == "s3":
        object_storage.ensure_bucket()
    with Session(engine) as db:
        _rehydrate_index_from_storage(db)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/healthz/stack", dependencies=[Depends(require_api_key)])
def healthz_stack(db: Session = Depends(get_db)) -> dict[str, object]:
    checks: dict[str, str] = {}

    try:
        db.execute(text("SELECT 1"))
        checks["api"] = "ok"
    except Exception:
        checks["api"] = "error"

    try:
        with urllib.request.urlopen("http://frontend", timeout=2) as response:
            checks["frontend"] = "ok" if response.status < 500 else "error"
    except (urllib.error.URLError, TimeoutError):
        checks["frontend"] = "error"

    overall = "ok" if all(state == "ok" for state in checks.values()) else "degraded"
    return {"status": overall, "checks": checks}


@app.get("/models/status", dependencies=[Depends(require_api_key)])
def models_status() -> dict[str, object]:
    return hipporag_client.status()


@app.post("/documents/upload", dependencies=[Depends(require_api_key)])
async def upload_document(
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one file is required")

    document_store = DocumentStore(db)
    created: list[dict[str, object]] = []
    docs_for_index: list[str] = []
    for file in files:
        if not file.filename:
            raise HTTPException(status_code=400, detail="File name is required")

        suffix = Path(file.filename).suffix.lower()
        if suffix not in {".txt", ".md"}:
            raise HTTPException(status_code=400, detail="Only .txt and .md files are supported")

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail=f"File is empty: {file.filename}")

        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"File must be UTF-8 encoded: {file.filename}") from exc

        document_id = str(uuid4())
        stored_name = f"{datetime.now(timezone.utc).strftime('%Y/%m/%d')}/{document_id}{suffix}"
        content_type = file.content_type or "text/plain"
        if settings.storage_mode == "s3":
            checksum, size_bytes = object_storage.put_document(stored_name, raw, content_type)
        else:
            checksum, size_bytes = object_storage.put_document_local_fallback(stored_name, raw)
        metadata = document_store.save_document(
            document_id=document_id,
            original_filename=file.filename,
            storage_key=stored_name,
            content_type=content_type,
            size_bytes=size_bytes,
            checksum_sha256=checksum,
        )
        created.append(metadata)
        docs_for_index.append(text)

    hipporag_client.index(docs_for_index)
    return {"documents": created, "indexed": hipporag_client.has_index}


@app.get("/documents", dependencies=[Depends(require_api_key)])
def list_documents(db: Session = Depends(get_db)) -> dict[str, object]:
    document_store = DocumentStore(db)
    return {"documents": document_store.list_documents()}


@app.post("/documents/reindex", dependencies=[Depends(require_api_key)])
def reindex_documents(db: Session = Depends(get_db)) -> dict[str, object]:
    document_store = DocumentStore(db)
    docs = document_store.list_documents()
    if not docs:
        return {"ok": True, "indexed": False, "documents_reindexed": 0, "message": "No documents to reindex."}

    restored_count = _rehydrate_index_from_storage(db, force=True)
    return {
        "ok": True,
        "indexed": hipporag_client.has_index,
        "documents_reindexed": restored_count,
        "message": f"Reindexed {restored_count} document(s).",
    }


@app.post("/chat/ask", dependencies=[Depends(require_api_key)], response_model=ChatAskResponse)
def chat_ask(
    payload: ChatAskRequest,
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> ChatAskResponse:
    request_started = time.perf_counter()
    owner_key = chat_memory.hash_owner(x_api_key or "")
    use_memory, session_id = _safe_memory_session(payload, owner_key)
    document_store = DocumentStore(db)
    docs = document_store.list_documents()
    if not docs:
        return ChatAskResponse(
            answer="No documents uploaded yet. Upload .txt or .md files to start querying.",
            source_documents=[],
            mode="mock",
            session_id=session_id,
        )

    # Keep a runtime safeguard in case startup rehydration was skipped/failed.
    _rehydrate_index_from_storage(db)

    answer_style = payload.answer_style if payload.answer_style in {"normal", "concise", "detailed"} else "detailed"
    history_payload = None
    retrieval_query = payload.question
    memory_error = ""
    if use_memory and session_id:
        try:
            history_payload = chat_memory.get_history(
                db,
                session_id=session_id,
                owner_key=owner_key,
                question=payload.question,
                answer_style=answer_style,
            )
            if settings.memory_query_rewrite_enabled:
                retrieval_query = chat_memory.rewrite_query(history_payload.messages, payload.question)
        except Exception as exc:
            memory_error = str(exc)
            use_memory = False

    local_started = time.perf_counter()
    retrieved = hipporag_client.retrieve(retrieval_query)
    local_elapsed_ms = round((time.perf_counter() - local_started) * 1000, 2)

    web_docs = []
    web_error = ""
    web_trace: dict[str, object] = {
        "web_search": 0.0,
        "web_expand": 0.0,
        "web_distill": 0.0,
        "search_results": [],
    }
    web_started = time.perf_counter()
    do_web = settings.web_enrichment_enabled and payload.use_web_search
    if do_web:
        try:
            web_docs, web_trace = web_retriever_with_trace(retrieval_query, settings)
        except Exception as exc:  # pragma: no cover - network/provider instability
            web_error = str(exc)
            logger.warning("Web enrichment failed, using local docs only: %s", exc)
        if not web_error:
            web_error = str(web_trace.get("search_error", "")).strip()
    else:
        web_trace = {
            **web_trace,
            "skipped": True,
            "skip_reason": "disabled_by_request" if settings.web_enrichment_enabled else "web_enrichment_disabled",
        }
    web_elapsed_ms = round((time.perf_counter() - web_started) * 1000, 2)

    merge_started = time.perf_counter()
    reserve_for_web = 0
    local_for_merge = retrieved
    if web_docs and do_web and settings.qa_top_k > 0:
        reserve_for_web = min(settings.web_min_mix_docs, len(web_docs), settings.qa_top_k)
        local_budget = max(0, settings.qa_top_k - reserve_for_web)
        local_for_merge = retrieved[:local_budget]
    combined_docs = merge_context_docs(local_for_merge, web_docs, max_docs=settings.qa_top_k)
    merge_elapsed_ms = round((time.perf_counter() - merge_started) * 1000, 2)

    qa_started = time.perf_counter()
    answer = hipporag_client.rag_qa(
        payload.question,
        combined_docs,
        answer_style=answer_style,
        history_messages=(history_payload.messages if history_payload else []),
        memory_summary=(history_payload.summary if history_payload else ""),
        memory_snippets=(history_payload.semantic_snippets if history_payload else []),
    )
    qa_elapsed_ms = round((time.perf_counter() - qa_started) * 1000, 2)

    mode = "indexed" if hipporag_client.has_index else "fallback"
    related_topics = hipporag_client.suggest_related_topics(payload.question) if not combined_docs else []
    if use_memory and session_id:
        try:
            chat_memory.append_message(
                db,
                session_id=session_id,
                owner_key=owner_key,
                role="user",
                content=payload.question,
                meta={"answer_style": answer_style, "use_web_search": payload.use_web_search},
                answer_style=answer_style,
            )
            chat_memory.append_message(
                db,
                session_id=session_id,
                owner_key=owner_key,
                role="assistant",
                content=answer,
                meta={
                    "mode": mode,
                    "sources": combined_docs[: min(5, len(combined_docs))],
                    "web_used": do_web,
                },
                answer_style=answer_style,
            )
        except Exception as exc:
            memory_error = str(exc)

    diagnostics = None
    if payload.include_diagnostics:
        memory_summary_text = history_payload.summary if history_payload else ""
        memory_history_chars = sum(len(item.get("content", "")) for item in (history_payload.messages if history_payload else []))
        memory_snippet_chars = sum(len(item) for item in (history_payload.semantic_snippets if history_payload else []))
        memory_tokens_est = (memory_history_chars + len(memory_summary_text) + memory_snippet_chars) // 4
        session_duration_sec = 0.0
        if history_payload and history_payload.session_started_at:
            session_duration_sec = max(
                0.0,
                round((datetime.now(timezone.utc) - history_payload.session_started_at).total_seconds(), 2),
            )
        combined_fingerprints = {_doc_fingerprint(doc) for doc in combined_docs}
        local_fingerprints = {_doc_fingerprint(doc) for doc in retrieved}
        web_candidates = [doc.to_context() for doc in web_docs]
        web_mixed = [doc for doc in web_candidates if _doc_fingerprint(doc) in combined_fingerprints]
        diagnostics = {
            "diagnostics_version": "1.2",
            "question": payload.question,
            "retrieval_query": retrieval_query,
            "web_enrichment_enabled": settings.web_enrichment_enabled,
            "web_search_used": do_web,
            "use_web_search_requested": payload.use_web_search,
            "memory": {
                "enabled": use_memory,
                "requested": payload.use_memory,
                "session_id": session_id,
                "history_messages_used": len(history_payload.messages if history_payload else []),
                "semantic_snippets_used": len(history_payload.semantic_snippets if history_payload else []),
                "summary_used": bool((history_payload.summary if history_payload else "").strip()),
                "turn_count": history_payload.turn_count if history_payload else 0,
                "history_tokens_in_prompt_est": memory_tokens_est,
                "session_duration_sec": session_duration_sec,
                "trim_policy": {
                    "max_messages": settings.memory_history_last_k,
                    "max_chars": settings.memory_history_max_chars,
                },
                "error": memory_error,
            },
            "timings_ms": {
                "local_retrieve": local_elapsed_ms,
                "web_retrieve": web_elapsed_ms,
                "web_search": web_trace.get("web_search", 0.0),
                "web_expand": web_trace.get("web_expand", 0.0),
                "web_distill": web_trace.get("web_distill", 0.0),
                "merge_context": merge_elapsed_ms,
                "qa_generation": qa_elapsed_ms,
                "total": round((time.perf_counter() - request_started) * 1000, 2),
            },
            "llm": {
                "executed": bool(combined_docs),
                "model": settings.llm_model_name,
                "endpoint": settings.llm_base_url,
                "answer_style": answer_style,
                "answer_chars": len((answer or "").strip()),
                "fallback_suspected": _looks_like_fallback_answer(answer),
                "answer_has_citations": _answer_has_citations(answer),
            },
            "retrieval": {
                "local_found_count": len(retrieved),
                "web_found_count": len(web_docs),
                "retrieved_candidates_count": len(web_trace.get("search_results", [])),
                "combined_count": len(combined_docs),
                "web_reserved_slots": reserve_for_web,
                "web_used_slots": sum(
                    1 for item in web_docs if _doc_fingerprint(item.to_context()) in combined_fingerprints
                ),
                "qa_top_k": settings.qa_top_k,
                "reranked_top_k": settings.web_rerank_top_k,
                "web_confidence_threshold": settings.web_confidence_min_score,
                "web_candidates_dropped_by_confidence": int(web_trace.get("confidence_filtered_count", 0) or 0),
                "web_error": web_error,
            },
            "web_search_text": "\n\n".join(
                (
                    f"[{idx + 1}] {item.get('title', '')}\n"
                    f"URL: {item.get('url', '')}\n"
                    f"{item.get('snippet', '')}"
                ).strip()
                for idx, item in enumerate(web_trace.get("search_results", []))
            ),
            "web_search_results": web_trace.get("search_results", []),
            "web_search_providers": web_trace.get("providers", []),
            "web_distill_results": web_trace.get("distill_results", []),
            "web_found": [
                {
                    "title": doc.title,
                    "url": doc.url,
                    "source": doc.source,
                    "content_preview": _preview(doc.content),
                    "mixed_into_context": _doc_fingerprint(doc.to_context()) in combined_fingerprints,
                }
                for doc in web_docs
            ],
            "mixed_context": [
                {
                    "slot": idx + 1,
                    "type": "web" if _doc_fingerprint(doc) not in local_fingerprints else "local",
                    "preview": _preview(doc),
                }
                for idx, doc in enumerate(combined_docs)
            ],
            "excluded": {
                "web_found_but_not_mixed_count": max(0, len(web_candidates) - len(web_mixed)),
                "combined_outside_qa_budget_count": max(0, len(retrieved) + len(web_docs) - len(combined_docs)),
            },
        }
    return ChatAskResponse(
        answer=answer,
        source_documents=combined_docs,
        mode=mode,
        related_topics=related_topics,
        session_id=session_id,
        diagnostics=diagnostics,
    )


@app.get("/memory/{session_id}", dependencies=[Depends(require_api_key)], response_model=ChatMemoryViewResponse)
def view_memory(
    session_id: str,
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> ChatMemoryViewResponse:
    owner_key = chat_memory.hash_owner(x_api_key or "")
    safe_session_id = chat_memory.normalize_session_id(session_id)
    session = chat_memory.get_or_create_session(db, safe_session_id, owner_key)
    messages = chat_memory.list_session_messages(db, session_id=safe_session_id, owner_key=owner_key, limit=200)
    return ChatMemoryViewResponse(session_id=safe_session_id, messages=messages, summary=session.summary or "")


@app.delete("/memory/{session_id}", dependencies=[Depends(require_api_key)])
def forget_memory_session(
    session_id: str,
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> dict[str, object]:
    owner_key = chat_memory.hash_owner(x_api_key or "")
    safe_session_id = chat_memory.normalize_session_id(session_id)
    deleted = chat_memory.forget_session(db, session_id=safe_session_id, owner_key=owner_key)
    return {"ok": True, "session_id": safe_session_id, "deleted_messages": deleted}


@app.post("/memory/{session_id}/forget-last-turn", dependencies=[Depends(require_api_key)])
def forget_last_turn(
    session_id: str,
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> dict[str, object]:
    owner_key = chat_memory.hash_owner(x_api_key or "")
    safe_session_id = chat_memory.normalize_session_id(session_id)
    deleted = chat_memory.forget_last_turn(db, session_id=safe_session_id, owner_key=owner_key)
    return {"ok": True, "session_id": safe_session_id, "deleted_messages": deleted}


@app.post("/memory/{session_id}/export-token", dependencies=[Depends(require_api_key)], response_model=ExportTokenResponse)
def create_export_token(
    session_id: str,
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> ExportTokenResponse:
    owner_key = chat_memory.hash_owner(x_api_key or "")
    safe_session_id = chat_memory.normalize_session_id(session_id)
    chat_memory.get_or_create_session(db, safe_session_id, owner_key)
    token = chat_memory.create_export_token(session_id=safe_session_id, owner_key=owner_key)
    return ExportTokenResponse(
        session_id=safe_session_id,
        token=token,
        expires_in_sec=max(60, settings.memory_export_token_ttl_sec),
    )


@app.get("/memory/{session_id}/export", dependencies=[Depends(require_api_key)])
def export_memory(
    session_id: str,
    token: str = Query(default=""),
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None),
) -> dict[str, object]:
    owner_key = chat_memory.hash_owner(x_api_key or "")
    safe_session_id = chat_memory.normalize_session_id(session_id)
    if not chat_memory.validate_export_token(session_id=safe_session_id, owner_key=owner_key, token=token):
        raise HTTPException(status_code=403, detail="Invalid or expired export token")
    session = chat_memory.get_or_create_session(db, safe_session_id, owner_key)
    messages = chat_memory.list_session_messages(db, session_id=safe_session_id, owner_key=owner_key, limit=500)
    return {
        "session_id": safe_session_id,
        "summary": session.summary or "",
        "messages": messages,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
