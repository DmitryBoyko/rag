from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import secrets
import time
from typing import Any

from sqlalchemy import delete, desc, func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import ChatMessage, ChatSession


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
TOKEN_PATTERN = re.compile(r"(sk-[A-Za-z0-9]{12,}|Bearer\s+[A-Za-z0-9._-]{16,})", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", flags=re.IGNORECASE)
PHONE_PATTERN = re.compile(r"\+?\d[\d\-\s()]{8,}\d")

_rate_window: dict[tuple[str, str], list[float]] = defaultdict(list)
_export_tokens: dict[tuple[str, str], tuple[str, float]] = {}


@dataclass
class HistoryPayload:
    session_id: str
    summary: str
    messages: list[dict[str, Any]]
    semantic_snippets: list[str]
    turn_count: int
    session_started_at: datetime | None


class ChatMemoryService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @staticmethod
    def hash_owner(owner_raw: str) -> str:
        normalized = (owner_raw or "").strip()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def normalize_session_id(self, session_id: str | None) -> str:
        if not session_id:
            return secrets.token_urlsafe(18)
        value = session_id.strip()
        if not SESSION_ID_PATTERN.match(value):
            return secrets.token_urlsafe(18)
        return value

    def assert_within_rate_limit(self, owner_key: str, *, kind: str) -> None:
        limit = (
            self.settings.memory_write_rate_limit_per_minute
            if kind == "write"
            else self.settings.memory_read_rate_limit_per_minute
        )
        now = time.time()
        window = _rate_window[(owner_key, kind)]
        cutoff = now - 60
        while window and window[0] < cutoff:
            window.pop(0)
        if len(window) >= max(1, limit):
            raise ValueError(f"Memory {kind} rate limit exceeded")
        window.append(now)

    def redact_sensitive(self, text: str) -> str:
        cleaned = text or ""
        cleaned = TOKEN_PATTERN.sub("[REDACTED_TOKEN]", cleaned)
        cleaned = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
        cleaned = PHONE_PATTERN.sub("[REDACTED_PHONE]", cleaned)
        return cleaned.strip()

    def get_or_create_session(self, db: Session, session_id: str, owner_key: str) -> ChatSession:
        existing = db.get(ChatSession, session_id)
        if existing is None:
            existing = ChatSession(id=session_id, owner_key=owner_key)
            db.add(existing)
            db.commit()
            db.refresh(existing)
            return existing
        if existing.owner_key != owner_key:
            raise ValueError("Invalid session owner")
        return existing

    def append_message(
        self,
        db: Session,
        *,
        session_id: str,
        owner_key: str,
        role: str,
        content: str,
        meta: dict[str, Any] | None = None,
        answer_style: str | None = None,
    ) -> None:
        self.assert_within_rate_limit(owner_key, kind="write")
        clean_role = role.strip().lower()
        if clean_role not in {"user", "assistant", "system_summary"}:
            raise ValueError("Unsupported memory role")
        clean_content = self.redact_sensitive(content)
        if not clean_content:
            raise ValueError("Message content is empty after redaction")
        session = self.get_or_create_session(db, session_id, owner_key)
        if answer_style in {"normal", "concise", "detailed"}:
            session.preferred_answer_style = answer_style
        message = ChatMessage(
            session_id=session_id,
            owner_key=owner_key,
            role=clean_role,
            content=clean_content,
            meta=json.dumps(meta or {}, ensure_ascii=False),
        )
        db.add(message)
        db.commit()
        self._trim_session(db, session_id=session_id, owner_key=owner_key)
        self._enforce_retention(db)
        self._refresh_summary_if_needed(db, session_id=session_id, owner_key=owner_key)

    def get_history(
        self,
        db: Session,
        *,
        session_id: str,
        owner_key: str,
        question: str,
        answer_style: str,
    ) -> HistoryPayload:
        self.assert_within_rate_limit(owner_key, kind="read")
        session = self.get_or_create_session(db, session_id, owner_key)
        query = (
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id, ChatMessage.owner_key == owner_key, ChatMessage.role != "system_summary")
            .order_by(desc(ChatMessage.created_at), desc(ChatMessage.id))
            .limit(max(1, self.settings.memory_history_last_k))
        )
        recent = list(reversed(db.scalars(query).all()))
        messages: list[dict[str, Any]] = []
        used_chars = 0
        max_chars = max(200, self.settings.memory_history_max_chars)
        for row in reversed(recent):
            payload = {"role": row.role, "content": row.content, "meta": self._decode_meta(row.meta)}
            payload_chars = len(payload["content"])
            if used_chars + payload_chars > max_chars and messages:
                continue
            used_chars += payload_chars
            messages.insert(0, payload)
        semantic = self.get_semantic_snippets(
            db,
            session_id=session_id,
            owner_key=owner_key,
            query_text=question,
            top_k=self.settings.memory_semantic_top_k,
        )
        style = session.preferred_answer_style
        if answer_style not in {"normal", "concise", "detailed"} and style in {"normal", "concise", "detailed"}:
            answer_style = style
        turn_count = db.scalar(
            select(func.count(ChatMessage.id)).where(
                ChatMessage.session_id == session_id,
                ChatMessage.owner_key == owner_key,
                ChatMessage.role != "system_summary",
            )
        )
        return HistoryPayload(
            session_id=session_id,
            summary=session.summary or "",
            messages=messages,
            semantic_snippets=semantic,
            turn_count=int(turn_count or 0),
            session_started_at=session.created_at,
        )

    def rewrite_query(self, history: list[dict[str, Any]], question: str) -> str:
        if not history:
            return question
        last_user = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
        if not last_user:
            return question
        query = question.strip()
        if len(query.split()) >= 6:
            return query
        return f"{query}\n\nКонтекст предыдущего вопроса: {last_user[:220]}"

    def get_semantic_snippets(
        self,
        db: Session,
        *,
        session_id: str,
        owner_key: str,
        query_text: str,
        top_k: int,
    ) -> list[str]:
        if top_k <= 0:
            return []
        rows = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id, ChatMessage.owner_key == owner_key, ChatMessage.role != "system_summary")
            .order_by(desc(ChatMessage.created_at), desc(ChatMessage.id))
            .limit(60)
        ).all()
        if not rows:
            return []
        q_tokens = self._tokens(query_text)
        scored: list[tuple[float, str]] = []
        for pos, row in enumerate(rows):
            tokens = self._tokens(row.content)
            if not tokens:
                continue
            overlap = len(q_tokens.intersection(tokens))
            jaccard = overlap / max(1, len(q_tokens.union(tokens)))
            recency_bonus = max(0.0, 1.0 - (pos / 80))
            score = jaccard + (0.15 * recency_bonus)
            if score <= 0:
                continue
            scored.append((score, row.content))
        scored.sort(key=lambda item: item[0], reverse=True)
        unique: list[str] = []
        for _, content in scored:
            compact = " ".join(content.split())
            if compact and compact not in unique:
                unique.append(compact[:280])
            if len(unique) >= top_k:
                break
        return unique

    def forget_last_turn(self, db: Session, *, session_id: str, owner_key: str) -> int:
        rows = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id, ChatMessage.owner_key == owner_key, ChatMessage.role != "system_summary")
            .order_by(desc(ChatMessage.created_at), desc(ChatMessage.id))
            .limit(2)
        ).all()
        if not rows:
            return 0
        deleted = 0
        for row in rows:
            db.delete(row)
            deleted += 1
        db.commit()
        return deleted

    def forget_session(self, db: Session, *, session_id: str, owner_key: str) -> int:
        self.get_or_create_session(db, session_id, owner_key)
        rows = db.scalars(
            select(ChatMessage).where(ChatMessage.session_id == session_id, ChatMessage.owner_key == owner_key)
        ).all()
        for row in rows:
            db.delete(row)
        session = db.get(ChatSession, session_id)
        if session is not None:
            db.delete(session)
        db.commit()
        return len(rows)

    def list_session_messages(self, db: Session, *, session_id: str, owner_key: str, limit: int = 100) -> list[dict[str, Any]]:
        self.assert_within_rate_limit(owner_key, kind="read")
        self.get_or_create_session(db, session_id, owner_key)
        rows = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id, ChatMessage.owner_key == owner_key)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .limit(max(1, min(limit, 500)))
        ).all()
        return [
            {
                "id": row.id,
                "role": row.role,
                "content": row.content,
                "meta": self._decode_meta(row.meta),
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]

    def create_export_token(self, *, session_id: str, owner_key: str) -> str:
        token = secrets.token_urlsafe(24)
        expires_at = time.time() + max(60, self.settings.memory_export_token_ttl_sec)
        _export_tokens[(session_id, owner_key)] = (token, expires_at)
        return token

    def validate_export_token(self, *, session_id: str, owner_key: str, token: str) -> bool:
        stored = _export_tokens.get((session_id, owner_key))
        if not stored:
            return False
        expected, expires_at = stored
        if time.time() > expires_at:
            _export_tokens.pop((session_id, owner_key), None)
            return False
        ok = secrets.compare_digest(expected, token)
        if ok:
            _export_tokens.pop((session_id, owner_key), None)
        return ok

    def _trim_session(self, db: Session, *, session_id: str, owner_key: str) -> None:
        max_messages = max(20, self.settings.memory_session_max_messages)
        ids = list(
            db.scalars(
                select(ChatMessage.id)
                .where(ChatMessage.session_id == session_id, ChatMessage.owner_key == owner_key, ChatMessage.role != "system_summary")
                .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            ).all()
        )
        if len(ids) <= max_messages:
            return
        to_delete = ids[: len(ids) - max_messages]
        db.execute(delete(ChatMessage).where(ChatMessage.id.in_(to_delete)))
        db.commit()

    def _enforce_retention(self, db: Session) -> None:
        days = max(1, self.settings.memory_retention_days)
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        db.execute(delete(ChatMessage).where(ChatMessage.created_at < cutoff))
        db.commit()

    def _refresh_summary_if_needed(self, db: Session, *, session_id: str, owner_key: str) -> None:
        count = db.scalar(
            select(func.count(ChatMessage.id)).where(
                ChatMessage.session_id == session_id,
                ChatMessage.owner_key == owner_key,
                ChatMessage.role != "system_summary",
            )
        )
        if int(count or 0) < max(2, self.settings.memory_summarize_after_messages):
            return
        rows = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id, ChatMessage.owner_key == owner_key, ChatMessage.role != "system_summary")
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .limit(16)
        ).all()
        if not rows:
            return
        chunks = [f"{row.role}: {' '.join(row.content.split())}" for row in rows]
        summary = " | ".join(chunks)
        summary = summary[: max(200, self.settings.memory_summary_max_chars)]
        session = db.get(ChatSession, session_id)
        if session is None:
            return
        session.summary = summary
        session.summary_updated_at = datetime.now(timezone.utc)
        db.commit()

    @staticmethod
    def _decode_meta(raw: str) -> dict[str, Any]:
        try:
            parsed = json.loads(raw or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {t.lower() for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]{3,}", text or "")}
