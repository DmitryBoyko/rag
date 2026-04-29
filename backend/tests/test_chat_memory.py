from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import Base
from app.services.chat_memory import ChatMemoryService


def _memory_service() -> ChatMemoryService:
    return ChatMemoryService(settings=get_settings())


def _session():
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    Base.metadata.create_all(bind=engine)
    return Session(engine)


def test_append_and_get_history_order_and_limit() -> None:
    service = _memory_service()
    owner = service.hash_owner("dev-key")
    session_id = service.normalize_session_id("abcABC0123456789")
    with _session() as db:
        service.append_message(db, session_id=session_id, owner_key=owner, role="user", content="q1")
        service.append_message(db, session_id=session_id, owner_key=owner, role="assistant", content="a1")
        service.append_message(db, session_id=session_id, owner_key=owner, role="user", content="q2")

        payload = service.get_history(
            db,
            session_id=session_id,
            owner_key=owner,
            question="q2",
            answer_style="detailed",
        )
        assert payload.messages[-1]["content"] == "q2"
        assert payload.turn_count == 3


def test_forget_last_turn_deletes_two_messages() -> None:
    service = _memory_service()
    owner = service.hash_owner("dev-key")
    session_id = service.normalize_session_id("abcABC0123456790")
    with _session() as db:
        service.append_message(db, session_id=session_id, owner_key=owner, role="user", content="q1")
        service.append_message(db, session_id=session_id, owner_key=owner, role="assistant", content="a1")
        deleted = service.forget_last_turn(db, session_id=session_id, owner_key=owner)
        assert deleted == 2


def test_redacts_tokens_before_persist() -> None:
    service = _memory_service()
    owner = service.hash_owner("dev-key")
    session_id = service.normalize_session_id("abcABC0123456791")
    with _session() as db:
        service.append_message(
            db,
            session_id=session_id,
            owner_key=owner,
            role="user",
            content="my key is sk-1234567890ABCDEF",
        )
        payload = service.get_history(
            db,
            session_id=session_id,
            owner_key=owner,
            question="key",
            answer_style="detailed",
        )
        assert "[REDACTED_TOKEN]" in payload.messages[0]["content"]
