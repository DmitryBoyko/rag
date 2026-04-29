from sqlalchemy.orm import Session

from app.models import Document


class DocumentStore:
    def __init__(self, db: Session) -> None:
        self.db = db

    def list_documents(self) -> list[dict[str, object]]:
        rows = self.db.query(Document).order_by(Document.uploaded_at.desc()).all()
        return [
            {
                "id": doc.id,
                "original_filename": doc.original_filename,
                "storage_key": doc.storage_key,
                "content_type": doc.content_type,
                "size_bytes": doc.size_bytes,
                "checksum_sha256": doc.checksum_sha256,
                "status": doc.status,
                "uploaded_at": doc.uploaded_at.isoformat() if doc.uploaded_at else None,
            }
            for doc in rows
        ]

    def save_document(
        self,
        document_id: str,
        original_filename: str,
        storage_key: str,
        content_type: str,
        size_bytes: int,
        checksum_sha256: str,
    ) -> dict[str, object]:
        entity = Document(
            id=document_id,
            original_filename=original_filename,
            storage_key=storage_key,
            content_type=content_type,
            size_bytes=size_bytes,
            checksum_sha256=checksum_sha256,
            status="indexed",
        )
        self.db.add(entity)
        self.db.commit()
        self.db.refresh(entity)
        return {
            "id": entity.id,
            "original_filename": entity.original_filename,
            "storage_key": entity.storage_key,
            "content_type": entity.content_type,
            "size_bytes": entity.size_bytes,
            "checksum_sha256": entity.checksum_sha256,
            "status": entity.status,
            "uploaded_at": entity.uploaded_at.isoformat() if entity.uploaded_at else None,
        }
