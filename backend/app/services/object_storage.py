import hashlib
from pathlib import Path

import boto3
from botocore.client import Config

from app.core.config import Settings


class ObjectStorage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._s3 = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            region_name=settings.s3_region,
            aws_access_key_id=settings.s3_access_key_id,
            aws_secret_access_key=settings.s3_secret_access_key,
            config=Config(signature_version="s3v4"),
        )

    def ensure_bucket(self) -> None:
        buckets = self._s3.list_buckets().get("Buckets", [])
        names = {bucket["Name"] for bucket in buckets}
        if self.settings.s3_bucket_name not in names:
            self._s3.create_bucket(Bucket=self.settings.s3_bucket_name)

    def put_document(self, storage_key: str, content: bytes, content_type: str) -> tuple[str, int]:
        checksum = hashlib.sha256(content).hexdigest()
        self._s3.put_object(
            Bucket=self.settings.s3_bucket_name,
            Key=storage_key,
            Body=content,
            ContentType=content_type,
        )
        return checksum, len(content)

    def put_document_local_fallback(self, storage_key: str, content: bytes) -> tuple[str, int]:
        target = Path(self.settings.uploads_dir) / storage_key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        checksum = hashlib.sha256(content).hexdigest()
        return checksum, len(content)

    def get_document(self, storage_key: str) -> bytes:
        if self.settings.storage_mode == "s3":
            response = self._s3.get_object(Bucket=self.settings.s3_bucket_name, Key=storage_key)
            return response["Body"].read()

        target = Path(self.settings.uploads_dir) / storage_key
        return target.read_bytes()
