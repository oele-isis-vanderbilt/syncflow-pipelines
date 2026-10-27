"""Write session metrics to S3 (or a local file)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import S3Config

logger = logging.getLogger(__name__)

METRICS_FILENAME = "pipeline.json"


def _clean(part: str | None, fallback: str) -> str:
    """Make one path component safe: no slashes, control chars or leading dots."""
    text = re.sub(r"[/\\\x00-\x1f]+", "_", (part or "").strip()).lstrip(".")
    return text or fallback


def build_metrics_key(
    project_name: str | None, project_id: str | None, session_name: str | None
) -> str:
    """Object key: ``<PROJECT_NAME>-<PROJECT_ID>/<SESSION_NAME>/pipeline-metrics/pipeline.json``."""
    project = f"{_clean(project_name, 'project')}-{_clean(project_id, 'unknown')}"
    return f"{project}/{_clean(session_name, 'session')}/pipeline-metrics/{METRICS_FILENAME}"


def local_metrics_key(room_name: str | None) -> str:
    """Local path for explicit mode: ``<ROOM>/pipeline-metrics/pipeline.json``."""
    return f"{_clean(room_name, 'room')}/pipeline-metrics/{METRICS_FILENAME}"


def dumps(doc: dict[str, Any]) -> bytes:
    return json.dumps(doc, indent=2, default=str).encode("utf-8")


async def upload_metrics(
    doc: dict[str, Any], s3: S3Config, key: str, *, session: Any = None
) -> None:
    """Upload the metrics document to ``s3.bucket/key``.

    Args:
        session: aiobotocore session (injected in tests).
    """
    from botocore.config import Config

    if session is None:
        from aiobotocore.session import get_session

        session = get_session()

    config = Config(
        connect_timeout=10,
        read_timeout=30,
        retries={"max_attempts": 3, "mode": "standard"},
        s3={"addressing_style": "path"} if s3.endpoint else {},
    )
    async with session.create_client(
        "s3",
        region_name=s3.region,
        endpoint_url=s3.endpoint,
        aws_access_key_id=s3.access_key,
        aws_secret_access_key=s3.secret_key,
        config=config,
    ) as client:
        await client.put_object(
            Bucket=s3.bucket,
            Key=key,
            Body=dumps(doc),
            ContentType="application/json",
        )
    logger.info("Uploaded pipeline metrics to s3://%s/%s", s3.bucket, key)


def write_local(doc: dict[str, Any], directory: str | Path, relative_key: str) -> Path:
    """Write the metrics document under ``directory/relative_key``."""
    path = Path(directory) / relative_key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(doc))
    logger.info("Wrote pipeline metrics to %s", path)
    return path
