"""Admin routes for bulk operations and sync."""

import logging
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, UploadFile

from ..argilla_sync import sync_from_argilla, sync_from_jsonl
from ..citation_registry import get_citation_registry
from ..config import settings
from ..models import BulkLoadRequest, BulkLoadResponse, StatsResponse, SyncResponse
from ..vectorstore import get_vectorstore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin", tags=["admin"])

# Track last sync time
_last_sync: datetime | None = None


def verify_admin_token(authorization: Annotated[str | None, Header()] = None) -> None:
    """Verify the admin token for protected endpoints."""
    if not settings.admin_token:
        # No token configured, allow access (for development)
        return

    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header required")

    # Expect "Bearer <token>" format
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="Invalid authorization format")

    if parts[1] != settings.admin_token:
        raise HTTPException(status_code=403, detail="Invalid admin token")


@router.post("/sync", response_model=SyncResponse, dependencies=[Depends(verify_admin_token)])
async def trigger_sync() -> SyncResponse:
    """Trigger sync from Argilla to refresh Q&A pairs.

    This will:
    1. Fetch approved Q&A pairs from Argilla
    2. Load them into the vector store
    3. Rebuild the HNSW index
    4. Update the citation registry
    """
    global _last_sync

    vectorstore = get_vectorstore()
    citation_registry = get_citation_registry()

    try:
        result = await sync_from_argilla(vectorstore, citation_registry)
        _last_sync = datetime.now(timezone.utc)

        return SyncResponse(
            synced=result["synced"],
            skipped=result["skipped"],
            citations_loaded=result.get("citations_loaded", 0),
            errors=result["errors"],
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Sync failed: {e}")
        raise HTTPException(status_code=500, detail=f"Sync failed: {e}")


@router.post(
    "/bulk-load", response_model=BulkLoadResponse, dependencies=[Depends(verify_admin_token)]
)
async def bulk_load(request: BulkLoadRequest) -> BulkLoadResponse:
    """Bulk load Q&A pairs directly (for testing/migration).

    For production use, prefer syncing from Argilla.
    """
    vectorstore = get_vectorstore()
    citation_registry = get_citation_registry()

    try:
        loaded, skipped, errors = await vectorstore.bulk_load(request.qa_pairs)

        # Also load citations
        citations = []
        for qa_pair in request.qa_pairs:
            citations.append({"domain": qa_pair.domain, "entity_id": qa_pair.entity_id})
        await citation_registry.bulk_load(citations, clear_existing=False)

        # Rebuild index
        await vectorstore.ensure_hnsw_index()

        return BulkLoadResponse(loaded=loaded, skipped=skipped, errors=errors)
    except Exception as e:
        logger.error(f"Bulk load failed: {e}")
        raise HTTPException(status_code=500, detail=f"Bulk load failed: {e}")


@router.post(
    "/load-jsonl", response_model=BulkLoadResponse, dependencies=[Depends(verify_admin_token)]
)
async def load_jsonl(file: UploadFile) -> BulkLoadResponse:
    """Load Q&A pairs from an uploaded JSONL file."""
    import tempfile

    vectorstore = get_vectorstore()
    citation_registry = get_citation_registry()

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".jsonl", delete=False) as f:
        content = await file.read()
        f.write(content)
        temp_path = f.name

    try:
        result = await sync_from_jsonl(vectorstore, citation_registry, temp_path)
        return BulkLoadResponse(
            loaded=result["synced"],
            skipped=result["skipped"],
            errors=result["errors"],
        )
    except Exception as e:
        logger.error(f"JSONL load failed: {e}")
        raise HTTPException(status_code=500, detail=f"JSONL load failed: {e}")
    finally:
        import os

        os.unlink(temp_path)


@router.get("/stats", response_model=StatsResponse)
async def get_stats() -> StatsResponse:
    """Get service statistics and health info."""
    vectorstore = get_vectorstore()
    citation_registry = get_citation_registry()

    try:
        vs_stats = await vectorstore.get_stats()
        cr_stats = await citation_registry.get_stats()
    except RuntimeError as e:
        logger.error(f"Stats error: {e}")
        raise HTTPException(status_code=503, detail="Service not initialized")

    return StatsResponse(
        total_qa_pairs=vs_stats["total_qa_pairs"],
        domains=vs_stats["domains"],
        cache_size=vs_stats["cache_size"],
        cache_hit_rate=vs_stats["cache_hit_rate"],
        last_sync=_last_sync,
        embedding_model=vs_stats["embedding_model"],
    )


@router.post("/reset", dependencies=[Depends(verify_admin_token)])
async def reset_store() -> dict:
    """Delete all Q&A pairs and rebuild the HNSW index.

    Use this before a clean bake-off run to ensure no stale data.
    """
    vectorstore = get_vectorstore()
    citation_registry = get_citation_registry()

    count = await vectorstore.truncate_all()
    await vectorstore.ensure_hnsw_index()
    await citation_registry.bulk_load([], clear_existing=True)

    return {"deleted": count, "status": "reset complete"}


@router.post("/clear-cache", dependencies=[Depends(verify_admin_token)])
async def clear_cache() -> dict:
    """Clear the query cache."""
    vectorstore = get_vectorstore()
    cleared = vectorstore.clear_cache()
    return {"cleared": cleared}
