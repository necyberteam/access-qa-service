"""Citation validation routes."""

import logging

from fastapi import APIRouter, HTTPException

from ..citation_registry import get_citation_registry
from ..models import CitationValidateRequest, CitationValidateResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/citations", tags=["citations"])


@router.post("/validate", response_model=CitationValidateResponse)
async def validate_citations(request: CitationValidateRequest) -> CitationValidateResponse:
    """Validate a list of citations against the registry.

    Citations are (domain, entity_id) tuples that correspond to
    <<SRC:domain:entity_id>> markers in answers.

    Returns whether all citations are valid and lists any invalid ones.
    """
    registry = get_citation_registry()

    try:
        all_valid, invalid = await registry.validate_all(request.citations)
    except RuntimeError as e:
        logger.error(f"Citation validation error: {e}")
        raise HTTPException(status_code=503, detail="Service not initialized")

    return CitationValidateResponse(all_valid=all_valid, invalid=invalid)
