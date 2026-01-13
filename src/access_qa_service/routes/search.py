"""Search routes for Q&A retrieval."""

import logging
import time

from fastapi import APIRouter, HTTPException

from ..models import SearchByDomainRequest, SearchRequest, SearchResponse
from ..vectorstore import get_vectorstore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def search(request: SearchRequest) -> SearchResponse:
    """Semantic search for matching Q&A pairs.

    Returns the top matching Q&A pairs sorted by similarity score.
    Results are cached for repeated queries.
    """
    start = time.time()
    vectorstore = get_vectorstore()

    try:
        matches = await vectorstore.search(
            query=request.query,
            limit=request.limit,
            threshold=request.threshold,
        )
    except RuntimeError as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=503, detail="Service not initialized")

    elapsed = (time.time() - start) * 1000
    logger.info(f"Search completed in {elapsed:.1f}ms, {len(matches)} matches")

    # Check if this was a cache hit (rough heuristic: < 5ms)
    cached = elapsed < 5

    return SearchResponse(
        matches=matches,
        query=request.query,
        cached=cached,
    )


@router.post("/by-domain", response_model=SearchResponse)
async def search_by_domain(request: SearchByDomainRequest) -> SearchResponse:
    """Semantic search filtered by domain.

    Useful when you know the type of resource the user is asking about.
    """
    start = time.time()
    vectorstore = get_vectorstore()

    try:
        matches = await vectorstore.search_by_domain(
            query=request.query,
            domain=request.domain,
            limit=request.limit,
            threshold=request.threshold,
        )
    except RuntimeError as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=503, detail="Service not initialized")

    elapsed = (time.time() - start) * 1000
    logger.info(f"Domain search completed in {elapsed:.1f}ms, {len(matches)} matches")

    return SearchResponse(
        matches=matches,
        query=request.query,
        cached=False,  # Domain searches are not cached
    )
