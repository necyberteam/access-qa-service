"""Pydantic models for the Q&A service."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class QAMatch(BaseModel):
    """A matched Q&A pair from semantic search."""

    id: UUID
    question: str
    answer: str
    domain: str
    entity_id: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    metadata: dict = Field(default_factory=dict)


class SearchRequest(BaseModel):
    """Request body for semantic search."""

    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=3, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class SearchByDomainRequest(BaseModel):
    """Request body for domain-filtered search."""

    query: str = Field(min_length=1, max_length=2000)
    domain: str = Field(min_length=1, max_length=100)
    limit: int = Field(default=3, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class SearchResponse(BaseModel):
    """Response body for search endpoints."""

    matches: list[QAMatch]
    query: str
    cached: bool = False


class CitationValidateRequest(BaseModel):
    """Request body for citation validation."""

    citations: list[tuple[str, str]]  # [(domain, entity_id), ...]


class CitationValidateResponse(BaseModel):
    """Response body for citation validation."""

    all_valid: bool
    invalid: list[str]


class QAPair(BaseModel):
    """A Q&A pair for bulk loading."""

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    domain: str = Field(min_length=1, max_length=100)
    entity_id: str = Field(min_length=1, max_length=255)
    metadata: dict = Field(default_factory=dict)
    argilla_id: str | None = None


class BulkLoadRequest(BaseModel):
    """Request body for bulk loading Q&A pairs."""

    qa_pairs: list[QAPair]


class BulkLoadResponse(BaseModel):
    """Response body for bulk loading."""

    loaded: int
    skipped: int
    errors: list[str]


class SyncResponse(BaseModel):
    """Response body for Argilla sync."""

    synced: int
    skipped: int
    citations_loaded: int
    errors: list[str]


class StatsResponse(BaseModel):
    """Response body for stats endpoint."""

    total_qa_pairs: int
    domains: dict[str, int]
    cache_size: int
    cache_hit_rate: float
    last_sync: datetime | None
    embedding_model: str
