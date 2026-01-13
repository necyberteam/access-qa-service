"""Redis-backed citation validation registry.

Validates citation markers like <<SRC:domain:entity_id>> against
known valid citations from Argilla-approved Q&A pairs.
"""

import logging
from typing import Any

import redis.asyncio as redis

from .config import settings

logger = logging.getLogger(__name__)


class CitationRegistry:
    """Redis-backed citation validation."""

    def __init__(self) -> None:
        self._client: redis.Redis | None = None
        self._key_prefix = "citation:"

    async def connect(self, redis_url: str | None = None) -> None:
        """Connect to Redis."""
        url = redis_url or settings.redis_url
        logger.info("Connecting to Redis...")
        self._client = redis.from_url(url, decode_responses=True)
        # Test connection
        await self._client.ping()
        logger.info("Connected to Redis successfully")

    def _make_key(self, domain: str, entity_id: str) -> str:
        """Create a Redis key for a citation."""
        return f"{self._key_prefix}{domain}:{entity_id}"

    async def is_valid(self, domain: str, entity_id: str) -> bool:
        """Check if a single citation is valid."""
        if not self._client:
            raise RuntimeError("Not connected to Redis")

        key = self._make_key(domain, entity_id)
        return await self._client.exists(key) > 0

    async def validate_all(
        self,
        citations: list[tuple[str, str]],
    ) -> tuple[bool, list[str]]:
        """Validate multiple citations at once.

        Args:
            citations: List of (domain, entity_id) tuples

        Returns:
            Tuple of (all_valid, list_of_invalid_citations)
        """
        if not self._client:
            raise RuntimeError("Not connected to Redis")

        if not citations:
            return True, []

        # Use pipeline for efficiency
        pipe = self._client.pipeline()
        for domain, entity_id in citations:
            pipe.exists(self._make_key(domain, entity_id))

        results = await pipe.execute()

        invalid: list[str] = []
        for (domain, entity_id), exists in zip(citations, results):
            if not exists:
                invalid.append(f"<<SRC:{domain}:{entity_id}>>")

        return len(invalid) == 0, invalid

    async def add(self, domain: str, entity_id: str, metadata: dict | None = None) -> None:
        """Add a valid citation to the registry."""
        if not self._client:
            raise RuntimeError("Not connected to Redis")

        key = self._make_key(domain, entity_id)
        # Store with optional metadata (as JSON string)
        value = "1" if not metadata else str(metadata)
        await self._client.set(key, value)

    async def bulk_load(
        self,
        citations: list[dict[str, Any]],
        clear_existing: bool = False,
    ) -> int:
        """Bulk load citations into the registry.

        Args:
            citations: List of dicts with 'domain' and 'entity_id' keys
            clear_existing: If True, clear all existing citations first

        Returns:
            Number of citations loaded
        """
        if not self._client:
            raise RuntimeError("Not connected to Redis")

        if clear_existing:
            # Delete all citation keys
            cursor = 0
            deleted = 0
            while True:
                cursor, keys = await self._client.scan(
                    cursor,
                    match=f"{self._key_prefix}*",
                    count=1000,
                )
                if keys:
                    await self._client.delete(*keys)
                    deleted += len(keys)
                if cursor == 0:
                    break
            logger.info(f"Cleared {deleted} existing citations")

        # Load new citations using pipeline
        pipe = self._client.pipeline()
        for citation in citations:
            key = self._make_key(citation["domain"], citation["entity_id"])
            pipe.set(key, "1")

        await pipe.execute()
        logger.info(f"Loaded {len(citations)} citations into registry")
        return len(citations)

    async def remove(self, domain: str, entity_id: str) -> bool:
        """Remove a citation from the registry."""
        if not self._client:
            raise RuntimeError("Not connected to Redis")

        key = self._make_key(domain, entity_id)
        deleted = await self._client.delete(key)
        return deleted > 0

    async def get_stats(self) -> dict[str, Any]:
        """Get statistics about the citation registry."""
        if not self._client:
            raise RuntimeError("Not connected to Redis")

        # Count citation keys
        cursor = 0
        count = 0
        domains: dict[str, int] = {}

        while True:
            cursor, keys = await self._client.scan(
                cursor,
                match=f"{self._key_prefix}*",
                count=1000,
            )
            for key in keys:
                count += 1
                # Extract domain from key
                parts = key.replace(self._key_prefix, "").split(":", 1)
                if parts:
                    domain = parts[0]
                    domains[domain] = domains.get(domain, 0) + 1

            if cursor == 0:
                break

        return {
            "total_citations": count,
            "domains": domains,
        }

    async def close(self) -> None:
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            self._client = None


# Singleton instance
_registry: CitationRegistry | None = None


def get_citation_registry() -> CitationRegistry:
    """Get the singleton citation registry instance."""
    global _registry
    if _registry is None:
        _registry = CitationRegistry()
    return _registry
