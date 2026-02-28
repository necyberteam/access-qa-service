"""Sync Q&A pairs from Argilla to the vector store.

Reads all records from the live qa-review dataset (managed by
access-qa-extraction's entity-replace pattern) and loads them into pgvector.
Records in the archive dataset (qa-review-archive-superseded) are never read.

If a reviewer has edited a record's question or answer, the edited version
is preferred over the original.
"""

import logging
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

from .citation_registry import CitationRegistry
from .config import settings
from .models import QAPair
from .vectorstore import QAVectorStore

# Argilla is optional - only import when needed
try:
    import argilla as rg

    ARGILLA_AVAILABLE = True
except ImportError:
    rg = None
    ARGILLA_AVAILABLE = False

logger = logging.getLogger(__name__)

# Pattern to extract citations from answers: <<SRC:domain:entity_id>>
CITATION_PATTERN = re.compile(r"<<SRC:([^:>]+):([^>]+)>>")

# Must match access-qa-extraction's ArgillaClient constants
WORKSPACE_NAME = "default"


def extract_citations(text: str) -> list[tuple[str, str]]:
    """Extract (domain, entity_id) tuples from citation markers."""
    return CITATION_PATTERN.findall(text)


def parse_source_ref(source_ref: str) -> tuple[str, str] | None:
    """Parse a source_ref like 'mcp://compute-resources/resources/delta' into (domain, entity_id).

    Returns None if the source_ref can't be parsed.
    """
    if not source_ref or not source_ref.startswith("mcp://"):
        return None
    try:
        parsed = urlparse(source_ref)
        domain = parsed.hostname  # e.g., "compute-resources"
        path_parts = [p for p in parsed.path.split("/") if p]
        entity_id = path_parts[-1] if path_parts else None
        if domain and entity_id:
            return (domain, entity_id)
    except Exception:
        pass
    return None


def _get_edited_values(record) -> tuple[str | None, str | None]:
    """Extract edited question/answer from reviewer responses, if any.

    Returns (edited_question, edited_answer) — either may be None.
    """
    if not hasattr(record, "responses") or not record.responses:
        return None, None

    edited_question = None
    edited_answer = None

    for response in record.responses:
        if not hasattr(response, "status") or response.status != "submitted":
            continue
        values = getattr(response, "values", None) or {}

        for field_name, target in [("edited_question", "question"), ("edited_answer", "answer")]:
            val = values.get(field_name)
            if val is None:
                continue
            # Handle both {value: "text"} and plain "text" response formats
            if isinstance(val, dict):
                val = val.get("value")
            if val and isinstance(val, str) and val.strip():
                if target == "question":
                    edited_question = val.strip()
                else:
                    edited_answer = val.strip()

    return edited_question, edited_answer


async def sync_from_argilla(
    vectorstore: QAVectorStore,
    citation_registry: CitationRegistry,
    argilla_url: str | None = None,
    argilla_api_key: str | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Sync Q&A pairs from the Argilla live dataset to pgvector.

    Reads all records from the qa-review dataset. The archive dataset
    (qa-review-archive-superseded) is never touched — it holds superseded
    records that were replaced by entity-replace extraction runs.

    Domain and entity_id are extracted from citation markers in the answer
    text (<<SRC:domain:entity_id>>). Falls back to parsing source_ref
    metadata if no citations are present.

    Args:
        vectorstore: QAVectorStore instance
        citation_registry: CitationRegistry instance
        argilla_url: Argilla server URL (uses settings if None)
        argilla_api_key: Argilla API key (uses settings if None)
        dataset_name: Argilla dataset name (uses settings if None)

    Returns:
        Dict with sync statistics
    """
    if not ARGILLA_AVAILABLE:
        raise ValueError("Argilla is not installed. Install with: pip install argilla")

    url = argilla_url or settings.argilla_url
    api_key = argilla_api_key or settings.argilla_api_key
    ds_name = dataset_name or settings.argilla_dataset

    if not url or not api_key:
        raise ValueError("Argilla URL and API key are required")

    logger.info("Connecting to Argilla at %s...", url)

    # Argilla v2 client
    client = rg.Argilla(api_url=url, api_key=api_key)

    logger.info("Fetching dataset '%s' (workspace: %s)", ds_name, WORKSPACE_NAME)

    try:
        dataset = client.datasets(name=ds_name, workspace=WORKSPACE_NAME)
        if dataset is None:
            raise ValueError(f"Dataset '{ds_name}' not found in workspace '{WORKSPACE_NAME}'")
    except Exception as e:
        logger.error("Failed to load Argilla dataset: %s", e)
        raise

    qa_pairs: list[QAPair] = []
    citations_to_load: list[dict[str, str]] = []
    errors: list[str] = []
    skipped = 0

    for record in dataset.records(with_responses=True):
        try:
            record_id = str(record.id) if hasattr(record, "id") else "unknown"

            # Read fields from the record (Argilla v2 stores data in record.fields)
            fields = record.fields or {}
            question = fields.get("question")
            answer = fields.get("answer")

            if not question or not answer:
                errors.append(f"Record {record_id}: Missing question or answer")
                skipped += 1
                continue

            # Prefer edited versions if a reviewer made changes
            edited_q, edited_a = _get_edited_values(record)
            if edited_q:
                question = edited_q
            if edited_a:
                answer = edited_a

            # Extract domain and entity_id from citation markers in the answer
            citations = extract_citations(answer)
            domain = None
            entity_id = None

            if citations:
                domain, entity_id = citations[0]
            else:
                # Fall back to parsing source_ref from metadata
                metadata = record.metadata or {}
                source_ref = metadata.get("source_ref", "")
                parsed = parse_source_ref(source_ref)
                if parsed:
                    domain, entity_id = parsed
                else:
                    # Last resort: use metadata domain directly
                    domain = metadata.get("domain", "unknown")
                    entity_id = source_ref or "unknown"

            # Build metadata dict for the QA service
            record_metadata = record.metadata or {}
            qa_metadata = {
                "source": "argilla",
                "synced_at": datetime.now(timezone.utc).isoformat(),
                "source_ref": record_metadata.get("source_ref", ""),
                "source_type": record_metadata.get("source_type", ""),
                "extraction_domain": record_metadata.get("domain", ""),
            }

            # Include judge scores if available
            for score_field in (
                "faithfulness_score",
                "relevance_score",
                "completeness_score",
                "confidence_score",
            ):
                if score_field in record_metadata:
                    qa_metadata[score_field] = record_metadata[score_field]

            qa_pair = QAPair(
                question=question,
                answer=answer,
                domain=domain or "unknown",
                entity_id=entity_id or "unknown",
                metadata=qa_metadata,
                argilla_id=record_id,
            )
            qa_pairs.append(qa_pair)

            # Collect all citations for the registry
            for d, e in citations:
                citations_to_load.append({"domain": d, "entity_id": e})

        except Exception as e:
            errors.append(f"Record processing error: {e}")

    logger.info("Found %d Q&A pairs to sync (%d skipped)", len(qa_pairs), skipped)

    # Bulk load Q&A pairs to vectorstore
    loaded, load_skipped, load_errors = await vectorstore.bulk_load(qa_pairs)
    skipped += load_skipped
    errors.extend(load_errors)

    # Rebuild HNSW index after bulk load
    await vectorstore.ensure_hnsw_index()

    # Load citations to registry
    unique_citations = list(
        {(c["domain"], c["entity_id"]): c for c in citations_to_load}.values()
    )
    citation_count = await citation_registry.bulk_load(unique_citations, clear_existing=True)

    logger.info(
        "Sync complete: %d loaded, %d citations, %d errors", loaded, citation_count, len(errors)
    )

    return {
        "synced": loaded,
        "skipped": skipped,
        "citations_loaded": citation_count,
        "errors": errors,
        "last_sync": datetime.now(timezone.utc).isoformat(),
    }


async def sync_from_jsonl(
    vectorstore: QAVectorStore,
    citation_registry: CitationRegistry,
    file_path: str,
) -> dict[str, Any]:
    """Sync Q&A pairs from a JSONL file (fallback/testing).

    Each line should be a JSON object with:
    - question: str
    - answer: str
    - domain: str (optional, extracted from answer)
    - entity_id: str (optional, extracted from answer)

    Args:
        vectorstore: QAVectorStore instance
        citation_registry: CitationRegistry instance
        file_path: Path to JSONL file

    Returns:
        Dict with sync statistics
    """
    import json

    qa_pairs: list[QAPair] = []
    citations_to_load: list[dict[str, str]] = []
    errors: list[str] = []

    with open(file_path) as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                question = data.get("question")
                answer = data.get("answer")

                if not question or not answer:
                    errors.append(f"Line {line_num}: Missing question or answer")
                    continue

                # Extract or use provided domain/entity_id
                citations = extract_citations(answer)
                domain = data.get("domain")
                entity_id = data.get("entity_id")

                if citations and not domain:
                    domain, entity_id = citations[0]

                qa_pair = QAPair(
                    question=question,
                    answer=answer,
                    domain=domain or "unknown",
                    entity_id=entity_id or "unknown",
                    metadata=data.get("metadata", {}),
                )
                qa_pairs.append(qa_pair)

                for d, e in citations:
                    citations_to_load.append({"domain": d, "entity_id": e})

            except json.JSONDecodeError as e:
                errors.append(f"Line {line_num}: Invalid JSON - {e}")
            except Exception as e:
                errors.append(f"Line {line_num}: {e}")

    logger.info(f"Parsed {len(qa_pairs)} Q&A pairs from {file_path}")

    # Bulk load
    loaded, skipped, load_errors = await vectorstore.bulk_load(qa_pairs)
    errors.extend(load_errors)

    # Rebuild HNSW index
    await vectorstore.ensure_hnsw_index()

    # Load citations
    unique_citations = list(
        {(c["domain"], c["entity_id"]): c for c in citations_to_load}.values()
    )
    citation_count = await citation_registry.bulk_load(unique_citations, clear_existing=True)

    return {
        "synced": loaded,
        "skipped": skipped,
        "citations_loaded": citation_count,
        "errors": errors,
        "source": file_path,
    }
