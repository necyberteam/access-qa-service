"""Sync Q&A pairs from Argilla to the vector store.

Argilla is used for human review and approval of Q&A pairs.
This module syncs approved pairs to pgvector for RAG retrieval.
"""

import logging
import re
from datetime import datetime
from typing import Any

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

# Pattern to extract citations from answers
CITATION_PATTERN = re.compile(r"<<SRC:([^:>]+):([^>]+)>>")


def extract_citations(text: str) -> list[tuple[str, str]]:
    """Extract (domain, entity_id) tuples from citation markers."""
    return CITATION_PATTERN.findall(text)


async def sync_from_argilla(
    vectorstore: QAVectorStore,
    citation_registry: CitationRegistry,
    argilla_url: str | None = None,
    argilla_api_key: str | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Sync approved Q&A pairs from Argilla to pgvector.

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
    dataset = dataset_name or settings.argilla_dataset

    if not url or not api_key:
        raise ValueError("Argilla URL and API key are required")

    logger.info(f"Connecting to Argilla at {url}...")

    # Initialize Argilla client
    rg.init(api_url=url, api_key=api_key)

    logger.info(f"Fetching dataset: {dataset}")

    try:
        # Load the dataset
        ds = rg.load(dataset)
    except Exception as e:
        logger.error(f"Failed to load Argilla dataset: {e}")
        raise

    # Filter for approved records
    # Note: The exact filter depends on your Argilla schema
    # Common patterns:
    # - status == "approved" or "validated"
    # - annotation field with "approved" label
    # - suggestion.score > threshold

    qa_pairs: list[QAPair] = []
    citations_to_load: list[dict[str, str]] = []
    errors: list[str] = []

    for record in ds:
        try:
            # Extract Q&A from record
            # Adjust field names based on your Argilla dataset schema
            question = None
            answer = None
            domain = None
            entity_id = None
            argilla_id = str(record.id) if hasattr(record, "id") else None

            # Try common field patterns
            if hasattr(record, "inputs"):
                question = record.inputs.get("question") or record.inputs.get("text")
            if hasattr(record, "responses"):
                # Get the first response (or approved response)
                for response in record.responses:
                    if hasattr(response, "values"):
                        answer = response.values.get("answer") or response.values.get("response")
                        break

            # Alternative: fields directly on record
            if not question and hasattr(record, "question"):
                question = record.question
            if not answer and hasattr(record, "answer"):
                answer = record.answer

            # Extract metadata
            if hasattr(record, "metadata"):
                metadata = record.metadata or {}
                domain = metadata.get("domain", "unknown")
                entity_id = metadata.get("entity_id", "unknown")

            if not question or not answer:
                errors.append(f"Record {argilla_id}: Missing question or answer")
                continue

            # Extract citations from answer
            citations = extract_citations(answer)
            if not citations:
                # Use metadata-derived citation if no inline citations
                if domain and entity_id:
                    citations = [(domain, entity_id)]

            # Use first citation for domain/entity_id if not in metadata
            if citations and (not domain or domain == "unknown"):
                domain, entity_id = citations[0]

            # Create QA pair
            qa_pair = QAPair(
                question=question,
                answer=answer,
                domain=domain or "unknown",
                entity_id=entity_id or "unknown",
                metadata={"source": "argilla", "synced_at": datetime.utcnow().isoformat()},
                argilla_id=argilla_id,
            )
            qa_pairs.append(qa_pair)

            # Collect citations for registry
            for d, e in citations:
                citations_to_load.append({"domain": d, "entity_id": e})

        except Exception as e:
            errors.append(f"Record processing error: {e}")

    logger.info(f"Found {len(qa_pairs)} Q&A pairs to sync")

    # Bulk load Q&A pairs to vectorstore
    loaded, skipped, load_errors = await vectorstore.bulk_load(qa_pairs)
    errors.extend(load_errors)

    # Rebuild HNSW index after bulk load
    await vectorstore.ensure_hnsw_index()

    # Load citations to registry
    unique_citations = list({(c["domain"], c["entity_id"]): c for c in citations_to_load}.values())
    citation_count = await citation_registry.bulk_load(unique_citations, clear_existing=True)

    return {
        "synced": loaded,
        "skipped": skipped,
        "citations_loaded": citation_count,
        "errors": errors,
        "last_sync": datetime.utcnow().isoformat(),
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
    unique_citations = list({(c["domain"], c["entity_id"]): c for c in citations_to_load}.values())
    citation_count = await citation_registry.bulk_load(unique_citations, clear_existing=True)

    return {
        "synced": loaded,
        "skipped": skipped,
        "citations_loaded": citation_count,
        "errors": errors,
        "source": file_path,
    }
