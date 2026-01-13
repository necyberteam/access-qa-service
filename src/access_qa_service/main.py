"""FastAPI application for access-qa-service."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .citation_registry import get_citation_registry
from .config import settings
from .routes import admin_router, citations_router, search_router
from .vectorstore import get_vectorstore

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup and shutdown."""
    # Startup
    logger.info("Starting access-qa-service...")

    # Initialize vectorstore (pre-loads embedding model)
    vectorstore = get_vectorstore()
    await vectorstore.connect()
    logger.info("Vectorstore initialized")

    # Initialize citation registry
    citation_registry = get_citation_registry()
    await citation_registry.connect()
    logger.info("Citation registry initialized")

    # Log stats
    stats = await vectorstore.get_stats()
    logger.info(f"Ready: {stats['total_qa_pairs']} Q&A pairs, model: {stats['embedding_model']}")

    yield

    # Shutdown
    logger.info("Shutting down access-qa-service...")
    await vectorstore.close()
    await citation_registry.close()
    logger.info("Shutdown complete")


app = FastAPI(
    title="ACCESS Q&A Service",
    description="RAG-based Q&A retrieval service for ACCESS-CI",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(search_router)
app.include_router(citations_router)
app.include_router(admin_router)


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/")
async def root() -> dict:
    """Root endpoint with service info."""
    return {
        "service": "access-qa-service",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }


def main() -> None:
    """Run the server."""
    import uvicorn

    uvicorn.run(
        "access_qa_service.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )


if __name__ == "__main__":
    main()
