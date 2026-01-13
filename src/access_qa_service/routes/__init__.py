"""API routes for access-qa-service."""

from .admin import router as admin_router
from .citations import router as citations_router
from .search import router as search_router

__all__ = ["search_router", "citations_router", "admin_router"]
