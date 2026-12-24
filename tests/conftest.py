"""Pytest configuration for the Local RAG Assistant test suite."""

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "live: mark test as requiring a live uvicorn server"
    )


def pytest_collection_modifyitems(config, items):
    """Warn if live tests are selected but no server is running."""
    if any(item.get_closest_marker("live") for item in items):
        import urllib.request

        try:
            urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=2)
        except Exception:
            print(
                "\nWARNING: Live tests require uvicorn running on :8001. "
                "Start it with: uv run uvicorn backend.app.main:app --port 8001"
            )
