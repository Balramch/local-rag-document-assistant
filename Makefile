# ============================================================================
# Local RAG Assistant — Makefile
#
# Common development and deployment tasks.
#
# Usage:
#   make dev            # Start backend + Ollama (frontend via npm)
#   make up             # Start full stack with Docker Compose
#   make down           # Stop Docker Compose stack
#   make test           # Run unit tests
#   make eval           # Run CI evaluation pipeline
#   make lint           # Run ruff linter
#   make build          # Build Docker images
# ============================================================================

.PHONY: help dev up down test eval eval-update lint build clean shell logs

# Default target
help:
	@echo "Local RAG Assistant — available targets:"
	@echo ""
	@echo "  dev          Start backend + Ollama for local development"
	@echo "  up           Start full production stack (Docker Compose)"
	@echo "  down         Stop Docker Compose stack"
	@echo "  test         Run unit tests"
	@echo "  eval         Run CI evaluation pipeline"
	@echo "  eval-update  Update evaluation baseline"
	@echo "  lint         Run ruff linter"
	@echo "  build        Build Docker images"
	@echo "  clean        Remove caches and temporary files"
	@echo "  shell        Open a shell in the backend container"
	@echo "  logs         Show Docker Compose logs"
	@echo ""

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------

COMPOSE ?= docker compose
PYTHON ?= .venv/bin/python3
UV ?= uv

# ---------------------------------------------------------------------------
# Development (local, no Docker)
# ---------------------------------------------------------------------------

dev:
	@echo "Starting Ollama (ensure it's running separately) and backend..."
	@$(PYTHON) -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8001

up:
	@echo "Starting full production stack..."
	@$(COMPOSE) up -d

down:
	@echo "Stopping Docker Compose stack..."
	@$(COMPOSE) down

logs:
	@$(COMPOSE) logs -f

shell:
	@$(COMPOSE) exec backend sh

# ---------------------------------------------------------------------------
# Testing & Evaluation
# ---------------------------------------------------------------------------

test:
	@$(PYTHON) -m pytest tests/ -v --tb=short

eval:
	@$(PYTHON) scripts/eval_ci.py --max-questions 3

eval-update:
	@$(PYTHON) scripts/eval_ci.py --update-baseline

# ---------------------------------------------------------------------------
# Linting
# ---------------------------------------------------------------------------

lint:
	@which ruff >/dev/null 2>&1 || pip install ruff
	@ruff check src/ backend/ scripts/ config.py

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------

build:
	@$(COMPOSE) build

# ---------------------------------------------------------------------------
# Maintenance
# ---------------------------------------------------------------------------

clean:
	@echo "Cleaning caches and temporary files..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -name "*.pyc" -delete 2>/dev/null || true
	@rm -rf .pytest_cache .ruff_cache chroma_db.backup-* results/
	@echo "Done."
