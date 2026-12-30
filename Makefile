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

.PHONY: help dev up down test eval eval-update lint build clean shell logs \
        local local-down staging staging-down prod prod-down env-local env-staging env-prod

# Default target
help:
	@echo "Local RAG Assistant — available targets:"
	@echo ""
	@echo "  Environments:"
	@echo "  env-local    Copy .env.local to .env (vLLM-metal)"
	@echo "  env-staging  Copy .env.staging to .env (vLLM, GPU)"
	@echo "  env-prod     Copy .env.production to .env (vLLM, GPU, production)"
	@echo ""
	@echo "  Local (vLLM-metal on Apple Silicon):"
	@echo "  local        Start local stack with vLLM-metal"
	@echo "  local-down   Stop local stack"
	@echo ""
	@echo "  Staging (vLLM, GPU):"
	@echo "  staging      Start staging stack with vLLM"
	@echo "  staging-down Stop staging stack"
	@echo ""
	@echo "  Production (vLLM, GPU):"
	@echo "  prod         Start production stack with vLLM"
	@echo "  prod-down    Stop production stack"
	@echo ""
	@echo "  Development:"
	@echo "  dev          Start backend + Ollama (no Docker)"
	@echo "  up           Start full stack (default compose)"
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
# Environment setup
# ---------------------------------------------------------------------------

env-local:
	@cp .env.local .env
	@echo "Environment set to: local (vLLM-metal)"

env-staging:
	@cp .env.staging .env
	@echo "Environment set to: staging (vLLM, GPU)"

env-prod:
	@cp .env.production .env
	@echo "Environment set to: production (vLLM, GPU)"

# ---------------------------------------------------------------------------
# Local (vLLM-metal on Apple Silicon)
# ---------------------------------------------------------------------------

local: env-local
	@echo "Starting local stack (vLLM-metal)..."
	@$(COMPOSE) -f docker-compose.local.yml up -d --build

local-down:
	@echo "Stopping local stack..."
	@$(COMPOSE) -f docker-compose.local.yml down

# ---------------------------------------------------------------------------
# Staging (vLLM, GPU required)
# ---------------------------------------------------------------------------

staging: env-staging
	@echo "Starting staging stack (vLLM)..."
	@$(COMPOSE) -f docker-compose.staging.yml up -d --build

staging-down:
	@echo "Stopping staging stack..."
	@$(COMPOSE) -f docker-compose.staging.yml down

# ---------------------------------------------------------------------------
# Production (vLLM, GPU required)
# ---------------------------------------------------------------------------

prod: env-prod
	@echo "Starting production stack (vLLM)..."
	@$(COMPOSE) -f docker-compose.prod.yml up -d --build

prod-down:
	@echo "Stopping production stack..."
	@$(COMPOSE) -f docker-compose.prod.yml down

# ---------------------------------------------------------------------------
# Development (local, no Docker)
# ---------------------------------------------------------------------------

dev:
	@echo "Starting Ollama (ensure it's running separately) and backend..."
	@$(PYTHON) -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8001

up:
	@echo "Starting full stack (default compose)..."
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
