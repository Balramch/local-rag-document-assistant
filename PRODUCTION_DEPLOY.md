
# Production Deployment Guide

Production-ready Docker files for the Local RAG Document Assistant.

## Files Created

| File | Purpose |
|------|---------|
| `Dockerfile.backend.prod` | Production FastAPI backend (non-root user, multi-stage) |
| `Dockerfile.frontend.prod` | Production React + Nginx (security headers, gzip, caching) |
| `nginx/prod.conf` | Production Nginx config (rate limiting, security headers, SSL-ready) |
| `docker-compose.prod.yml` | Full production stack (vLLM + backend + frontend + Redis) |
| `.env.production` | Production environment variable template |

## Prerequisites

- Docker Compose v2
- NVIDIA GPU with NVIDIA Container Toolkit installed
- At least 8GB RAM (4GB for backend, 2GB+ for vLLM)
- A domain name pointed at your server (for SSL)

## Quick Start

```bash
# 1. Copy the production environment template
cp .env.production .env

# 2. Edit .env with your production values
#    - SECRET_KEY (generate a strong random key)
#    - CORS_ORIGINS (your domain)
#    - VLLM_MODEL (your preferred model)
#    - HUGGING_FACE_HUB_TOKEN (if using gated models)

# 3. Pull the LLM model before starting (optional, vLLM will download on first run)
#    docker compose -f docker-compose.prod.yml pull vllm

# 4. Start the stack
docker compose -f docker-compose.prod.yml up -d --build

# 5. Verify all services are healthy
docker compose -f docker-compose.prod.yml ps

# 6. Access the application
#    Frontend:  http://your-domain (port 80)
#    Backend:   http://your-domain:8001 (direct API access)
```

## Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│   Client    │─────▶│   Nginx      │─────▶│  FastAPI    │
│  (Browser)  │      │  (port 80)   │      │ (port 8001) │
└─────────────┘      └──────────────┘      └──────┬──────┘
                                                   │
                            ┌──────────────────────┼──────────────────────┐
                            │                      │                      │
                    ┌───────▼───────┐      ┌───────▼───────┐      ┌───────▼───────┐
                    │   vLLM        │      │   Redis       │      │ ChromaDB      │
                    │ (GPU LLM)     │      │ (Cache)       │      │ (Vector DB)   │
                    │ (port 8000)   │      │ (port 6379)   │      │ (volume)      │
                    └───────┬───────┘      └───────┬───────┘      └───────────────┘
                            │                      │
                            └──────────────────────┴──────────────────────┘
                                                   │
                                          ┌────────▼────────┐
                                          │  SQLite         │
                                          │ (Chat History)  │
                                          │ (volume)        │
                                          └─────────────────┘
```

## Environment Variables

Key variables in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `SECRET_KEY` | Encryption key for API keys and sessions | **REQUIRED** |
| `CORS_ORIGINS` | Allowed CORS origins (comma-separated) | `https://yourdomain.com` |
| `VLLM_MODEL` | LLM model to serve | `Qwen/Qwen3-8B` |
| `MAX_MODEL_LEN` | Max context length for vLLM | `8192` |
| `GPU_MEMORY_UTILIZATION` | GPU memory fraction for vLLM | `0.90` |
| `ENABLE_RESPONSE_CACHE` | Enable Redis response caching | `true` |
| `LOG_LEVEL` | Backend log level | `info` |

## SSL / HTTPS

Nginx is configured to listen on port 80. For production HTTPS:

1. Obtain SSL certificates (Let's Encrypt, etc.)
2. Update `nginx/prod.conf` to listen on 443 with SSL:
   ```nginx
   server {
       listen 443 ssl;
       server_name yourdomain.com;
       ssl_certificate /etc/ssl/certs/yourdomain.crt;
       ssl_certificate_key /etc/ssl/private/yourdomain.key;
       ...
   }
   ```
3. Mount certificates as volumes in `docker-compose.prod.yml`:
   ```yaml
   volumes:
     - ./ssl/certs:/etc/ssl/certs:ro
     - ./ssl/private:/etc/ssl/private:ro
   ```

## Scaling

- **Backend**: Scale horizontally with multiple `backend` containers behind a load balancer
- **vLLM**: Use multiple GPUs with `TENSOR_PARALLEL_SIZE>1` or run multiple vLLM instances
- **Frontend**: Scale with multiple Nginx containers behind a load balancer

## Monitoring

- Backend metrics: `http://your-domain:8001/metrics` (Prometheus format, internal network only)
- Health checks: `http://your-domain/health`
- Container logs: `docker compose -f docker-compose.prod.yml logs -f`

## Maintenance

```bash
# View logs
docker compose -f docker-compose.prod.yml logs -f

# Stop stack
docker compose -f docker-compose.prod.yml down

# Rebuild and restart
docker compose -f docker-compose.prod.yml up -d --build

# Backup ChromaDB and chat memory
docker compose -f docker-compose.prod.yml exec backend tar czf - /chroma_db /app/chat_memory > backup.tar.gz
```
