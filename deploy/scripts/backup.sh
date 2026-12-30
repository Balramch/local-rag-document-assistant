#!/bin/bash
# ============================================================================
# Local RAG Assistant — Backup Script (AWS EC2)
#
# Backs up:
#   - ChromaDB vector index
#   - Uploaded documents
#   - Chat memory (SQLite)
#   - Docker volumes (vLLM models)
#
# Uploads to S3 if AWS CLI is configured.
#
# Usage:
#   sudo cp backup.sh /opt/local-rag/scripts/
#   sudo chmod +x /opt/local-rag/scripts/backup.sh
#   # Run manually or via cron/systemd timer
# ============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BACKUP_DIR="${BACKUP_DIR:-/opt/local-rag/backups}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
COMPOSE_DIR="${COMPOSE_DIR:-/opt/local-rag}"
S3_BUCKET="${S3_BUCKET:-}"
RETENTION_DAYS="${RETENTION_DAYS:-7}"
DATE="$(date +%Y%m%d-%H%M%S)"
HOSTNAME="$(hostname -s)"

# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

err() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: $*" >&2
}

cleanup_old_backups() {
    log "Cleaning up backups older than ${RETENTION_DAYS} days"
    find "${BACKUP_DIR}" -type f -name "*.tar.gz" -mtime "+${RETENTION_DAYS}" -delete 2>/dev/null || true
}

upload_to_s3() {
    local file="$1"
    if [[ -n "${S3_BUCKET}" ]] && command -v aws &>/dev/null; then
        log "Uploading ${file} to s3://${S3_BUCKET}/"
        aws s3 cp "${file}" "s3://${S3_BUCKET}/$(basename "${file}")" \
            --storage-class STANDARD_IA
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    mkdir -p "${BACKUP_DIR}"

    log "Starting backup ${DATE} on ${HOSTNAME}"

    # Stop backend briefly to ensure consistent ChromaDB snapshot
    log "Stopping backend container for consistent snapshot..."
    cd "${COMPOSE_DIR}"
    docker compose -f "${COMPOSE_FILE}" stop backend 2>/dev/null || true

    # Create backup archive
    BACKUP_FILE="${BACKUP_DIR}/local-rag-backup-${HOSTNAME}-${DATE}.tar.gz"

    log "Creating backup archive: ${BACKUP_FILE}"
    tar czf "${BACKUP_FILE}" \
        -C /data chroma_db \
        -C /data uploads \
        -C /data chat_memory \
        -C /root .cache/huggingface 2>/dev/null || true

    # Restart backend
    log "Restarting backend container..."
    docker compose -f "${COMPOSE_FILE}" start backend 2>/dev/null || true

    # Upload to S3 if configured
    upload_to_s3 "${BACKUP_FILE}"

    # Cleanup old local backups
    cleanup_old_backups

    log "Backup complete: ${BACKUP_FILE}"
}

main "$@"
