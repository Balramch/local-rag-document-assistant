
#!/bin/bash
set -e

# Fix ownership of mounted volumes (Docker creates them as root)
chown -R raguser:raguser /chroma_db /data /app/uploads /app/chat_memory /app/.cache 2>/dev/null || true

# Run the application as non-root user
exec su -s /bin/bash raguser -c "uvicorn backend.app.main:app --host 0.0.0.0 --port 8001 --workers 1"
