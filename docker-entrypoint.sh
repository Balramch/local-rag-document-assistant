
#!/bin/bash
set -e

# Fix ownership of mounted volumes (Docker creates them as root)
chown -R raguser:raguser /chroma_db /data /app/uploads /app/chat_memory /app/.cache 2>/dev/null || true

# Drop privileges to raguser and start the application
exec gosu raguser uvicorn backend.app.main:app --host 0.0.0.0 --port 8001 --workers 1
