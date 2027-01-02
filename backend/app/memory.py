"""SQLite-backed persistent chat history store.

Replaces the in-memory ``chat_history`` dict so conversations survive
FastAPI restarts. All SQLite calls are blocking and are expected to be
wrapped with ``run_in_threadpool`` by the API layer (see
``backend/app/api/documents.py`` for the same pattern).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

# Default DB lives at the project root next to chroma_db/. Override with
# CHAT_HISTORY_DB_PATH if you need a different location.
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "chat_history.db"


def _now() -> str:
    return datetime.now(UTC).isoformat()


class ChatMemory:
    """Persistent chat sessions and messages stored in SQLite."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        # In-memory cache for ownership migration flag so we don't hit the DB
        # on every document list request after migration is complete.
        self._ownership_migrated_cache: bool | None = None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id       TEXT PRIMARY KEY,
                    name          TEXT NOT NULL,
                    email         TEXT NOT NULL UNIQUE,
                    role          TEXT NOT NULL CHECK (role IN ('admin', 'user')),
                    password_hash TEXT NOT NULL,
                    created_at    TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id    TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title      TEXT NOT NULL DEFAULT 'New conversation',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    owner_user_id TEXT
                );

                CREATE TABLE IF NOT EXISTS document_owners (
                    document_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    upload_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    owner_user_id TEXT NOT NULL,
                    folder_id TEXT,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    chunks INTEGER NOT NULL DEFAULT 0,
                    total_chunks INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ownership_migrations (
                    migration_name TEXT PRIMARY KEY,
                    completed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id          TEXT PRIMARY KEY,
                    session_id  TEXT NOT NULL,
                    role        TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    created_at  TEXT NOT NULL,
                    reply_to    TEXT,
                    document_language TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                );

                CREATE TABLE IF NOT EXISTS message_evaluations (
                    message_id           TEXT PRIMARY KEY,
                    faithfulness         REAL,
                    answer_relevancy     REAL,
                    context_precision    REAL,
                    context_recall       REAL,
                    context_precision_llm REAL,
                    context_recall_llm    REAL,
                    latency_ms           REAL,
                    created_at           TEXT NOT NULL,
                    FOREIGN KEY (message_id) REFERENCES messages(id)
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, created_at);

                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_queue
                    ON ingestion_jobs(status, created_at, upload_id);
                """
            )
            try:
                conn.execute("ALTER TABLE sessions ADD COLUMN owner_user_id TEXT")
            except sqlite3.OperationalError:
                pass
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sessions_owner_updated
                ON sessions(owner_user_id, updated_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_document_owners_owner
                ON document_owners(owner_user_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_auth_sessions_user
                ON auth_sessions(user_id)
                """
            )
            try:
                conn.execute("ALTER TABLE messages ADD COLUMN reply_to TEXT")
            except sqlite3.OperationalError:
                pass
            try:
                conn.execute("ALTER TABLE messages ADD COLUMN document_language TEXT")
            except sqlite3.OperationalError:
                pass
            # Migration: add latency_ms column if it doesn't exist
            try:
                conn.execute(
                    "ALTER TABLE message_evaluations ADD COLUMN latency_ms REAL"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass  # Column already exists
            # Migration: add LLM-as-judge columns if they don't exist
            try:
                conn.execute(
                    "ALTER TABLE message_evaluations ADD COLUMN context_precision_llm REAL"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass
            try:
                conn.execute(
                    "ALTER TABLE message_evaluations ADD COLUMN context_recall_llm REAL"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass
            conn.commit()

            # Migration: add source column to message_evaluations if it doesn't exist
            try:
                conn.execute("ALTER TABLE message_evaluations ADD COLUMN source TEXT")
                conn.commit()
            except sqlite3.OperationalError:
                pass  # Column already exists
            conn.commit()
            # Migration: add token usage columns if they don't exist
            try:
                conn.execute(
                    "ALTER TABLE message_evaluations ADD COLUMN input_tokens INTEGER"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                conn.execute(
                    "ALTER TABLE message_evaluations ADD COLUMN output_tokens INTEGER"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass  # Column already exists
            try:
                conn.execute(
                    "ALTER TABLE message_evaluations ADD COLUMN tokens_estimated INTEGER"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass  # Column already exists
            conn.commit()

            # Create user LLM config table (API keys for external models)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_llm_config (
                    user_id           TEXT PRIMARY KEY,
                    provider          TEXT NOT NULL CHECK (provider IN ('openai', 'anthropic', 'google', 'groq', 'custom')),
                    api_key_encrypted TEXT NOT NULL,
                    model_name        TEXT NOT NULL,
                    base_url          TEXT,
                    created_at        TEXT NOT NULL,
                    updated_at        TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_llm_profiles (
                    config_id         TEXT PRIMARY KEY,
                    user_id           TEXT NOT NULL,
                    provider          TEXT NOT NULL CHECK (
                        provider IN ('openai', 'anthropic', 'google', 'groq', 'custom')
                    ),
                    api_key_encrypted TEXT NOT NULL,
                    model_name        TEXT NOT NULL,
                    base_url          TEXT,
                    created_at        TEXT NOT NULL,
                    updated_at        TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO user_llm_profiles (
                    config_id, user_id, provider, api_key_encrypted,
                    model_name, base_url, created_at, updated_at
                )
                SELECT
                    'legacy:' || user_id, user_id, provider, api_key_encrypted,
                    model_name, base_url, created_at, updated_at
                FROM user_llm_config
                """
            )
            conn.commit()

            # Create evaluation snapshots table for trend history
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_snapshots (
                    snapshot_id     TEXT PRIMARY KEY,
                    snapshot_type   TEXT NOT NULL,
                    metric_name     TEXT NOT NULL,
                    metric_value    REAL,
                    total_questions INTEGER,
                    created_at      TEXT NOT NULL,
                    owner_user_id   TEXT
                )
                """
            )
            try:
                conn.execute(
                    "ALTER TABLE evaluation_snapshots ADD COLUMN owner_user_id TEXT"
                )
            except sqlite3.OperationalError:
                pass
            # Index for faster history queries
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_snapshots_metric_time
                ON evaluation_snapshots(metric_name, created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_snapshots_owner_time
                ON evaluation_snapshots(owner_user_id, created_at DESC)
                """
            )
            # Create evaluation cache table for caching LLM evaluation results
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_cache (
                    cache_key       TEXT PRIMARY KEY,
                    question_hash   TEXT NOT NULL,
                    faithfulness    REAL,
                    answer_relevancy REAL,
                    context_precision REAL,
                    context_recall REAL,
                    context_precision_llm REAL,
                    context_recall_llm REAL,
                    created_at      TEXT NOT NULL,
                    hit_count       INTEGER DEFAULT 1
                )
                """
            )
            # Index for faster cache lookups
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cache_question_hash
                ON evaluation_cache(question_hash)
                """
            )
            conn.commit()

            # Create folders table for document organization
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS document_folders (
                    folder_id     TEXT PRIMARY KEY,
                    folder_name   TEXT NOT NULL,
                    parent_folder_id TEXT,
                    color         TEXT DEFAULT '#3b82f6',
                    created_at    TEXT NOT NULL,
                    owner_user_id TEXT,
                    FOREIGN KEY (parent_folder_id) REFERENCES document_folders(folder_id)
                )
                """
            )
            try:
                conn.execute(
                    "ALTER TABLE document_folders ADD COLUMN owner_user_id TEXT"
                )
            except sqlite3.OperationalError:
                pass
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_folders_parent
                ON document_folders(parent_folder_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_folders_owner_name
                ON document_folders(owner_user_id, folder_name)
                """
            )
            # Migration: add folder_id to message_evaluations if it doesn't exist
            try:
                conn.execute(
                    "ALTER TABLE message_evaluations ADD COLUMN folder_id TEXT"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass  # Column already exists
            conn.commit()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    @staticmethod
    def _public_user(row: sqlite3.Row | dict) -> dict:
        return {
            "user_id": row["user_id"],
            "name": row["name"],
            "email": row["email"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def user_count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def create_first_admin(
        self,
        name: str,
        email: str,
        password_hash: str,
    ) -> dict:
        import uuid

        user_id = str(uuid.uuid4())
        now = _now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                raise ValueError("Initial administrator setup is already complete.")
            conn.execute(
                """
                INSERT INTO users (user_id, name, email, role, password_hash, created_at)
                VALUES (?, ?, ?, 'admin', ?, ?)
                """,
                (user_id, name, email, password_hash, now),
            )
            conn.execute(
                "UPDATE sessions SET owner_user_id = ? WHERE owner_user_id IS NULL",
                (user_id,),
            )
            conn.commit()
        return {
            "user_id": user_id,
            "name": name,
            "email": email,
            "role": "admin",
            "created_at": now,
        }

    def create_user(
        self,
        name: str,
        email: str,
        role: str,
        password_hash: str,
    ) -> dict:
        import uuid

        user_id = str(uuid.uuid4())
        now = _now()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (user_id, name, email, role, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, name, email, role, password_hash, now),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("A user with this email already exists.") from exc
        return {
            "user_id": user_id,
            "name": name,
            "email": email,
            "role": role,
            "created_at": now,
        }

    def get_user_by_email(self, email: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, name, email, role, password_hash, created_at
                FROM users WHERE email = ?
                """,
                (email,),
            ).fetchone()
        return dict(row) if row else None

    def get_user_password_hash(self, user_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT password_hash FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return row["password_hash"] if row else None

    def get_user(self, user_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT user_id, name, email, role, created_at FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return self._public_user(row) if row else None

    def set_llm_config(
        self,
        user_id: str,
        provider: str,
        api_key: str,
        model_name: str,
        base_url: str | None = None,
        secret_key: str = "",
    ) -> dict:
        """Save or update a user's LLM API key configuration."""
        from backend.app.security import encrypt_secret

        now = _now()
        encrypted_key = encrypt_secret(secret_key, api_key)
        with self._connect() as conn:
            # Upsert: insert or replace
            conn.execute(
                """
                INSERT INTO user_llm_config (
                    user_id, provider, api_key_encrypted, model_name,
                    base_url, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    provider = excluded.provider,
                    api_key_encrypted = excluded.api_key_encrypted,
                    model_name = excluded.model_name,
                    base_url = excluded.base_url,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    provider,
                    encrypted_key,
                    model_name,
                    base_url,
                    now,
                    now,
                ),
            )
            conn.commit()
        return {
            "user_id": user_id,
            "provider": provider,
            "model_name": model_name,
            "base_url": base_url,
            "has_api_key": True,
            "updated_at": now,
        }

    def get_llm_config(self, user_id: str, secret_key: str = "") -> dict | None:
        """Get user's LLM config (without exposing the raw API key)."""
        from backend.app.security import decrypt_secret

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id, provider, api_key_encrypted, model_name,
                       base_url, created_at, updated_at
                FROM user_llm_config WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "user_id": row["user_id"],
            "provider": row["provider"],
            "model_name": row["model_name"],
            "base_url": row["base_url"],
            "has_api_key": bool(row["api_key_encrypted"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            # Decrypted key - only for internal use, never return to client
            "_api_key": decrypt_secret(secret_key, row["api_key_encrypted"])
            if secret_key
            else None,
        }

    def delete_llm_config(self, user_id: str) -> bool:
        """Delete all of a user's LLM configurations."""
        with self._connect() as conn:
            profiles = conn.execute(
                "DELETE FROM user_llm_profiles WHERE user_id = ?",
                (user_id,),
            )
            legacy = conn.execute(
                "DELETE FROM user_llm_config WHERE user_id = ?",
                (user_id,),
            )
            conn.commit()
        return profiles.rowcount > 0 or legacy.rowcount > 0

    def list_llm_profiles(self, user_id: str) -> list[dict]:
        """List a user's configured models without exposing API keys."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT config_id, provider, model_name, base_url,
                       api_key_encrypted, created_at, updated_at
                FROM user_llm_profiles
                WHERE user_id = ?
                ORDER BY created_at, config_id
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "config_id": row["config_id"],
                "provider": row["provider"],
                "model_name": row["model_name"],
                "base_url": row["base_url"],
                "has_api_key": bool(row["api_key_encrypted"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def get_llm_profile(
        self,
        user_id: str,
        config_id: str,
        secret_key: str = "",
    ) -> dict | None:
        """Get one of a user's configured models for internal use."""
        from backend.app.security import decrypt_secret

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT config_id, provider, api_key_encrypted, model_name,
                       base_url, created_at, updated_at
                FROM user_llm_profiles
                WHERE user_id = ? AND config_id = ?
                """,
                (user_id, config_id),
            ).fetchone()
        if not row:
            return None
        return {
            "config_id": row["config_id"],
            "provider": row["provider"],
            "model_name": row["model_name"],
            "base_url": row["base_url"],
            "has_api_key": bool(row["api_key_encrypted"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "_api_key": (
                decrypt_secret(secret_key, row["api_key_encrypted"])
                if secret_key
                else None
            ),
        }

    def save_llm_profile(
        self,
        user_id: str,
        provider: str,
        api_key: str,
        model_name: str,
        base_url: str | None = None,
        config_id: str | None = None,
        secret_key: str = "",
    ) -> dict:
        """Add or update an encrypted provider/model profile."""
        from backend.app.security import encrypt_secret

        now = _now()
        with self._connect() as conn:
            if config_id:
                existing = conn.execute(
                    """
                    SELECT config_id FROM user_llm_profiles
                    WHERE user_id = ? AND config_id = ?
                    """,
                    (user_id, config_id),
                ).fetchone()
                if existing is None:
                    raise ValueError("LLM configuration not found.")
                conn.execute(
                    """
                    UPDATE user_llm_profiles
                    SET provider = ?, api_key_encrypted = ?, model_name = ?,
                        base_url = ?, updated_at = ?
                    WHERE user_id = ? AND config_id = ?
                    """,
                    (
                        provider,
                        encrypt_secret(secret_key, api_key),
                        model_name,
                        base_url,
                        now,
                        user_id,
                        config_id,
                    ),
                )
            else:
                config_id = str(uuid4())
                conn.execute(
                    """
                    INSERT INTO user_llm_profiles (
                        config_id, user_id, provider, api_key_encrypted,
                        model_name, base_url, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        config_id,
                        user_id,
                        provider,
                        encrypt_secret(secret_key, api_key),
                        model_name,
                        base_url,
                        now,
                        now,
                    ),
                )
            conn.commit()
        return {
            "config_id": config_id,
            "provider": provider,
            "model_name": model_name,
            "base_url": base_url,
            "has_api_key": True,
            "created_at": now,
            "updated_at": now,
        }

    def delete_llm_profile(self, user_id: str, config_id: str) -> bool:
        """Delete one configured model belonging to a user."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                DELETE FROM user_llm_profiles
                WHERE user_id = ? AND config_id = ?
                """,
                (user_id, config_id),
            )
            conn.commit()
        return cursor.rowcount > 0

    def list_users(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT user_id, name, email, role, created_at
                FROM users ORDER BY name COLLATE NOCASE
                """
            ).fetchall()
        return [self._public_user(row) for row in rows]

    def get_first_admin_user_id(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT user_id FROM users
                WHERE role = 'admin'
                ORDER BY created_at ASC, user_id ASC
                LIMIT 1
                """
            ).fetchone()
        return row["user_id"] if row else None

    def claim_unowned_knowledge(
        self,
        owner_user_id: str,
        document_ids: list[str],
    ) -> None:
        """Assign legacy unowned documents and folders to the first administrator."""
        now = _now()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO document_owners
                    (document_id, owner_user_id, created_at)
                VALUES (?, ?, ?)
                """,
                [(document_id, owner_user_id, now) for document_id in document_ids],
            )
            conn.execute(
                """
                UPDATE document_folders
                SET owner_user_id = ?
                WHERE owner_user_id IS NULL
                """,
                (owner_user_id,),
            )
            conn.execute(
                """
                UPDATE evaluation_snapshots
                SET owner_user_id = ?
                WHERE owner_user_id IS NULL
                """,
                (owner_user_id,),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO ownership_migrations
                    (migration_name, completed_at)
                VALUES ('document_ownership', ?)
                """,
                (now,),
            )
            conn.commit()
            self._ownership_migrated_cache = True

    def document_ownership_migrated(self) -> bool:
        if self._ownership_migrated_cache is not None:
            return self._ownership_migrated_cache
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM ownership_migrations
                WHERE migration_name = 'document_ownership'
                """
            ).fetchone()
        result = row is not None
        self._ownership_migrated_cache = result
        return result

    def add_document_owner(self, document_id: str, owner_user_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO document_owners
                    (document_id, owner_user_id, created_at)
                VALUES (?, ?, ?)
                """,
                (document_id, owner_user_id, _now()),
            )
            conn.commit()

    def remove_document_owner(
        self,
        document_id: str,
        owner_user_id: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                DELETE FROM document_owners
                WHERE document_id = ? AND owner_user_id = ?
                """,
                (document_id, owner_user_id),
            )
            conn.commit()

    def get_owned_document_ids(self, owner_user_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT document_id FROM document_owners
                WHERE owner_user_id = ?
                """,
                (owner_user_id,),
            ).fetchall()
        return [row["document_id"] for row in rows]

    def create_ingestion_job(
        self,
        upload_id: str,
        document_id: str,
        owner_user_id: str,
        folder_id: str | None,
        filename: str,
        file_path: str,
    ) -> None:
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    upload_id, document_id, owner_user_id, folder_id,
                    filename, file_path, status, stage, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'queued', 'queued', ?, ?)
                """,
                (
                    upload_id,
                    document_id,
                    owner_user_id,
                    folder_id,
                    filename,
                    file_path,
                    now,
                    now,
                ),
            )
            conn.commit()

    def requeue_interrupted_ingestion_jobs(self) -> list[str]:
        now = _now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'queued',
                    stage = 'queued',
                    progress = 0,
                    chunks = 0,
                    total_chunks = 0,
                    error = NULL,
                    updated_at = ?
                WHERE status = 'processing'
                """,
                (now,),
            )
            rows = conn.execute(
                """
                SELECT upload_id
                FROM ingestion_jobs
                WHERE status = 'queued'
                ORDER BY created_at, upload_id
                """
            ).fetchall()
            conn.commit()
        return [row["upload_id"] for row in rows]

    def claim_ingestion_job(self, upload_id: str) -> dict | None:
        now = _now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT upload_id, document_id, owner_user_id, folder_id,
                       filename, file_path, status
                FROM ingestion_jobs
                WHERE upload_id = ?
                """,
                (upload_id,),
            ).fetchone()
            if row is None or row["status"] != "queued":
                conn.commit()
                return None

            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'processing', stage = 'extracting',
                    updated_at = ?
                WHERE upload_id = ? AND status = 'queued'
                """,
                (now, upload_id),
            )
            claimed = conn.execute(
                """
                SELECT upload_id, document_id, owner_user_id, folder_id,
                       filename, file_path, status
                FROM ingestion_jobs
                WHERE upload_id = ? AND status = 'processing'
                """,
                (upload_id,),
            ).fetchone()
            conn.commit()
        return dict(claimed) if claimed else None

    def update_ingestion_job(
        self,
        upload_id: str,
        updates: dict[str, str | int | None],
    ) -> bool:
        allowed_fields = {
            "status",
            "stage",
            "progress",
            "chunks",
            "total_chunks",
            "error",
        }
        unknown_fields = updates.keys() - allowed_fields
        if unknown_fields:
            raise ValueError(f"Unsupported ingestion job fields: {unknown_fields}")
        if not updates:
            return False

        assignments = [f"{field} = ?" for field in updates]
        values = [*updates.values(), _now(), upload_id]
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                f"""
                UPDATE ingestion_jobs
                SET {", ".join(assignments)}, updated_at = ?
                WHERE upload_id = ?
                """,
                values,
            )
            conn.commit()
        return cursor.rowcount > 0

    def delete_ingestion_job(self, upload_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM ingestion_jobs WHERE upload_id = ?",
                (upload_id,),
            )
            conn.commit()

    def get_ingestion_job_status(
        self,
        upload_id: str,
        owner_user_id: str,
    ) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    job.upload_id,
                    job.document_id,
                    job.filename,
                    job.status,
                    job.stage,
                    job.progress,
                    job.chunks,
                    job.total_chunks,
                    job.error,
                    CASE WHEN job.status = 'queued' THEN (
                        SELECT COUNT(*)
                        FROM ingestion_jobs queued
                        WHERE queued.status = 'queued'
                          AND (
                            queued.created_at < job.created_at
                            OR (
                                queued.created_at = job.created_at
                                AND queued.upload_id <= job.upload_id
                            )
                          )
                    ) ELSE NULL END AS queue_position
                FROM ingestion_jobs job
                WHERE job.upload_id = ? AND job.owner_user_id = ?
                """,
                (upload_id, owner_user_id),
            ).fetchone()
        return dict(row) if row else None

    def update_user(
        self,
        user_id: str,
        name: str | None = None,
        email: str | None = None,
        role: str | None = None,
        password_hash: str | None = None,
    ) -> dict | None:
        updates = []
        values = []
        for column, value in (
            ("name", name),
            ("email", email),
            ("role", role),
            ("password_hash", password_hash),
        ):
            if value is not None:
                updates.append(f"{column} = ?")
                values.append(value)
        if not updates:
            return self.get_user(user_id)

        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                current = conn.execute(
                    "SELECT role FROM users WHERE user_id = ?",
                    (user_id,),
                ).fetchone()
                if current is None:
                    return None

                if current["role"] == "admin" and role == "user":
                    admin_count = conn.execute(
                        "SELECT COUNT(*) FROM users WHERE role = 'admin'"
                    ).fetchone()[0]
                    if admin_count <= 1:
                        raise ValueError("At least one administrator must remain.")

                values.append(user_id)
                conn.execute(
                    f"UPDATE users SET {', '.join(updates)} WHERE user_id = ?",
                    values,
                )
                row = conn.execute(
                    """
                    SELECT user_id, name, email, role, created_at
                    FROM users WHERE user_id = ?
                    """,
                    (user_id,),
                ).fetchone()
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ValueError("A user with this email already exists.") from exc
        return self._public_user(row)

    def delete_user(self, user_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            user = conn.execute(
                "SELECT role FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if user is None:
                return False
            if user["role"] == "admin":
                admin_count = conn.execute(
                    "SELECT COUNT(*) FROM users WHERE role = 'admin'"
                ).fetchone()[0]
                if admin_count <= 1:
                    raise ValueError("At least one administrator must remain.")

            session_ids = [
                row["session_id"]
                for row in conn.execute(
                    "SELECT session_id FROM sessions WHERE owner_user_id = ?",
                    (user_id,),
                ).fetchall()
            ]
            for session_id in session_ids:
                conn.execute(
                    """
                    DELETE FROM message_evaluations
                    WHERE message_id IN (SELECT id FROM messages WHERE session_id = ?)
                    """,
                    (session_id,),
                )
                conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM sessions WHERE owner_user_id = ?", (user_id,))
            conn.execute("DELETE FROM auth_sessions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
            conn.commit()
        return True

    def create_auth_session(
        self,
        token_hash: str,
        user_id: str,
        expires_at: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO auth_sessions (token_hash, user_id, expires_at, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, user_id, expires_at, _now()),
            )
            conn.commit()

    def get_user_for_token(self, token_hash: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.user_id, u.name, u.email, u.role, u.created_at
                FROM auth_sessions a
                JOIN users u ON u.user_id = a.user_id
                WHERE a.token_hash = ? AND a.expires_at > ?
                """,
                (token_hash, _now()),
            ).fetchone()
        return self._public_user(row) if row else None

    def revoke_auth_session(self, token_hash: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (token_hash,),
            )
            conn.commit()

    def revoke_user_auth_sessions(
        self,
        user_id: str,
        except_token_hash: str | None = None,
    ) -> None:
        with self._connect() as conn:
            query = "DELETE FROM auth_sessions WHERE user_id = ?"
            params: tuple = (user_id,)
            if except_token_hash is not None:
                query += " AND token_hash != ?"
                params += (except_token_hash,)
            conn.execute(query, params)
            conn.commit()

    def create_session(
        self,
        session_id: str,
        title: str = "New conversation",
        owner_user_id: str | None = None,
    ) -> None:
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions
                    (session_id, title, created_at, updated_at, owner_user_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, title, now, now, owner_user_id),
            )
            conn.commit()

    def get_session(
        self,
        session_id: str,
        owner_user_id: str | None = None,
    ) -> dict | None:
        with self._connect() as conn:
            owner_filter = " AND owner_user_id = ?" if owner_user_id is not None else ""
            params = (
                (session_id, owner_user_id)
                if owner_user_id is not None
                else (session_id,)
            )
            row = conn.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions "
                f"WHERE session_id = ?{owner_filter}",
                params,
            ).fetchone()
        if row is None:
            return None
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_sessions(self, owner_user_id: str | None = None) -> list[dict]:
        with self._connect() as conn:
            owner_filter = (
                "WHERE s.owner_user_id = ?" if owner_user_id is not None else ""
            )
            params = (owner_user_id,) if owner_user_id is not None else ()
            rows = conn.execute(
                f"""
                SELECT s.session_id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.session_id
                {owner_filter}
                GROUP BY s.session_id
                ORDER BY s.updated_at DESC
                """,
                params,
            ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "title": row["title"],
                "message_count": row["message_count"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def update_session_title(
        self,
        session_id: str,
        title: str,
        owner_user_id: str | None = None,
    ) -> None:
        with self._connect() as conn:
            query = "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?"
            params: tuple = (title, _now(), session_id)
            if owner_user_id is not None:
                query += " AND owner_user_id = ?"
                params += (owner_user_id,)
            conn.execute(query, params)
            conn.commit()

    def delete_session(
        self,
        session_id: str,
        owner_user_id: str | None = None,
    ) -> int:
        """Delete a session and all its messages. Returns number of messages deleted."""
        with self._connect() as conn:
            session = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ? "
                + ("AND owner_user_id = ?" if owner_user_id is not None else ""),
                (session_id, owner_user_id)
                if owner_user_id is not None
                else (session_id,),
            ).fetchone()
            if session is None:
                return 0
            cursor = conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            deleted_messages = cursor.rowcount
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
        return deleted_messages

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        message_id: str | None = None,
        reply_to: str | None = None,
        document_language: str | None = None,
    ) -> str:
        message_id = message_id or self._generate_id()
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages
                    (id, session_id, role, content, created_at, reply_to, document_language)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    session_id,
                    role,
                    content,
                    now,
                    reply_to,
                    document_language,
                ),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            conn.commit()
        return message_id

    def message_exists(
        self,
        session_id: str,
        message_id: str,
        owner_user_id: str | None = None,
    ) -> bool:
        with self._connect() as conn:
            owner_filter = (
                " AND s.owner_user_id = ?" if owner_user_id is not None else ""
            )
            params = (
                (session_id, message_id, owner_user_id)
                if owner_user_id is not None
                else (session_id, message_id)
            )
            row = conn.execute(
                f"""
                SELECT 1
                FROM messages m
                JOIN sessions s ON s.session_id = m.session_id
                WHERE m.session_id = ? AND m.id = ?{owner_filter}
                """,
                params,
            ).fetchone()
        return row is not None

    def update_message_content(
        self,
        session_id: str,
        message_id: str,
        content: str,
        owner_user_id: str,
    ) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                """
                UPDATE messages
                SET content = ?
                WHERE id = ?
                  AND session_id = ?
                  AND role = 'user'
                  AND EXISTS (
                      SELECT 1
                      FROM sessions
                      WHERE sessions.session_id = messages.session_id
                        AND sessions.owner_user_id = ?
                  )
                """,
                (content, message_id, session_id, owner_user_id),
            )
            if cursor.rowcount == 0:
                return False
            conn.execute(
                """
                UPDATE sessions
                SET updated_at = ?
                WHERE session_id = ? AND owner_user_id = ?
                """,
                (_now(), session_id, owner_user_id),
            )
            conn.commit()
        return True

    def update_assistant_message_content(
        self,
        session_id: str,
        message_id: str,
        content: str,
        owner_user_id: str,
    ) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.execute(
                """
                UPDATE messages
                SET content = ?
                WHERE id = ?
                  AND session_id = ?
                  AND role = 'assistant'
                  AND EXISTS (
                      SELECT 1
                      FROM sessions
                      WHERE sessions.session_id = messages.session_id
                        AND sessions.owner_user_id = ?
                  )
                """,
                (content, message_id, session_id, owner_user_id),
            )
            if cursor.rowcount == 0:
                return False
            conn.execute(
                "DELETE FROM message_evaluations WHERE message_id = ?",
                (message_id,),
            )
            conn.execute(
                """
                UPDATE sessions
                SET updated_at = ?
                WHERE session_id = ? AND owner_user_id = ?
                """,
                (_now(), session_id, owner_user_id),
            )
            conn.commit()
        return True

    def get_messages(
        self,
        session_id: str,
        owner_user_id: str | None = None,
    ) -> list[dict]:
        with self._connect() as conn:
            owner_filter = (
                " AND s.owner_user_id = ?" if owner_user_id is not None else ""
            )
            params = (
                (session_id, owner_user_id)
                if owner_user_id is not None
                else (session_id,)
            )
            rows = conn.execute(
                f"""
                SELECT m.id, m.role, m.content, m.created_at, m.reply_to,
                       me.faithfulness, me.answer_relevancy,
                       me.context_precision, me.context_recall,
                       me.latency_ms, me.input_tokens, me.output_tokens,
                       me.tokens_estimated, m.document_language
                FROM messages m
                JOIN sessions s ON s.session_id = m.session_id
                LEFT JOIN message_evaluations me ON m.id = me.message_id
                WHERE m.session_id = ?{owner_filter}
                ORDER BY m.created_at ASC, m.id ASC
                """,
                params,
            ).fetchall()
        return [
            {
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "created_at": row["created_at"],
                "reply_to": row["reply_to"],
                "document_language": row["document_language"],
                "latency": {
                    "retrieve_ms": None,
                    "rerank_ms": None,
                    "generate_ms": None,
                    "total_ms": row["latency_ms"],
                    "input_tokens": row["input_tokens"],
                    "output_tokens": row["output_tokens"],
                    "total_tokens": (
                        row["input_tokens"] + row["output_tokens"]
                        if row["input_tokens"] is not None
                        and row["output_tokens"] is not None
                        else None
                    ),
                    "tokens_estimated": (
                        bool(row["tokens_estimated"])
                        if row["tokens_estimated"] is not None
                        else None
                    ),
                }
                if row["latency_ms"] is not None
                else None,
                "evaluation": {
                    "faithfulness": row["faithfulness"],
                    "answer_relevancy": row["answer_relevancy"],
                    "context_precision": row["context_precision"],
                    "context_recall": row["context_recall"],
                    "input_tokens": row["input_tokens"],
                    "output_tokens": row["output_tokens"],
                    "tokens_estimated": (
                        bool(row["tokens_estimated"])
                        if row["tokens_estimated"] is not None
                        else None
                    ),
                }
                if any(
                    row[col] is not None
                    for col in (
                        "faithfulness",
                        "answer_relevancy",
                        "context_precision",
                        "context_recall",
                        "input_tokens",
                        "output_tokens",
                    )
                )
                else None,
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Message Evaluations (real-time Ragas scoring)
    # ------------------------------------------------------------------

    def save_evaluation(
        self,
        message_id: str,
        faithfulness: float | None = None,
        answer_relevancy: float | None = None,
        context_precision: float | None = None,
        context_recall: float | None = None,
        context_precision_llm: float | None = None,
        context_recall_llm: float | None = None,
        latency_ms: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        source: str | None = None,
        folder_id: str | None = None,
        tokens_estimated: bool | None = None,
    ) -> None:
        now = _now()
        print(
            f"[DEBUG] save_evaluation called: message_id={message_id}, faithfulness={faithfulness}, answer_relevancy={answer_relevancy}, context_precision={context_precision}, context_recall={context_recall}, context_precision_llm={context_precision_llm}, context_recall_llm={context_recall_llm}, latency_ms={latency_ms}, input_tokens={input_tokens}, output_tokens={output_tokens}, source={source}, folder_id={folder_id}"
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO message_evaluations
                    (message_id, faithfulness, answer_relevancy,
                     context_precision, context_recall, context_precision_llm,
                     context_recall_llm, latency_ms, input_tokens, output_tokens,
                     source, folder_id, created_at, tokens_estimated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                    context_precision_llm,
                    context_recall_llm,
                    latency_ms,
                    input_tokens,
                    output_tokens,
                    source,
                    folder_id,
                    now,
                    int(tokens_estimated) if tokens_estimated is not None else None,
                ),
            )
            conn.commit()
        print(
            f"[DEBUG] save_evaluation completed: message_id={message_id}, source={source}, folder_id={folder_id}"
        )

    def save_token_usage(
        self,
        message_id: str,
        latency_ms: float | None,
        input_tokens: int | None,
        output_tokens: int | None,
        tokens_estimated: bool | None,
    ) -> None:
        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO message_evaluations
                    (message_id, created_at)
                VALUES (?, ?)
                """,
                (message_id, now),
            )
            conn.execute(
                """
                UPDATE message_evaluations
                SET latency_ms = ?, input_tokens = ?, output_tokens = ?,
                    tokens_estimated = ?
                WHERE message_id = ?
                """,
                (
                    latency_ms,
                    input_tokens,
                    output_tokens,
                    (int(tokens_estimated) if tokens_estimated is not None else None),
                    message_id,
                ),
            )
            conn.commit()

    def get_evaluation(self, message_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT message_id, faithfulness, answer_relevancy,
                       context_precision, context_recall, context_precision_llm,
                       context_recall_llm, input_tokens, output_tokens, created_at
                FROM message_evaluations
                WHERE message_id = ?
                """,
                (message_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "message_id": row["message_id"],
            "faithfulness": row["faithfulness"],
            "answer_relevancy": row["answer_relevancy"],
            "context_precision": row["context_precision"],
            "context_recall": row["context_recall"],
            "context_precision_llm": row["context_precision_llm"],
            "context_recall_llm": row["context_recall_llm"],
            "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"],
            "folder_id": row["folder_id"],
            "created_at": row["created_at"],
        }

    def get_all_evaluations(
        self,
        owner_user_id: str | None = None,
    ) -> list[dict]:
        owner_filter = ""
        params: tuple = ()
        if owner_user_id is not None:
            owner_filter = "AND s.owner_user_id = ?"
            params = (owner_user_id,)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT e.message_id, e.faithfulness, e.answer_relevancy,
                       e.context_precision, e.context_recall,
                       e.context_precision_llm, e.context_recall_llm,
                       e.folder_id, e.created_at
                FROM message_evaluations e
                JOIN messages m ON m.id = e.message_id
                JOIN sessions s ON s.session_id = m.session_id
                WHERE 1 = 1 {owner_filter}
                ORDER BY e.created_at DESC
                """,
                params,
            ).fetchall()
        return [
            {
                "message_id": row["message_id"],
                "faithfulness": row["faithfulness"],
                "answer_relevancy": row["answer_relevancy"],
                "context_precision": row["context_precision"],
                "context_recall": row["context_recall"],
                "context_precision_llm": row["context_precision_llm"],
                "context_recall_llm": row["context_recall_llm"],
                "folder_id": row["folder_id"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def save_snapshot(
        self,
        snapshot_type: str,
        metric_name: str,
        metric_value: float | None,
        total_questions: int,
        owner_user_id: str | None = None,
    ) -> None:
        """Save a metrics snapshot for trend history."""
        from uuid import uuid4

        now = _now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_snapshots
                    (snapshot_id, snapshot_type, metric_name,
                     metric_value, total_questions, created_at, owner_user_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid4()),
                    snapshot_type,
                    metric_name,
                    metric_value,
                    total_questions,
                    now,
                    owner_user_id,
                ),
            )
            conn.commit()

    def get_snapshots(
        self,
        metric_name: str | None = None,
        limit: int = 50,
        owner_user_id: str | None = None,
    ) -> list[dict]:
        """Get evaluation snapshots, optionally filtered by metric name."""
        with self._connect() as conn:
            if metric_name and owner_user_id is not None:
                rows = conn.execute(
                    """
                    SELECT snapshot_id, snapshot_type, metric_name,
                           metric_value, total_questions, created_at
                    FROM evaluation_snapshots
                    WHERE metric_name = ? AND owner_user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (metric_name, owner_user_id, limit),
                ).fetchall()
            elif metric_name:
                rows = conn.execute(
                    """
                    SELECT snapshot_id, snapshot_type, metric_name,
                           metric_value, total_questions, created_at
                    FROM evaluation_snapshots
                    WHERE metric_name = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (metric_name, limit),
                ).fetchall()
            elif owner_user_id is not None:
                rows = conn.execute(
                    """
                    SELECT snapshot_id, snapshot_type, metric_name,
                           metric_value, total_questions, created_at
                    FROM evaluation_snapshots
                    WHERE owner_user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (owner_user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT snapshot_id, snapshot_type, metric_name,
                           metric_value, total_questions, created_at
                    FROM evaluation_snapshots
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [
            {
                "snapshot_id": row["snapshot_id"],
                "snapshot_type": row["snapshot_type"],
                "metric_name": row["metric_name"],
                "metric_value": row["metric_value"],
                "total_questions": row["total_questions"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_evaluations_by_source(
        self,
        owner_user_id: str | None = None,
    ) -> list[dict]:
        """Get evaluation metrics grouped by document source."""
        owner_filter = ""
        params: tuple = ()
        if owner_user_id is not None:
            owner_filter = "AND s.owner_user_id = ?"
            params = (owner_user_id,)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT e.source,
                       COUNT(*) as message_count,
                       AVG(e.faithfulness) as avg_faithfulness,
                       AVG(e.answer_relevancy) as avg_answer_relevancy,
                       AVG(e.context_precision_llm) as avg_context_precision_llm,
                       AVG(e.context_recall_llm) as avg_context_recall_llm,
                       AVG(e.latency_ms) as avg_latency_ms
                FROM message_evaluations e
                JOIN messages m ON m.id = e.message_id
                JOIN sessions s ON s.session_id = m.session_id
                WHERE e.source IS NOT NULL {owner_filter}
                GROUP BY e.source
                ORDER BY avg_faithfulness DESC
                """,
                params,
            ).fetchall()
        return [
            {
                "source": row["source"],
                "message_count": row["message_count"],
                "faithfulness": row["avg_faithfulness"],
                "answer_relevancy": row["avg_answer_relevancy"],
                "context_precision": row["avg_context_precision_llm"],
                "context_recall": row["avg_context_recall_llm"],
                "latency_ms": row["avg_latency_ms"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Folder Management
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_unique_folder_name(
        conn: sqlite3.Connection,
        folder_name: str,
        excluding_folder_id: str | None = None,
        owner_user_id: str | None = None,
    ) -> str:
        normalized_name = folder_name.strip()
        if not normalized_name:
            raise ValueError("Folder name cannot be empty.")

        if owner_user_id is None:
            folders = conn.execute(
                """
                SELECT folder_id, folder_name FROM document_folders
                WHERE owner_user_id IS NULL
                """
            ).fetchall()
        else:
            folders = conn.execute(
                """
                SELECT folder_id, folder_name FROM document_folders
                WHERE owner_user_id = ?
                """,
                (owner_user_id,),
            ).fetchall()
        if any(
            row["folder_id"] != excluding_folder_id
            and row["folder_name"].strip().casefold() == normalized_name.casefold()
            for row in folders
        ):
            raise ValueError("A folder with this name already exists.")

        return normalized_name

    def create_folder(
        self,
        folder_name: str,
        parent_folder_id: str | None = None,
        color: str = "#3b82f6",
        owner_user_id: str | None = None,
    ) -> str:
        """Create a new folder. Returns the folder_id."""
        from uuid import uuid4

        folder_id = str(uuid4())
        now = _now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            folder_name = self._normalize_unique_folder_name(
                conn,
                folder_name,
                owner_user_id=owner_user_id,
            )
            if parent_folder_id is not None:
                parent = conn.execute(
                    """
                    SELECT 1 FROM document_folders
                    WHERE folder_id = ? AND owner_user_id IS ?
                    """,
                    (parent_folder_id, owner_user_id),
                ).fetchone()
                if parent is None:
                    raise ValueError("Parent folder not found.")
            conn.execute(
                """
                INSERT INTO document_folders
                    (folder_id, folder_name, parent_folder_id, color, created_at,
                     owner_user_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    folder_id,
                    folder_name,
                    parent_folder_id,
                    color,
                    now,
                    owner_user_id,
                ),
            )
            conn.commit()
        return folder_id

    def get_folders(self, owner_user_id: str | None = None) -> list[dict]:
        """Get all folders as a flat list."""
        with self._connect() as conn:
            query = """
                SELECT folder_id, folder_name, parent_folder_id, color, created_at
                FROM document_folders
            """
            params: tuple = ()
            if owner_user_id is not None:
                query += " WHERE owner_user_id = ?"
                params = (owner_user_id,)
            query += " ORDER BY folder_name ASC"
            rows = conn.execute(query, params).fetchall()
        return [
            {
                "folder_id": row["folder_id"],
                "folder_name": row["folder_name"],
                "parent_folder_id": row["parent_folder_id"],
                "color": row["color"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def update_folder(
        self,
        folder_id: str,
        folder_name: str | None = None,
        parent_folder_id: str | None = None,
        color: str | None = None,
        owner_user_id: str | None = None,
    ) -> bool:
        """Update folder properties. Returns True if updated."""
        updates = []
        params = []
        if folder_name is not None:
            updates.append("folder_name = ?")
            params.append(folder_name)
        if parent_folder_id is not None:
            updates.append("parent_folder_id = ?")
            params.append(parent_folder_id)
        if color is not None:
            updates.append("color = ?")
            params.append(color)

        if not updates:
            return False

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            owner_clause = (
                " AND owner_user_id IS ?"
                if owner_user_id is None
                else " AND owner_user_id = ?"
            )
            folder_params = (
                (folder_id, owner_user_id)
                if owner_user_id is not None
                else (folder_id, None)
            )
            if (
                conn.execute(
                    f"SELECT 1 FROM document_folders WHERE folder_id = ?{owner_clause}",
                    folder_params,
                ).fetchone()
                is None
            ):
                conn.rollback()
                return False
            if parent_folder_id is not None:
                parent = conn.execute(
                    """
                    SELECT 1 FROM document_folders
                    WHERE folder_id = ? AND owner_user_id IS ?
                    """,
                    (parent_folder_id, owner_user_id),
                ).fetchone()
                if parent is None:
                    raise ValueError("Parent folder not found.")
            if folder_name is not None:
                folder_name = self._normalize_unique_folder_name(
                    conn,
                    folder_name,
                    excluding_folder_id=folder_id,
                    owner_user_id=owner_user_id,
                )
                params[0] = folder_name
            params.extend(folder_params)
            conn.execute(
                f"""
                UPDATE document_folders
                SET {", ".join(updates)}
                WHERE folder_id = ?{owner_clause}
                """,
                params,
            )
            conn.commit()
        return True

    def delete_folder(
        self,
        folder_id: str,
        owner_user_id: str | None = None,
    ) -> dict:
        """Delete a folder record while preserving its child folders."""
        with self._connect() as conn:
            owner_clause = (
                " AND owner_user_id IS ?"
                if owner_user_id is None
                else " AND owner_user_id = ?"
            )
            folder_params = (
                (folder_id, owner_user_id)
                if owner_user_id is not None
                else (folder_id, None)
            )
            if (
                conn.execute(
                    f"SELECT 1 FROM document_folders WHERE folder_id = ?{owner_clause}",
                    folder_params,
                ).fetchone()
                is None
            ):
                return {"folder_id": None}
            conn.execute(
                """
                UPDATE message_evaluations SET folder_id = NULL
                WHERE folder_id = ?
                """,
                (folder_id,),
            )

            # Delete child folders (set their parent to null)
            conn.execute(
                """
                UPDATE document_folders SET parent_folder_id = NULL
                WHERE parent_folder_id = ? AND owner_user_id IS ?
                """,
                (folder_id, owner_user_id),
            )

            # Delete the folder itself
            conn.execute(
                f"DELETE FROM document_folders WHERE folder_id = ?{owner_clause}",
                folder_params,
            )
            conn.commit()

        return {"folder_id": folder_id}

    def get_folders_tree(self, owner_user_id: str | None = None) -> list[dict]:
        """Get folders as a nested tree structure."""
        folders = self.get_folders(owner_user_id)
        folder_map = {}
        root_folders = []

        for f in folders:
            f["children"] = []
            folder_map[f["folder_id"]] = f

        for f in folders:
            if f["parent_folder_id"] and f["parent_folder_id"] in folder_map:
                folder_map[f["parent_folder_id"]]["children"].append(f)
            else:
                root_folders.append(f)

        return root_folders

    def get_cached_evaluation(self, cache_key: str) -> dict | None:
        """Get cached evaluation results by cache key."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT cache_key, question_hash, faithfulness,
                       answer_relevancy, context_precision, context_recall,
                       context_precision_llm, context_recall_llm,
                       created_at, hit_count
                FROM evaluation_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "cache_key": row["cache_key"],
            "question_hash": row["question_hash"],
            "faithfulness": row["faithfulness"],
            "answer_relevancy": row["answer_relevancy"],
            "context_precision": row["context_precision"],
            "context_recall": row["context_recall"],
            "context_precision_llm": row["context_precision_llm"],
            "context_recall_llm": row["context_recall_llm"],
            "created_at": row["created_at"],
            "hit_count": row["hit_count"],
        }

    def save_cached_evaluation(
        self,
        cache_key: str,
        question_hash: str,
        faithfulness: float | None,
        answer_relevancy: float | None,
        context_precision: float | None,
        context_recall: float | None,
        context_precision_llm: float | None,
        context_recall_llm: float | None,
    ) -> None:
        """Save or update cached evaluation results."""

        now = _now()
        with self._connect() as conn:
            # Try to insert; if key exists, update hit_count and values
            existing = conn.execute(
                "SELECT cache_key FROM evaluation_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE evaluation_cache
                    SET hit_count = hit_count + 1,
                        faithfulness = COALESCE(?, faithfulness),
                        answer_relevancy = COALESCE(?, answer_relevancy),
                        context_precision = COALESCE(?, context_precision),
                        context_recall = COALESCE(?, context_recall),
                        context_precision_llm = COALESCE(?, context_precision_llm),
                        context_recall_llm = COALESCE(?, context_recall_llm),
                        created_at = ?
                    WHERE cache_key = ?
                    """,
                    (
                        faithfulness,
                        answer_relevancy,
                        context_precision,
                        context_recall,
                        context_precision_llm,
                        context_recall_llm,
                        now,
                        cache_key,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO evaluation_cache
                        (cache_key, question_hash, faithfulness,
                         answer_relevancy, context_precision, context_recall,
                         context_precision_llm, context_recall_llm,
                         created_at, hit_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        cache_key,
                        question_hash,
                        faithfulness,
                        answer_relevancy,
                        context_precision,
                        context_recall,
                        context_precision_llm,
                        context_recall_llm,
                        now,
                    ),
                )
            conn.commit()

    def clear_cache(self) -> int:
        """Clear all cached evaluations. Returns number of rows deleted."""
        with self._connect() as conn:
            result = conn.execute("DELETE FROM evaluation_cache")
            conn.commit()
            return result.rowcount

    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM evaluation_cache").fetchone()[0]
            total_hits = (
                conn.execute("SELECT SUM(hit_count) FROM evaluation_cache").fetchone()[
                    0
                ]
                or 0
            )
            cached_questions = conn.execute(
                "SELECT COUNT(DISTINCT question_hash) FROM evaluation_cache"
            ).fetchone()[0]
        return {
            "total_entries": total,
            "total_hits": total_hits,
            "cached_questions": cached_questions,
        }

    @staticmethod
    def _generate_id() -> str:
        import uuid

        return str(uuid.uuid4())
