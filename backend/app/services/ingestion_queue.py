import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress

from starlette.concurrency import run_in_threadpool

from backend.app.memory import ChatMemory

logger = logging.getLogger(__name__)


class IngestionQueue:
    """Serialize persisted document-indexing jobs in the background."""

    def __init__(
        self,
        memory: ChatMemory,
        processor: Callable[[dict], Awaitable[None]],
    ) -> None:
        self._memory = memory
        self._processor = processor
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._worker_task is not None:
            return

        queued_upload_ids = await run_in_threadpool(
            self._memory.requeue_interrupted_ingestion_jobs
        )
        for upload_id in queued_upload_ids:
            self._queue.put_nowait(upload_id)

        self._worker_task = asyncio.create_task(self._run())

    def enqueue(self, upload_id: str) -> None:
        if self._worker_task is None or self._worker_task.done():
            raise RuntimeError("Document ingestion queue is not running.")
        self._queue.put_nowait(upload_id)

    async def stop(self) -> None:
        if self._worker_task is None:
            return

        self._worker_task.cancel()
        with suppress(asyncio.CancelledError):
            await self._worker_task
        self._worker_task = None

    async def _run(self) -> None:
        while True:
            upload_id = await self._queue.get()
            try:
                job = await run_in_threadpool(
                    self._memory.claim_ingestion_job,
                    upload_id,
                )
                if job is not None:
                    await self._processor(job)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unexpected ingestion worker failure.")
                try:
                    await run_in_threadpool(
                        self._memory.update_ingestion_job,
                        upload_id,
                        {
                            "status": "failed",
                            "stage": "failed",
                            "error": str(exc),
                        },
                    )
                except Exception:
                    logger.exception(
                        "Unable to persist ingestion worker failure for %s.",
                        upload_id,
                    )
            finally:
                self._queue.task_done()
