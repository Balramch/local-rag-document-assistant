#!/usr/bin/env python3
"""
Populate message_evaluations table by evaluating existing messages.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

# Add backend directory to path
backend_dir = str(Path(__file__).resolve().parents[1] / "backend")
sys.path.insert(0, backend_dir)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Now import: backend/app/services/evaluation_service
from datetime import UTC

from backend.app.services.evaluation_service import evaluate_message
from src.ingestion import DocumentIngestion

DB_PATH = Path("chat_history.db")


def main():
    print("=" * 60)
    print("POPULATING MESSAGE EVALUATIONS")
    print("=" * 60)

    # Step 1: Read all messages from the database
    print("\n[INFO] Reading messages from database...")
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()

    cursor.execute("""
        SELECT m.id, m.session_id, m.role, m.content, m.created_at
        FROM messages m
        ORDER BY m.created_at
    """)

    messages = cursor.fetchall()
    print(f"[INFO] Found {len(messages)} messages total")

    # Get messages without evaluations
    cursor.execute("""
        SELECT m.id, m.session_id, m.role, m.content, m.created_at
        FROM messages m
        LEFT JOIN message_evaluations e ON m.id = e.message_id
        WHERE e.message_id IS NULL
        ORDER BY m.created_at
    """)

    messages_no_eval = cursor.fetchall()
    print(f"[INFO] {len(messages_no_eval)} messages need evaluation")

    if not messages_no_eval:
        print("[INFO] All messages already have evaluations. Nothing to do.")
        conn.close()
        return 0

    # Step 2: Initialize vector store for retrieval
    print("\n[INFO] Initializing vector store for retrieval...")
    ingestion = DocumentIngestion()
    result = ingestion.run()
    vector_store = result["vector_store"]
    print(f"[INFO] Vector store ready with {result['processed']} documents")

    # Step 3: Evaluate each message without evaluation
    evaluated = 0
    failed = 0

    for msg_id, session_id, role, content, created_at in messages_no_eval:
        print(
            f"\n[{evaluated + failed + 1}/{len(messages_no_eval)}] Evaluating msg {msg_id[:8]}...",
            end=" ",
        )

        try:
            if role == "user":
                # User message - skip, will be evaluated with paired assistant message
                print("(skipping user message)")
                failed += 1
                continue

            # Assistant message - evaluate using its content as the answer
            question = content

            # Re-run retrieval to get contexts
            results = vector_store.similarity_search_with_relevance_scores(
                query=question, k=4
            )
            contexts = [doc.page_content for doc, score in results if score >= 0.20]

            if not contexts:
                print("(no contexts found)")
                failed += 1
                continue

            # Evaluate the message using the evaluation service
            evaluation_scores = evaluate_message(
                question=question,
                response=question,
                contexts=contexts,
            )

            # Save to database directly using sqlite3
            from datetime import datetime

            created_at_ts = datetime.now(UTC).isoformat()

            cursor.execute(
                """
                INSERT OR REPLACE INTO message_evaluations 
                (message_id, faithfulness, answer_relevancy, 
                 context_precision, context_recall, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    msg_id,
                    evaluation_scores.get("faithfulness"),
                    evaluation_scores.get("answer_relevancy"),
                    evaluation_scores.get("context_precision"),
                    evaluation_scores.get("context_recall"),
                    None,  # latency_ms
                    created_at_ts,
                ),
            )

            conn.commit()

            print(
                f"faithfulness={evaluation_scores.get('faithfulness', 'N/A'):.2f}, "
                f"answer_rerelavancy={evaluation_scores.get('answer_relevancy', 'N/A'):.2f}"
            )
            evaluated += 1

        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: {exc}")
            import traceback

            traceback.print_exc()
            failed += 1

    # Step 4: Verify
    print("\n\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)

    cursor.execute("""
        SELECT COUNT(*) as total,
               COUNT(e.message_id) as evaluated
        FROM messages m
        LEFT JOIN message_evaluations e ON m.id = e.message_id
    """)
    row = cursor.fetchone()
    print(f"Total messages: {row[0]}")
    print(f"Messages with evaluations: {row[1]}")
    print(f"Coverage: {row[1] / row[0] * 100:.1f}%")

    # Show sample evaluations
    cursor.execute("""
        SELECT m.content, e.faithfulness, e.answer_relevancy
        FROM messages m
        JOIN message_evaluations e ON m.id = e.message_id
        LIMIT 3
    """)
    print("\nSample evaluations:")
    for content, faith, relev in cursor.fetchall():
        print(f"  Faithfulness: {faith}, Answer Relevancy: {relev}")
        print(f"  Question: {content[:60]}...")

    conn.close()
    print("\n[DONE]")


if __name__ == "__main__":
    main()
