"""Query Expansion for improved retrieval recall.

Generates multiple query variants from a user question using
deterministic, LLM-free techniques (keyword expansion, synonym
paraphrasing, and question reformulation). Each variant is retrieved
separately and results are fused via Reciprocal Rank Fusion (RRF).

This improves recall for questions that don't exactly match document
wording, without requiring an LLM call at query time.
"""

from __future__ import annotations

import re
from typing import Any


def expand_query(question: str, num_variants: int = 3) -> list[str]:
    """Generate expanded query variants from a user question.

    Returns a list starting with the original question, followed by
    up to ``num_variants`` expanded variants. All variants are
    deterministic (no LLM required).

    Techniques used:
      * Keyword expansion — append domain terms inferred from question words
      * Question reformulation — convert "what is X" → "X definition overview"
      * Synonym/related-term injection — common technical term pairs
    """
    if not question or not question.strip():
        return [question]

    variants = [question.strip()]
    q = question.strip()

    # --- Technique 1: Question reformulation patterns ---
    reformulations = _reformulate_question(q)
    variants.extend(reformulations)

    # --- Technique 2: Keyword expansion ---
    expanded = _expand_keywords(q)
    if expanded != q:
        variants.append(expanded)

    # --- Technique 3: Related-term injection ---
    related = _inject_related_terms(q)
    if related != q:
        variants.append(related)

    # Deduplicate while preserving order, cap at num_variants + 1 (original).
    seen: set[str] = set()
    unique: list[str] = []
    for variant in variants:
        key = variant.lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(variant)
        if len(unique) >= num_variants + 1:
            break

    return unique


def _reformulate_question(q: str) -> list[str]:
    """Reformulate common question patterns into keyword-focused variants."""
    variants = []
    q_lower = q.lower().strip()

    # "What is X?" → "X overview definition explanation"
    m = re.match(r"^what (?:is|are) (.+?)\??$", q_lower)
    if m:
        topic = m.group(1).strip()
        variants.append(f"{topic} overview definition explanation")
        variants.append(f"{topic} details meaning")

    # "How do I X?" → "X procedure steps guide instructions"
    m = re.match(r"^how (?:do|can) i (.+?)\??$", q_lower)
    if m:
        action = m.group(1).strip()
        variants.append(f"{action} procedure steps guide")
        variants.append(f"{action} instructions how to")

    # "Why X?" → "X reason cause explanation rationale"
    m = re.match(r"^why (.+?)\??$", q_lower)
    if m:
        topic = m.group(1).strip()
        variants.append(f"{topic} reason cause explanation rationale")

    # "Compare X and Y" → "X Y differences comparison"
    m = re.match(r"^compare (.+) and (.+)\??$", q_lower)
    if m:
        a, b = m.group(1).strip(), m.group(2).strip()
        variants.append(f"{a} {b} differences comparison")
        variants.append(f"{a} versus {b} distinction")

    # "X vs Y" → "X Y comparison differences"
    m = re.match(r"^(.+) vs (.+)\??$", q_lower)
    if m:
        a, b = m.group(1).strip(), m.group(2).strip()
        variants.append(f"{a} {b} comparison differences")
        variants.append(f"{a} versus {b} distinction")

    return variants[:2]  # Limit reformulations to avoid explosion


def _expand_keywords(q: str) -> str:
    """Append domain-specific keywords inferred from question content."""
    q_lower = q.lower()

    keyword_map = {
        "policy": ["policy", "guideline", "rule", "regulation", "compliance"],
        "procedure": ["procedure", "process", "workflow", "steps"],
        "remote work": ["remote work", "work from home", "telecommuting", "WFH"],
        "vacation": ["vacation", "PTO", "leave", "time off", "holiday"],
        "expense": ["expense", "reimbursement", "claim", "receipt"],
        "security": ["security", "data protection", "encryption", "access control"],
        "onboarding": ["onboarding", "orientation", "new hire", "getting started"],
        "performance": ["performance", "review", "appraisal", "evaluation"],
        "it support": ["it support", "help desk", "technical support", "technology"],
        "software": ["software", "application", "license", "installation"],
        "document": ["document", "file", "handbook", "manual", "guide"],
        "employee": ["employee", "staff", "personnel", "worker"],
    }

    appended_terms: list[str] = []
    for key, terms in keyword_map.items():
        if key in q_lower:
            for term in terms:
                if term not in q_lower:
                    appended_terms.append(term)

    if appended_terms:
        return f"{q} {' '.join(appended_terms[:4])}"

    return q


def _inject_related_terms(q: str) -> str:
    """Inject common technical/business related terms."""
    q_lower = q.lower()

    related_map = {
        "api": ["endpoint", "integration", "rest", "webhook"],
        "database": ["db", "sql", "query", "schema", "table"],
        "server": ["host", "instance", "deployment", "infrastructure"],
        "user": ["account", "profile", "authentication", "login"],
        "file": ["upload", "download", "attachment", "document"],
        "email": ["mail", "notification", "message", "communication"],
        "report": ["analytics", "dashboard", "metrics", "statistics"],
        "policy": ["compliance", "standard", "requirement", "mandate"],
    }

    appended: list[str] = []
    for key, terms in related_map.items():
        if key in q_lower:
            for term in terms:
                if term not in q_lower:
                    appended.append(term)

    if appended:
        return f"{q} {' '.join(appended[:4])}"

    return q


def reciprocal_rank_fusion(
    result_lists: list[list[Any]],
    rrf_k: int = 60,
) -> list[Any]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion.

    Each result list should contain documents (or any hashable items).
    Items are identified by their object identity (id()) or by a
    ``_chroma_id`` metadata field if present.

    Returns a deduplicated list sorted by RRF score descending.
    """
    ranks: dict[Any, dict] = {}

    for result_list in result_lists:
        for rank, item in enumerate(result_list, start=1):
            # Determine a stable key for the item.
            key = None
            if hasattr(item, "metadata") and item.metadata:
                key = item.metadata.get("_chroma_id")
            if key is None:
                key = id(item)

            if key not in ranks:
                ranks[key] = {"item": item, "rrf_score": 0.0}

            ranks[key]["rrf_score"] += 1.0 / (rrf_k + rank)

    # Sort by RRF score descending.
    fused = sorted(ranks.values(), key=lambda entry: entry["rrf_score"], reverse=True)

    return [entry["item"] for entry in fused]


def multi_query_retrieve(
    vector_store: Any,
    question: str,
    k: int = 8,
    fetch_k: int = 40,
    filter_conditions: dict | None = None,
    search_mode: str = "mmr",
    num_variants: int = 3,
    mmr_lambda: float = 0.5,
    hybrid_search_fn: Any = None,
) -> list:
    """Retrieve using multiple expanded queries and fuse via RRF.

    Retrieves documents for the original question and each expanded
    variant, then fuses all result lists via Reciprocal Rank Fusion.

    Parameters:
        vector_store — ChromaDB vector store (used for MMR and similarity).
        hybrid_search_fn — optional callable ``hybrid_search_fn(question, k,
            vector_k, bm25_k, filter_conditions)`` used when search_mode is
            "hybrid". If not provided, falls back to MMR.

    Returns the top-k fused documents.
    """
    variants = expand_query(question, num_variants=num_variants)

    result_lists: list[list] = []

    for variant in variants:
        if search_mode == "hybrid" and hybrid_search_fn is not None:
            docs = hybrid_search_fn(
                question=variant,
                k=k,
                vector_k=fetch_k,
                bm25_k=fetch_k,
                filter_conditions=filter_conditions,
            )
        elif search_mode == "mmr":
            docs = vector_store.max_marginal_relevance_search(
                query=variant,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=mmr_lambda,
                **({"filter": filter_conditions} if filter_conditions else {}),
            )
        else:  # similarity
            results = vector_store.similarity_search_with_relevance_scores(
                query=variant,
                k=k,
                **({"filter": filter_conditions} if filter_conditions else {}),
            )
            docs = [doc for doc, score in results if score >= 0.20]

        result_lists.append(docs)

    fused = reciprocal_rank_fusion(result_lists)

    return fused[:k]
