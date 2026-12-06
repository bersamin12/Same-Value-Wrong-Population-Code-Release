#!/usr/bin/env python3
"""Read recommendation units, vector results, and run fingerprints from Neo4j.

The corpus-construction client can embed queries against its configured
endpoint. For the action evaluation, action_reader.py uses the frozen query
vectors and the local recommendation sidecar from embed_local.py.
"""
from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv(".env")

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "neo4j")

# `db.index.vector.queryNodes` is deprecated in favour of `SEARCH`; Neo4j emits one WARNING per
# query. The server version is pinned in `graph_fingerprint()` so the migration stays traceable.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

EMBED_MODEL = "qwen/qwen3-embedding-8b"
EMBED_DIM = 4096


def get_driver():
    """Open a Neo4j bolt driver. The caller closes it."""
    from neo4j import GraphDatabase

    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def get_embed_client():
    """Open the corpus-construction embedding client using the key from the environment."""
    from openai import OpenAI

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (needed for embeddings).")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


# A bare recommendation line can be too thin to rank; the unit is the recommendation text plus
# its HAS_CHUNK supporting text when present.
_REC_FIELDS = """
    r.id                      AS node_id,
    r.text                    AS text,
    r.rec_number              AS rec_number,
    r.section_title           AS section_title,
    r.node_kind               AS node_kind,
    r.class_of_recommendation AS class_of_recommendation,
    r.evidence_grade          AS evidence_grade,
    r.grade_raw               AS grade_raw,
    r.grading_system          AS grading_system,
    r.source_pages            AS source_pages,
    g.source_document         AS source_document,
    g.organization            AS organization,
    g.doc_role                AS doc_role,
    g.title                   AS guideline_title,
    g.year                    AS year,
    [(r)-[:HAS_CHUNK]->(c:Chunk) | c.text] AS chunk_texts
"""


def embed_queries(texts: list[str], client=None) -> list[list[float]]:
    """One batched call against the same EMBED_MODEL as the stored document vectors; a mismatch
    here silently degrades every score."""
    if not texts:
        return []
    client = client or get_embed_client()
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


def _dense_recs(driver, qvec, k):
    """Top-k recommendation units by cosine over the `recommendation_embedding` index."""
    rows = driver.execute_query(
        "CALL db.index.vector.queryNodes('recommendation_embedding', $k, $qvec) "
        "YIELD node AS r, score "
        "OPTIONAL MATCH (g:Guideline)-[:HAS_RECOMMENDATION]->(r) "
        f"RETURN {_REC_FIELDS}, score ORDER BY score DESC",
        k=k, qvec=qvec).records
    return [dict(r) for r in rows]


def graph_fingerprint(driver=None) -> dict:
    """Record the graph identity with run outputs so a changed ingest can be detected."""
    close = driver is None
    driver = driver or get_driver()
    try:
        one = lambda c: dict(driver.execute_query(c).records[0])  # noqa: E731
        g = one("MATCH (g:Guideline) RETURN count(g) AS n")["n"]
        r = one("MATCH (r:Recommendation) RETURN count(r) AS n")["n"]
        e = one("MATCH ()-[m:MENTIONS]->() RETURN count(m) AS n")["n"]
        ver = driver.execute_query(
            "CALL dbms.components() YIELD versions RETURN versions[0] AS v").records[0]["v"]
        docs = [rec["d"] for rec in driver.execute_query(
            "MATCH (g:Guideline) RETURN g.source_document AS d ORDER BY d").records]
        fp = hashlib.sha256("\n".join(str(d) for d in docs).encode()).hexdigest()[:16]
        return {"guidelines": g, "recommendations": r, "mentions": e,
                "embed_model": EMBED_MODEL, "dim": EMBED_DIM,
                "neo4j_version": ver, "fingerprint": fp,
                "retrieved_at": datetime.now(timezone.utc).isoformat()}
    finally:
        if close:
            driver.close()
