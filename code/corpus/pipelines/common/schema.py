"""Define the node and metadata shape used by the guideline parsers.

Every parser emits this structure for downstream loaders. A node with
no grade leaves class_of_recommendation, evidence_grade, grade_raw,
and grading_system set to None.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional


@dataclass
class NodeMetadata:
    source_document: str
    organization: str
    template: str
    section_title: str
    rec_number: Optional[str] = None
    node_kind: Optional[str] = None
    class_of_recommendation: Optional[str] = None
    evidence_grade: Optional[str] = None
    grade_raw: Optional[str] = None
    grading_system: Optional[str] = None
    char_count: int = 0
    token_count: int = 0
    # child-only fields, None on parent nodes
    parent_id: Optional[str] = None
    chunk_index: Optional[int] = None
    oversized: Optional[bool] = None
    # dedup provenance ("canonical" | "duplicate_dropped" | "n/a")
    dedup_status: str = "n/a"
    # LLM-validator provenance, None on the original regex output:
    # "regex" | "llm_extracted" | "llm_added" | "llm_grade_fixed"; deterministic
    # post-passes append a suffix: "+grade_backfill" (grade_backfill.py) and
    # "+support_backfill" (supporting_backfill.py, on children whose rationale was
    # recovered from the regex baseline for a childless recommendation).
    validation_source: Optional[str] = None
    # Source page number(s) recovered from the raw <!-- page N --> markers by
    # page_backfill.py. A node spanning a page break gets a small range; None when
    # the node text could not be located in the source (e.g. reformatted tables).
    source_pages: Optional[list] = None


@dataclass
class Node:
    node_id: str
    node_type: str  # "parent" | "child"
    text: str
    metadata: NodeMetadata

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "text": self.text,
            "metadata": dataclasses.asdict(self.metadata),
        }
