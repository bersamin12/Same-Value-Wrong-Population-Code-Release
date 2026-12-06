"""Split oversized parent nodes into token-bounded children.

The same chunker works across document layouts. Batch callers supply
the encoder and size limits and reuse them across files.
"""
from __future__ import annotations

import re
import uuid

CHUNK_TARGET = 384   # target tokens per child chunk (midpoint of 256-512)
CHUNK_OVERLAP = 50   # token overlap carried into the next child chunk
CHUNK_MIN = 256      # minimum tokens per child chunk
CHUNK_MAX = 512      # maximum tokens per child chunk (tables may exceed this)


def segment_text(text: str) -> list[str]:
    """Split text into atomic segments: a contiguous block of Markdown table
    rows is one segment (never split mid-table); everything else is split
    into sentences."""
    segments: list[str] = []
    table_buffer: list[str] = []

    def flush_table():
        if table_buffer:
            segments.append('\n'.join(table_buffer))
            table_buffer.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('|'):
            table_buffer.append(line)
        else:
            flush_table()
            sentences = re.split(r'(?<=[.!?])\s+', line)
            segments.extend(s for s in sentences if s.strip())
    flush_table()
    return [s for s in segments if s.strip()]


def chunk_parent(
    parent: dict,
    encoder,
    chunk_overlap: int = CHUNK_OVERLAP,
    chunk_max: int = CHUNK_MAX,
) -> list[dict]:
    """Return a list of child node dicts for the given parent node dict.

    `parent` must have the shape {node_id, node_type, text, metadata: {...}}
    (see pipelines.common.schema.Node.to_dict()). Child metadata inherits
    every field from the parent's metadata (organization, template,
    section_title, rec_number, node_kind, and the grading fields, so a
    child evidence chunk is traceable back to its recommendation's grade
    without a join) except char_count/token_count (recomputed per child)
    and the child-only fields parent_id/chunk_index/oversized.
    """
    segments = segment_text(parent['text'])
    children: list[dict] = []

    buffer_text = ""
    buffer_tokens: list[int] = []
    chunk_index = 0

    def make_child_metadata(text: str, tok_count: int, oversized: bool = False) -> dict:
        meta = dict(parent['metadata'])
        meta['parent_id'] = parent['node_id']
        meta['chunk_index'] = chunk_index
        meta['char_count'] = len(text)
        meta['token_count'] = tok_count
        meta['oversized'] = oversized
        return meta

    def flush_chunk(carry_overlap: bool = True):
        nonlocal buffer_text, buffer_tokens, chunk_index
        if not buffer_text.strip():
            return
        final_text = buffer_text.strip()
        children.append({
            'node_id': str(uuid.uuid4()),
            'node_type': 'child',
            'text': final_text,
            'metadata': make_child_metadata(final_text, len(buffer_tokens)),
        })
        chunk_index += 1
        if carry_overlap and len(buffer_tokens) > chunk_overlap:
            overlap_str = encoder.decode(buffer_tokens[-chunk_overlap:])
            buffer_text = overlap_str
            buffer_tokens = encoder.encode(overlap_str)
        else:
            buffer_text = ""
            buffer_tokens = []

    for seg in segments:
        seg_tokens = encoder.encode(seg)

        # A single segment that exceeds chunk_max (e.g. a large table) ->
        # flush the current buffer first, then emit the segment as its own chunk.
        if len(seg_tokens) > chunk_max:
            flush_chunk(carry_overlap=True)
            seg_stripped = seg.strip()
            children.append({
                'node_id': str(uuid.uuid4()),
                'node_type': 'child',
                'text': seg_stripped,
                'metadata': make_child_metadata(seg_stripped, len(seg_tokens), oversized=True),
            })
            chunk_index += 1
            buffer_text = ""
            buffer_tokens = []
            continue

        # Adding this segment would breach chunk_max -> flush first
        if len(buffer_tokens) + len(seg_tokens) > chunk_max:
            flush_chunk(carry_overlap=True)

        buffer_text = (buffer_text + "\n" + seg).lstrip()
        buffer_tokens = encoder.encode(buffer_text)

    flush_chunk(carry_overlap=False)  # emit the final partial chunk
    return children
