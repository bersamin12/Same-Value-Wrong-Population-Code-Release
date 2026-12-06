"""Shared last-occurrence deduplication helper for guidelines that restate
numbered recommendations in an upfront summary and again in detailed body sections.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable


def dedupe_parents_by_key(
    parents: list[dict],
    key_fn: Callable[[dict], str | None],
) -> tuple[list[dict], dict[str, int]]:
    """Keep only the last-occurring parent per key (in document order),
    marking it metadata['dedup_status'] = 'canonical'. Parents for which
    key_fn returns None (e.g. front matter, appendix sections) are always
    kept unchanged -- they're not part of the recommendation-dedup problem.

    Returns (deduped_parents, drop_counts) where drop_counts maps key ->
    number of earlier duplicate occurrences dropped, for --dry-run
    reporting.
    """
    order = {id(p): i for i, p in enumerate(parents)}

    keyed: dict[str, list[dict]] = defaultdict(list)
    unkeyed: list[dict] = []
    for p in parents:
        k = key_fn(p)
        if k is None:
            unkeyed.append(p)
        else:
            keyed[k].append(p)

    result = list(unkeyed)
    drop_counts: dict[str, int] = {}
    for k, group in keyed.items():
        canonical = group[-1]
        canonical['metadata']['dedup_status'] = 'canonical'
        result.append(canonical)
        if len(group) > 1:
            drop_counts[k] = len(group) - 1

    result.sort(key=lambda p: order[id(p)])
    return result, drop_counts
