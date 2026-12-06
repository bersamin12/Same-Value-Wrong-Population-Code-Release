"""Scoring and agreement functions from the frozen study code."""

from __future__ import annotations

from collections import Counter



def fleiss(table: list[list[str]]) -> float | None:
    """Fleiss' kappa over items that every rater answered (equal raters per item)."""
    rows = [r for r in table if all(x is not None for x in r)]
    if not rows:
        return None
    m = len(rows[0])
    if m < 2:
        return None
    cats = sorted({x for r in rows for x in r})
    n = len(rows)
    p_j = {c: sum(r.count(c) for r in rows) / (n * m) for c in cats}
    p_i = [(sum(r.count(c) ** 2 for c in cats) - m) / (m * (m - 1)) for r in rows]
    pbar, pe = sum(p_i) / n, sum(v * v for v in p_j.values())
    return round((pbar - pe) / (1 - pe), 4) if pe < 1 else 1.0



def majority(answers: list) -> tuple[str | None, str]:
    got = [a for a in answers if a is not None]
    if not got:
        return None, "no answers"
    top, n = Counter(got).most_common(1)[0]
    if n >= 2 and list(Counter(got).values()).count(n) == 1:
        return top, ("" if n == len(answers) else "majority")
    if len(got) < len(answers):
        return None, "split with a missing rating"
    return None, "no majority (all different)"



def retention(tx: str | None, fx: str | None) -> bool | None:
    """Apply the v9 retention rule to the target and foil labels.

    Keep a decision when the target applies and the foil is ruled out or
    unestablished. Return None when either label is missing or unresolved.
    """
    if tx is None or fx is None or "UNRESOLVED" in (tx, fx):
        return None
    return tx == "applies" and fx in ("ruled_out", "not_established")



def _cohen(pairs: list, rounded: bool = False) -> float | None:
    """Compute Cohen's kappa for paired ratings, with optional rounding.

    Return None if there are no pairs or if expected agreement is 1.
    """
    n = len(pairs)
    if not n:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    labels = {x for ab in pairs for x in ab}
    pe = sum((sum(1 for a, _ in pairs if a == lb) / n) * (sum(1 for _, b in pairs if b == lb) / n) for lb in labels)
    if pe >= 1:
        return None
    k = (po - pe) / (1 - pe)
    return round(k, 4) if rounded else k



def set_f1(s: set, g: set) -> float:
    if not s and not g:
        return 1.0
    tp = len(s & g)
    return 0.0 if not tp else round(2 * tp / (len(s) + len(g)), 4)
