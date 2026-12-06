"""Grade / class-of-recommendation string parsers, shared across org scripts.

Each parse_* function returns (class_of_recommendation, evidence_grade,
grade_raw) normalized strings, or (None, None, None) if no match. `grade_raw`
always preserves the untouched matched substring for auditability, even
though class_of_recommendation/evidence_grade are normalized.
"""
from __future__ import annotations

import re

# ─── KDIGO: trailing "(1B)" / "(2D)" style GRADE suffix ─────────────────────
KDIGO_GRADE_RE = re.compile(r'\(([12])([A-D])\)')
_KDIGO_STRENGTH = {"1": "strong", "2": "weak"}


def parse_kdigo_grade(text: str) -> tuple[str | None, str | None, str | None]:
    m = KDIGO_GRADE_RE.search(text)
    if not m:
        return None, None, None
    strength, grade = m.group(1), m.group(2)
    return _KDIGO_STRENGTH.get(strength), grade, m.group(0)


# ─── AHA/ACC: COR table column values -> normalized Class string ───────────
# NOTE (flagged in the plan): the exact literal COR strings used across all
# 33 AHA/ACC files were not exhaustively confirmed. aha_acc_table.py's
# --dry-run should dump the observed distinct COR values before relying on
# this map in production; unmapped values pass through raw (lower->title'd).
AHA_ACC_COR_MAP = {
    "1": "I", "i": "I",
    "2a": "IIa", "iia": "IIa",
    "2b": "IIb", "iib": "IIb",
    "3": "III", "iii": "III",
}


def normalize_aha_acc_cor(raw: str | None) -> str | None:
    """Normalize an AHA/ACC COR cell value to a Class numeral, preserving
    any qualifier suffix (Class 3 splits into "No Benefit"/"Harm" subtypes,
    e.g. "3: Harm" -> "III: Harm")."""
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return None
    if ':' in raw:
        prefix, _, suffix = raw.partition(':')
        mapped = AHA_ACC_COR_MAP.get(prefix.strip().lower())
        if mapped:
            return f"{mapped}:{suffix}"
        return raw
    return AHA_ACC_COR_MAP.get(raw.lower(), raw)


# ─── ESC: Class (I/IIa/IIb/III) / Level (A/B/C) table columns ───────────────
ESC_CLASS_RE = re.compile(r'^(I|IIa|IIb|III)$')
ESC_LEVEL_RE = re.compile(r'^[ABC]$')


# ─── AACE US: inline "(Strong recommendation, high certainty of evidence)" ─
AACE_GRADE_RE = re.compile(
    r'\((Strong recommendation|Conditional recommendation|Good Practice Statement|No recommendation)'
    r'(?:,\s*([a-zA-Z ]*?certainty of evidence|ungraded|insufficient evidence))?\)',
    re.IGNORECASE,
)
_AACE_STRENGTH_MAP = {
    "strong recommendation": "strong",
    "conditional recommendation": "conditional",
    "good practice statement": "good_practice_statement",
    "no recommendation": "no_recommendation",
}


def parse_aace_grade(text: str) -> tuple[str | None, str | None, str | None]:
    m = AACE_GRADE_RE.search(text)
    if not m:
        return None, None, None
    strength_raw, certainty_raw = m.group(1), m.group(2)
    class_of_rec = _AACE_STRENGTH_MAP.get(strength_raw.lower())
    if certainty_raw:
        evidence_grade = certainty_raw.strip().lower()
    elif class_of_rec == "good_practice_statement":
        evidence_grade = "ungraded"
    else:
        evidence_grade = None
    return class_of_rec, evidence_grade, m.group(0)


# ─── AACE US (older "RN." CPG format): "Grade B; Intermediate Strength of
# Evidence; BEL 2" or the shorter "(Grade B; BEL 1)" -- a completely
# different grading vocabulary than the GRADE-based strong/conditional
# phrasing above, used by AACE's earlier CPGs (pre-GRADE methodology).
# The BEL token also appears spelled out as "best evidence level (BEL) 2"
# (NAFLD guideline's first grade line) and the strength clause can be
# multi-segment; match any same-line content up to the first BEL number,
# tolerating the parenthesised "(BEL)" form. Same-line only (`[^\n]`) so it
# can't bleed across a line break in other orgs' text.
AACE_GRADE_BEL_RE = re.compile(
    r'Grade\s+([A-D])\b[^\n]*?\bBEL\)?\s*(\d)', re.IGNORECASE
)


def parse_aace_grade_bel(text: str) -> tuple[str | None, str | None, str | None]:
    m = AACE_GRADE_BEL_RE.search(text)
    if not m:
        return None, None, None
    grade, bel = m.group(1).upper(), m.group(2)
    return f"Grade {grade}", f"BEL {bel}", m.group(0)


# ─── Endocrine Society: inline numeral + certainty-symbol grade tag. Format
# varies across guidelines: pipe-separated with spaces "(2 | ⊕⊕OO)",
# pipe-separated no spaces "(1|⊕⊕⊕○)", or no pipe at all "(1⊕⊕⊕O)". The
# open-certainty symbol is inconsistently OCR'd as either the letter "O" or
# the Unicode circle "○" -- both accepted. A separate "(Ungraded Good
# Practice Statement)" form (no numeral/symbols at all) is also used.
ENDOCRINE_GRADE_RE = re.compile(r'\(([12])\s*\|?\s*(⊕[⊕O○]{3})\)')
_ENDOCRINE_STRENGTH = {"1": "strong", "2": "conditional"}
_ENDOCRINE_UNGRADED_RE = re.compile(
    r'\(Ungraded\s+(?:Good\s+Practice\s+Statement|best\s+practice\s+statement)\)',
    re.IGNORECASE,
)


def _normalize_endocrine_certainty(symbol: str) -> str:
    # GRADE 4-level certainty from a 4-circle symbol (⊕ filled, O/○ open):
    # ⊕⊕⊕⊕ high, ⊕⊕⊕O moderate, ⊕⊕OO low, ⊕OOO very low.
    open_count = symbol.count('O') + symbol.count('○')
    return {0: "high", 1: "moderate", 2: "low", 3: "very_low"}.get(open_count, symbol)


def parse_endocrine_grade(text: str) -> tuple[str | None, str | None, str | None]:
    m = ENDOCRINE_GRADE_RE.search(text)
    if m:
        strength, symbol = m.group(1), m.group(2)
        return _ENDOCRINE_STRENGTH.get(strength), _normalize_endocrine_certainty(symbol), m.group(0)
    m = _ENDOCRINE_UNGRADED_RE.search(text)
    if m:
        return "good_practice_statement", "ungraded", m.group(0)
    return None, None, None


# ─── ASE: 18 of 20 ASE corpus files publish no strength grade at all. Two do,
# and each uses its own vocabulary.
#
# (a) "ASE 2020 Stress Echo IHD" borrows the ACC/AHA scheme wholesale and prints
# it inline in parentheses. CRUCIAL: the two labels are inconsistently ordered
# in the source -- "(Class of Recommendation I; Level of Evidence B)" but also
# "(Level of evidence I, class of recommendation B)" and "(Level of Evidence
# IIa, Class of Recommendation B)". Parsing by label order therefore swaps class
# and level on roughly a third of the document. We instead capture both values
# and assign them by VALUE SHAPE: a roman numeral (I/IIa/IIb/III) can only be a
# class, a lone letter (A/B/C) can only be a level.
ASE_COR_LOE_RE = re.compile(
    r'\(\s*(?:class\s+of\s+recommendation|level\s+of\s+evidence)\s*:?\s*'
    r'([IVab]+|[A-C])\s*[;,]\s*'
    r'(?:class\s+of\s+recommendation|level\s+of\s+evidence)\s*:?\s*'
    r'([IVab]+|[A-C])\s*\)', re.IGNORECASE)
_ASE_CLASS_RE = re.compile(r'^(I|IIa|IIb|III)$')
_ASE_LEVEL_RE = re.compile(r'^[ABC]$')


def parse_ase_stress_echo_grade(text: str) -> tuple[str | None, str | None, str | None]:
    """ACC/AHA class + level as printed by ASE 2020 Stress Echo IHD, order-agnostic."""
    m = ASE_COR_LOE_RE.search(text)
    if not m:
        return None, None, None
    class_of_rec = evidence_grade = None
    for value in (m.group(1), m.group(2)):
        v = value.strip()
        # Normalize case only for the roman-numeral form ("IIa" is mixed-case by
        # design, so an upper() would turn it into "IIA" and fail the match).
        roman = v[0].upper() + v[1:].replace('A', 'a').replace('B', 'b') if len(v) > 1 else v.upper()
        if _ASE_CLASS_RE.match(roman):
            class_of_rec = roman
        elif _ASE_LEVEL_RE.match(v.upper()):
            evidence_grade = v.upper()
    if class_of_rec is None and evidence_grade is None:
        return None, None, None
    return class_of_rec, evidence_grade, m.group(0)


# (b) "ASE 2009 Valve Stenosis" defines a bespoke 3-tier scale (lines 28-32 of
# the source) and applies it as a suffix on section titles, e.g.
# "B.1.2. MVA Planimetry (Level 1 Recommendation)." Deliberately NOT mapped onto
# COR I/IIa/IIb/III: this scale's Level 3 means "not recommended for routine
# clinical practice", i.e. closest to COR III, so a numeric mapping would invert
# its clinical meaning. Note also that Table 2 of that document encoded the same
# grade as row BACKGROUND COLOUR, which did not survive PDF->Markdown conversion
# and is unrecoverable here.
ASE_LEVEL123_RE = re.compile(r'\(\s*Level\s+([123])\s+Recommendation\b[^)]*\)', re.IGNORECASE)
_ASE_LEVEL123_MEANING = {
    "1": "level_1_all_patients",
    "2": "level_2_selected_patients",
    "3": "level_3_not_routine",
}


def parse_ase_level123(text: str) -> tuple[str | None, str | None, str | None]:
    m = ASE_LEVEL123_RE.search(text)
    if not m:
        return None, None, None
    return _ASE_LEVEL123_MEANING[m.group(1)], None, m.group(0)


# ─── ADA: trailing evidence-grade letter A/B/C/E ───────────────────────────
# ADA "Standards of Care" rates the STRENGTH OF EVIDENCE (not the recommendation)
# with a single letter placed at the very end of each recommendation: A/B/C are
# evidence levels, E is expert opinion (Table 1). Anchored whole-string match so
# it only fires on an isolated rating token (e.g. the LLM's captured grade_raw
# "B" / "(B)" / "Grade B"), never on a stray capital letter inside prose.
ADA_EVIDENCE_RE = re.compile(r'^\s*\(?(?:Grade\s+|Level\s+|Evidence\s+)?([ABCE])\)?\s*$', re.IGNORECASE)


def parse_ada_grade(text: str) -> tuple[str | None, str | None, str | None]:
    """ADA evidence rating -> (None, 'A'|'B'|'C'|'E', raw). class_of_recommendation
    is None because ADA grades evidence strength, not recommendation strength."""
    m = ADA_EVIDENCE_RE.match(text or "")
    if not m:
        return None, None, None
    return None, m.group(1).upper(), m.group(0).strip()


# ─── PCOS (2023 international guideline): dual-symbol table-cell grade ───────
# Table 4 recommendation cells carry a DIAMOND run then (optionally) a space and
# a CIRCLE run, e.g. `◆◆◆ ⊕⊕⊕○`:
#   - the diamond run encodes strength of recommendation (filled ◆ = strong,
#     open ◇ = conditional)
#   - the circle run encodes certainty of evidence by the COUNT of filled ⊕
#     (1=very low … 4=high).
# Consensus Recommendations (CR) carry a strength-only cell (`◇◇◇◇`, `◆◆◆`, NO
# circle run) -- legitimately no certainty rating; Practice Points (PP) have an
# empty cell. The earlier regex required BOTH a diamond AND a circle run, so it
# silently dropped every CR and every strength-only EBR cell (the root cause of
# the ~69/132 grade coverage). This decoder handles the two runs independently.
#
# OCR is noisy: the same open circle appears as ○/〇/◊, and a few certainty runs
# are garbled (◄◄◇〇〇, ◊◊◊◇, or a stray ⊕ landing in the diamond slot). Strength
# only needs ◆ vs ◇ (◆ never appears in a circle run) so it is robust; a garbled
# circle run yields no ⊕ and is left certainty=None for the LLM safety-net to
# resolve rather than guessed. The circle run is taken as the LAST
# whitespace-separated glyph token (present only when the cell has >=2 tokens),
# which correctly ignores a stray ⊕ prefixed onto the diamond run.
_PCOS_GLYPHS = "◇◆◊◄⊕○〇●◌"
# A contiguous cluster of grade glyphs, allowing the single space between the
# diamond and circle runs. Deliberately excludes ASCII o/O so a window scan over
# prose can never match a normal word.
PCOS_GRADE_RE = re.compile(rf'[{_PCOS_GLYPHS}]+(?:\s+[{_PCOS_GLYPHS}]+)*')
_PCOS_CERTAINTY = {1: "very_low", 2: "low", 3: "moderate", 4: "high"}


def parse_pcos_grade(text: str) -> tuple[str | None, str | None, str | None]:
    """PCOS diamond/circle grade -> (strength, certainty, raw).

    Strength: filled ◆ present => "strong", else open ◇ present => "conditional".
    Certainty: count of filled ⊕ in the trailing circle-run token (only when the
    cell has a separate circle run), mapped 1→very_low … 4→high; None otherwise
    (CR/strength-only cells, or a garbled circle run with no ⊕). Returns
    (None, None, None) when no grade glyphs are present."""
    m = PCOS_GRADE_RE.search(text)
    if not m:
        return None, None, None
    raw = m.group(0)
    strength = "strong" if "◆" in raw else ("conditional" if "◇" in raw else None)
    tokens = raw.split()
    # The circle run is the last token; a single-token cell (`◇◇◇◇`) is
    # strength-only -> no certainty.
    certainty = _PCOS_CERTAINTY.get(tokens[-1].count("⊕")) if len(tokens) >= 2 else None
    return strength, certainty, raw


# ─── Generic / best-effort patterns, used only by fallback_generic.py ──────
# SIGN "(Grade B, Level 1+)" -- the level digit and its +/- sign may be
# separated by a space once a LaTeX superscript is unwrapped (`Level 2 +`), and
# the sign is optional, so both are matched loosely. group(1) stays the A-D
# strength letter that callers read as the evidence grade.
SIGN_GRADE_RE = re.compile(r'\(Grade\s+([A-D]),\s*Level\s+([12])\s*([+\-]{0,2})\s*\)', re.IGNORECASE)
EASL_LOE_RE = re.compile(
    r'\(LoE\s+(\d),\s*(strong|weak|conditional)\s+recommendation,\s*([a-z ]+consensus)\)',
    re.IGNORECASE,
)


def parse_generic_grade(text: str) -> tuple[str | None, str | None, str | None, str | None]:
    """Best-effort union of the org-specific regexes above, for the fallback
    bucket only. Returns (class_of_recommendation, evidence_grade, grade_raw,
    grading_system), filled in only on a clean match, otherwise all-None."""
    cor, grade, raw = parse_kdigo_grade(text)
    if raw:
        return cor, grade, raw, "KDIGO_GRADE"
    cor, grade, raw = parse_aace_grade(text)
    if raw:
        return cor, grade, raw, "AACE_Strength_Certainty"
    cor, grade, raw = parse_endocrine_grade(text)
    if raw:
        return cor, grade, raw, "Endocrine_GRADE_symbol"
    m = SIGN_GRADE_RE.search(text)
    if m:
        return None, m.group(1), m.group(0), "SIGN_Grade_Level"
    m = EASL_LOE_RE.search(text)
    if m:
        return m.group(2).lower(), f"LoE {m.group(1)}", m.group(0), "EASL_LoE_Strength_Consensus"
    return None, None, None, None
