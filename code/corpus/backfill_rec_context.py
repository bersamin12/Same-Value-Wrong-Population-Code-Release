#!/usr/bin/env python3
"""Recover source rationale, evidence, and caveats for the clinician interface.

Atomic extraction can leave supporting text behind. For each benchmark
recommendation, Claude Sonnet reads the recommendation, its section heading,
and a source window. It summarizes support from that window and returns
has_support=false when it finds none. Sonnet is from a different model
family than the DeepSeek extractor and Gemini judge.

The script reads reports/clinician_validation/subset.jsonl,
output/phase0_targets.json, the validated nodes, and guideline sources.
It writes reports/clinician_validation/rec_context_backfill.json with
{rec_id: {supporting_text, has_support, heading, basis}}.

BF_WORKERS sets worker concurrency (default 3). RIDS_JSONL selects an
optional slice of benchmark items.

    python backfill_rec_context.py
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# structured-output client for the vendor's models; reads its key from the environment
from llm_backends import make_backend

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("reports/clinician_validation/rec_context_backfill.json")
SUBSET = Path("reports/clinician_validation/subset.jsonl")
WORKERS = int(os.environ.get("BF_WORKERS", "3"))
SCHEMA = {"type": "object",
          "properties": {"supporting_text": {"type": "string"},
                         "has_support": {"type": "boolean"}},
          "required": ["supporting_text", "has_support"]}
backend = make_backend("claude", claude_model="claude-sonnet-5", cwd=str(ROOT))


def source_window(doc, atomic, heading, before=1000, after=900):
    """Return source Markdown around the recommendation, where its rationale usually appears."""
    if not doc:
        return ""
    src = Path("combined_guidelines") / doc
    if not src.is_file() or not atomic:
        return ""
    flat = re.sub(r"\s+", " ", src.read_text(errors="ignore"))
    probe = re.escape(re.sub(r"\s+", " ", atomic)[:28])
    m = re.search(probe, flat)
    if not m:
        return ""
    return flat[max(0, m.start() - before):m.end() + after]


def prompt_for(atomic, heading, ctx):
    return (
        "You are reading one clinical guideline recommendation that states a treatment target, together with "
        "the section it appears under and a window of the SOURCE document around it. A recommendation is a "
        "normative statement; a clinician needs the supporting rationale, evidence, and conditions/caveats to "
        "apply it.\n\n"
        f"SECTION HEADING: {heading or '(none)'}\n\n"
        f"RECOMMENDATION: {atomic}\n\n"
        f"SOURCE WINDOW: {ctx or '(unavailable)'}\n\n"
        "Write a concise (at most ~55 words) plain-clinical note of the SUPPORTING CONTEXT the source attaches "
        "to THIS specific recommendation: the rationale / evidence cited, and any conditions, caveats, or "
        "monitoring the source ties to this target. Rules:\n"
        "- Use ONLY the provided source window. Add NO external medical knowledge.\n"
        "- Do NOT restate the target number itself; give the WHY and the CONDITIONS around it.\n"
        "- Clean LaTeX/markdown artifacts (e.g. '$\\geq$' -> '>=', page markers) into plain text.\n"
        "- If the window contains no rationale/evidence/caveat for this target (only unrelated "
        "recommendations, tables, references, or page artifacts), set has_support to false and "
        "supporting_text to \"\".\n"
        'Return JSON only: {"supporting_text": "...", "has_support": true|false}')


def _rids_from_source() -> list:
    """Collect recommendation IDs from the clinician subset or RIDS_JSONL.

    For a benchmark slice, read IDs from the correct, lookalike, and distract
    candidates on each row.
    """
    src = os.environ.get("RIDS_JSONL")
    if src:
        rids = []
        for l in open(src):
            if not l.strip():
                continue
            r = json.loads(l)
            for c in r.get("correct", []) + r.get("lookalike", []) + r.get("distract", []):
                rids.append(c["rec_id"])
        return list(dict.fromkeys(rids))
    return list(dict.fromkeys(r["rec_id"] for r in
                (json.loads(l) for l in SUBSET.open() if l.strip()) if r.get("rec_id")))


def main() -> None:
    # source doc + fullest atomic text per rec_id, from phase0 (doc field is reliably populated)
    doc, full, head = {}, {}, {}
    for t in json.load(open("output/phase0_targets.json"))["targets"]:
        rid = t["rec_id"]
        if t.get("doc"):
            doc[rid] = t["doc"]
        txt = " ".join(str(t.get("text") or "").split())
        if len(txt) > len(full.get(rid, "")):
            full[rid] = txt
    # section heading from the validated nodes when present
    import glob
    import ast
    for f in glob.glob("combined_guidelines/output_validated/*.nodes.validated.json"):
        for x in json.load(open(f)):
            m = x["metadata"]
            m = ast.literal_eval(m) if isinstance(m, str) else m
            if m.get("section_title"):
                head[x["node_id"]] = m["section_title"]

    rids = _rids_from_source()
    print(f"{len(rids)} unique benchmark recommendations to backfill context", flush=True)

    cache = json.loads(OUT.read_text()) if OUT.exists() else {}

    def run_one(rid):
        atomic = full.get(rid, "")
        heading = head.get(rid, "")
        ctx = source_window(doc.get(rid), atomic, heading)
        if not ctx:
            return rid, {"supporting_text": "", "has_support": False, "heading": heading, "basis": "no_source"}
        try:
            obj = backend.generate(prompt_for(atomic, heading, ctx), SCHEMA)
            st = str(obj.get("supporting_text", "")).strip()
            return rid, {"supporting_text": st, "has_support": bool(obj.get("has_support")) and bool(st),
                         "heading": heading, "basis": "source_window"}
        except Exception as e:  # noqa: BLE001
            return rid, {"supporting_text": "", "has_support": False, "heading": heading,
                         "basis": "error", "error": f"{type(e).__name__}: {e}"}

    todo = [r for r in rids if r not in cache]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(run_one, r): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, val = fut.result()
            cache[rid] = val
            tag = "SUPPORT" if val["has_support"] else "none   "
            print(f"  [{i}/{len(todo)}] {tag} {val.get('basis'):13} {val.get('supporting_text','')[:70]}", flush=True)
            OUT.write_text(json.dumps(cache, indent=2))
    OUT.write_text(json.dumps(cache, indent=2))

    from collections import Counter
    print("\nhas_support:", dict(Counter(v.get("has_support") for v in cache.values())))
    print("basis:", dict(Counter(v.get("basis") for v in cache.values())))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
