#!/usr/bin/env python3
"""Recover population labels for benchmark targets marked '(unstated)'.

About two thirds of those targets have a population in the source section
heading or nearby prose. Claude Sonnet reads the extracted recommendation,
the heading, and a window of source text. It returns 'general' when the
source specifies no population. Sonnet is from a different model family
than the DeepSeek extractor and Gemini judge.

The clinician interface uses these labels for display. The script reads
benchmark items, validated nodes, and source documents, then writes
reports/clinician_validation/population_backfill.json with
{rec_id: {population, basis, heading}}.

BF_WORKERS sets worker concurrency (default 3). RIDS_JSONL selects an
optional slice of benchmark items.

    python backfill_populations.py
"""
import json
import os
import re
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import build_pop_items as b
import graph_retrieval as gr
# structured-output client for the vendor's models; reads its key from the environment
from llm_backends import make_backend

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("reports/clinician_validation/population_backfill.json")
WORKERS = int(os.environ.get("BF_WORKERS", "3"))
SCHEMA = {"type": "object",
          "properties": {"population": {"type": "string"},
                         "basis": {"type": "string", "enum": ["section_heading", "recommendation_text", "general"]}},
          "required": ["population", "basis"]}
backend = make_backend("claude", claude_model="claude-sonnet-5", cwd=str(ROOT))


def uns(t):
    return str(t.get("population") or "").strip().lower() in ("(unstated)", "", "none", "(population not stated)")


def context_window(source_document, atomic, node_meta):
    """Return the section heading and nearby source Markdown for a recommendation."""
    heading = (node_meta or {}).get("section_title") or ""
    ctx = ""
    if not source_document:
        return heading, ctx
    src = Path("combined_guidelines") / source_document
    if src.is_file() and atomic:
        text = src.read_text(errors="ignore")
        key = re.sub(r"\s+", " ", atomic)[:45]
        probe = re.escape(key[:25])
        m = re.search(probe, re.sub(r"\s+", " ", text))
        if m:
            flat = re.sub(r"\s+", " ", text)
            ctx = flat[max(0, m.start() - 700):m.start() + 250]
    return heading, ctx


def prompt_for(atomic, heading, ctx):
    return (
        "You are reading one clinical guideline recommendation that states a treatment target, together with "
        "the SECTION it appears under and nearby source text. Guideline targets are population-specific: the "
        "same number can be written for a specific patient group (a condition, a cardiovascular risk stratum, "
        "an age band, a genetic condition, etc.).\n\n"
        f"SECTION HEADING: {heading or '(none)'}\n\n"
        f"RECOMMENDATION: {atomic}\n\n"
        f"NEARBY SOURCE TEXT: {ctx or '(unavailable)'}\n\n"
        "State the specific patient population this target is written for, taken from the heading or context "
        "(e.g. 'adults with CKD', 'low cardiovascular risk (<5%)', 'patients with heterozygous familial "
        "hypercholesterolaemia'). If the target is genuinely general within its disease area with no narrower "
        "sub-population, set population to 'general'. Set basis to where you found it: section_heading, "
        "recommendation_text, or general.\n"
        'Return JSON only: {"population": "...", "basis": "section_heading|recommendation_text|general"}')


def main() -> None:
    targets = {}
    src = os.environ.get("RIDS_JSONL")
    if src:                                            # collect unstated candidates from a pop-items slice
        for l in open(src):
            if not l.strip():
                continue
            r = json.loads(l)
            for t in r.get("correct", []) + r.get("lookalike", []) + r.get("distract", []):
                if uns(t):
                    targets.setdefault(t["rec_id"], t.get("text") or "")
    else:
        lib = b.load_library()
        for it in b.build_items(lib=lib):
            for t in it["correct"] + it["lookalike"] + it["distract"]:
                if uns(t):
                    targets.setdefault(t["rec_id"], t.get("text") or "")
    print(f"{len(targets)} unique unstated benchmark targets to backfill", flush=True)

    node = {}
    for f in glob.glob("combined_guidelines/output_validated/*.nodes.validated.json"):
        for x in json.load(open(f)):
            node[x["node_id"]] = x
    drv = gr.get_driver()

    def meta_for(rid):
        n = node.get(rid)
        if n:
            return n["metadata"]
        with drv.session() as s:
            r = s.run("MATCH (r:Recommendation {id:$id}) RETURN r.section_title AS section_title, "
                      "r.source_document AS source_document", id=rid).single()
            return dict(r) if r else {}

    cache = json.loads(OUT.read_text()) if OUT.exists() else {}

    def run_one(rid):
        atomic = targets[rid]
        meta = meta_for(rid)
        heading, ctx = context_window(meta.get("source_document"), atomic, meta)
        try:
            obj = backend.generate(prompt_for(atomic, heading, ctx), SCHEMA)
            return rid, {"population": str(obj.get("population", "")).strip(), "basis": obj.get("basis", ""),
                         "heading": heading}
        except Exception as e:  # noqa: BLE001
            return rid, {"population": "", "basis": "error", "error": f"{type(e).__name__}: {e}"}

    todo = [r for r in targets if r not in cache]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(run_one, r): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            rid, val = fut.result()
            cache[rid] = val
            print(f"  [{i}/{len(todo)}] {val.get('basis'):16} {val.get('population','')[:50]}", flush=True)
            OUT.write_text(json.dumps(cache, indent=2))
    OUT.write_text(json.dumps(cache, indent=2))
    drv.close()

    from collections import Counter
    print("\nbasis:", dict(Counter(v.get("basis") for v in cache.values())))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
