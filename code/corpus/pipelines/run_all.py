"""Run the parser assigned to each included manifest row.

Write one output/<stem>.nodes.json per processed file and summarize the
results by organization. Log individual failures and continue the batch.

Usage:
    python -m pipelines.run_all [--manifest ...] [--out-dir ...] [--summary-out ...]
"""
from __future__ import annotations

import argparse
import json
import traceback
from collections import defaultdict
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines import (
    aasld,
    abcd_ukka,
    apac_nafld,
    ace_singapore,
    ada,
    kdigo,
    aha_acc_table,
    esc,
    ase,
    espe,
    attd,
    endocrine_society,
    easl_easd_easo,
    ish,
    aace_us,
    aha_acc_ecdp,
    asn_khg,
    pcos_network,
    aha_narrative,
    aha_nhlbi,
    aha_supportive,
    fallback_generic,
)

PROCESSORS = {
    "ace_singapore": lambda path, encoder, org: ace_singapore.process_file(path, encoder),
    "kdigo": lambda path, encoder, org: kdigo.process_file(path, encoder),
    "aha_acc_table": lambda path, encoder, org: aha_acc_table.process_file(path, encoder),
    "esc": lambda path, encoder, org: esc.process_file(path, encoder),
    "ase": lambda path, encoder, org: ase.process_file(path, encoder),
    "espe": lambda path, encoder, org: espe.process_file(path, encoder),
    "attd": lambda path, encoder, org: attd.process_file(path, encoder),
    "endocrine_society": lambda path, encoder, org: endocrine_society.process_file(path, encoder),
    "easl_easd_easo": lambda path, encoder, org: easl_easd_easo.process_file(path, encoder),
    "ish": lambda path, encoder, org: ish.process_file(path, encoder),
    "aasld": lambda path, encoder, org: aasld.process_file(path, encoder),
    "apac_nafld": lambda path, encoder, org: apac_nafld.process_file(path, encoder),
    "aace_us": lambda path, encoder, org: aace_us.process_file(path, encoder),
    "aha_acc_ecdp": lambda path, encoder, org: aha_acc_ecdp.process_file(path, encoder),
    "asn_khg": lambda path, encoder, org: asn_khg.process_file(path, encoder),
    "pcos_network": lambda path, encoder, org: pcos_network.process_file(path, encoder),
    "aha_narrative": lambda path, encoder, org: aha_narrative.process_file(path, encoder),
    "aha_nhlbi": lambda path, encoder, org: aha_nhlbi.process_file(path, encoder),
    "aha_supportive": lambda path, encoder, org: aha_supportive.process_file(path, encoder),
    "abcd_ukka": lambda path, encoder, org: abcd_ukka.process_file(path, encoder),
    "ada": lambda path, encoder, org: ada.process_file(path, encoder),
    "fallback_generic": lambda path, encoder, org: fallback_generic.process_file(path, encoder, org),
}


def main():
    parser = argparse.ArgumentParser(description="Run every org script against the full corpus")
    parser.add_argument("--manifest", type=Path, default=io_utils.DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=io_utils.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-out", type=Path, default=None,
                         help="Path to write the aggregate JSON summary (default: <out-dir>/_summary.json)")
    args = parser.parse_args()
    summary_out = args.summary_out or (args.out_dir / "_summary.json")

    manifest_df = io_utils.load_manifest(args.manifest)
    rows = manifest_df[manifest_df["include"] == "yes"]
    encoder = tokens.get_encoder()

    unknown_templates = sorted(set(rows["template"]) - set(PROCESSORS))
    if unknown_templates:
        print(f"ERROR: manifest references templates with no registered processor: {unknown_templates}")
        return

    per_org = defaultdict(lambda: {
        "files": 0, "failed_files": 0, "total_nodes": 0, "parent_nodes": 0,
        "child_nodes": 0, "recommendation_like_parent_nodes": 0, "graded_parent_nodes": 0,
    })
    failures = []
    processed = 0

    for _, row in rows.iterrows():
        filename, organization, template = row["filename"], row["organization"], row["template"]
        path = io_utils.CORPUS_ROOT / filename
        if not path.exists():
            print(f"WARNING: manifest references missing file: {filename}")
            failures.append({"filename": filename, "error": "file not found"})
            per_org[organization]["failed_files"] += 1
            continue

        try:
            nodes = PROCESSORS[template](path, encoder, organization)
            io_utils.export_nodes(nodes, path, args.out_dir)
        except Exception as exc:
            print(f"ERROR processing {filename} ({template}): {exc}")
            traceback.print_exc()
            failures.append({"filename": filename, "template": template, "error": str(exc)})
            per_org[organization]["failed_files"] += 1
            continue

        stats = io_utils.summarize_nodes(nodes)
        bucket = per_org[organization]
        bucket["files"] += 1
        for key in ("total_nodes", "parent_nodes", "child_nodes",
                    "recommendation_like_parent_nodes", "graded_parent_nodes"):
            bucket[key] += stats[key]
        processed += 1
        print(f"  [{template}] {filename} -> {stats['total_nodes']} nodes")

    print(f"\nProcessed {processed}/{len(rows)} files ({len(failures)} failures)")

    summary = {"per_organization": {}, "failures": failures, "files_processed": processed, "files_total": len(rows)}
    for org, bucket in sorted(per_org.items()):
        pct_graded = (bucket["graded_parent_nodes"] / bucket["parent_nodes"] * 100) if bucket["parent_nodes"] else 0.0
        summary["per_organization"][org] = {**bucket, "pct_parents_graded": round(pct_graded, 1)}
        print(f"  {org}: {bucket['files']} files, {bucket['total_nodes']} nodes, "
              f"{bucket['recommendation_like_parent_nodes']} recommendation-like parents, "
              f"{pct_graded:.1f}% of parents graded"
              + (f", {bucket['failed_files']} FAILED" if bucket['failed_files'] else ""))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary written to {summary_out}")


if __name__ == "__main__":
    main()
