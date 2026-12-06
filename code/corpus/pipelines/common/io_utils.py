"""CLI parsing, manifest-driven file discovery, and JSON export shared by
every org script. Every script exposes the same CLI shape so run_all.py can
dispatch uniformly:

    python -m pipelines.kdigo --manifest manifest/file_org_manifest.csv \
        --out-dir output/ [--files "a.md" "b.md"] [--dry-run] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

CORPUS_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST = CORPUS_ROOT / "manifest" / "file_org_manifest.csv"
DEFAULT_OUTPUT_DIR = CORPUS_ROOT / "output"


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                    help="Path to the file->org->template manifest CSV")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                    help="Directory to write <stem>.nodes.json files into")
    p.add_argument("--files", nargs="*", default=None,
                    help="Specific filenames to process, overriding the manifest's template filter")
    p.add_argument("--dry-run", action="store_true",
                    help="Parse and print summary stats without writing JSON")
    p.add_argument("--limit", type=int, default=None,
                    help="Only process the first N matched files")
    return p


def load_manifest(manifest_path: Path) -> pd.DataFrame:
    if not manifest_path.exists():
        print(f"ERROR: manifest not found at {manifest_path}", file=sys.stderr)
        sys.exit(1)
    return pd.read_csv(manifest_path, dtype=str, keep_default_na=False)


def discover_files(
    manifest_df: pd.DataFrame,
    template: str,
    corpus_root: Path,
    only_files: list[str] | None = None,
    limit: int | None = None,
) -> list[Path]:
    rows = manifest_df[(manifest_df["template"] == template) & (manifest_df["include"] == "yes")]
    if only_files:
        rows = rows[rows["filename"].isin(only_files)]
    filenames = rows["filename"].tolist()
    if limit is not None:
        filenames = filenames[:limit]
    missing = [fn for fn in filenames if not (corpus_root / fn).exists()]
    for fn in missing:
        print(f"WARNING: manifest references missing file: {fn}", file=sys.stderr)
    return [corpus_root / fn for fn in filenames if fn not in missing]


def export_nodes(nodes: list[dict], source_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{source_path.stem}.nodes.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nodes, f, ensure_ascii=False, indent=2)
    return out_path


def summarize_nodes(nodes: list[dict]) -> dict:
    parent_nodes = [n for n in nodes if n["node_type"] == "parent"]
    child_nodes = [n for n in nodes if n["node_type"] == "child"]
    graded = [
        n for n in parent_nodes
        if n["metadata"].get("evidence_grade") or n["metadata"].get("class_of_recommendation")
    ]
    rec_kinds = [n for n in parent_nodes if n["metadata"].get("node_kind") in ("recommendation", "practice_point")]
    return {
        "total_nodes": len(nodes),
        "parent_nodes": len(parent_nodes),
        "child_nodes": len(child_nodes),
        "recommendation_like_parent_nodes": len(rec_kinds),
        "graded_parent_nodes": len(graded),
    }


def print_dry_run_summary(source_path: Path, nodes: list[dict]) -> None:
    stats = summarize_nodes(nodes)
    print(f"  {source_path.name}: {stats}")
