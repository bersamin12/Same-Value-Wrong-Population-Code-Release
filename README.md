# Same Value, Wrong Population

This repository contains the code and prompts released with our ML4H 2026 Findings paper, *Same Value, Wrong Population: Evaluation of Applicability and Action Coverage in Guideline-Based Decision Systems*.

Bersamin Justin Timothy Carmona, Lin Lexuan, Xiyan Tao, Pavitra Krishnaswamy, and Nina Zhou. [Read the paper on OpenReview](https://openreview.net/forum?id=sOnBvF74O6).

## Overview

Two guideline recommendations can use the same numerical threshold and apply to different patient populations. A system can also find one applicable recommendation while missing other actions the guidelines call for.

1. **D1. Retrieval availability.** Does the applicable recommendation appear among the top $k$ candidates?
2. **D2. Population applicability.** Can the system choose the applicable recommendation when the foil uses the same threshold for a different population?
3. **D3. Corpus-relative action coverage.** Does retrieval surface every action the guideline corpus calls for in the patient's case?

## Quickstart (synthetic smoke test)

From the repository root, run the example with Python 3.10 or later. It uses the standard library and fabricated labels.

```bash
python synthetic_example.py
```

The script prints the following when all checks pass.

```text
12 synthetic scoring checks passed; no patient data or model calls used.
```

The example checks action-set F1 for empty sets, omissions, and unsupported additions. The agreement checks cover perfect agreement for Cohen's and Fleiss' kappa, an undefined Cohen's kappa when both raters use a single label, and three-rater votes with and without a majority. The remaining checks cover which applicability decisions are retained.

## Repository structure

The release includes the exact study prompt templates and JSON schemas, guideline layout parsers, and evaluation and scoring code. `aggregate_revision_results.json` contains the paper's aggregate results. See [DEPENDENCIES.txt](DEPENDENCIES.txt) for the packages and services each part of the code needs.

```text
.
├── README.md                        # Overview, directory map, exclusions, and citation
├── DEPENDENCIES.txt                 # Dependency groups for each layer
├── scoring_metrics.py               # Pure scoring, agreement, majority, and retention functions
├── synthetic_example.py             # Runnable stdlib-only smoke test on fabricated labels
├── aggregate_revision_results.json  # Paper-level aggregate scalar values (no item/patient IDs)
├── prompts/                         # Exact per-stage prompt templates and JSON output schemas
│   ├── stage1_extraction.txt
│   ├── stage1_validator.txt
│   ├── stage2_numeric_assertions.txt
│   ├── stage2_audit_kept.txt
│   ├── stage2_audit_empty.txt
│   ├── stage3_population_axes.txt
│   ├── stage4_population_recovery.txt
│   ├── stage5_supporting_context.txt
│   ├── stage6_selector.txt
│   ├── stage7_applicability_judge.txt
│   ├── stageA1_action_proposer.txt
│   ├── stageA2_action_judge.txt
│   ├── stageA3_action_reader.txt
│   └── schemas.json
└── code/
    ├── corpus/                      # Stages 1–5: guideline extraction, numeric assertions, population axes
    │   └── pipelines/               # Stage 0: 21 layout parsers, a generic fallback, and shared helpers
    ├── evaluation/                  # D1 availability, D2 applicability selectors/judges, D3 predicate & reader arms
    ├── local/                       # Loopback llama.cpp reader-strength ladder & local judge-agreement scripts
    └── analysis/                    # Post-hoc pooled D2 contrast & action-coverage sensitivity analyses
```

### Module summary

| Directory | Modules | Role |
|---|---|---|
| `code/corpus/pipelines` | `run_all`, `fallback_generic`, 21 layout parsers (`esc`, `ada`, `kdigo`, `aha_*`, etc.), `common/*` | Stage 0 turns guideline Markdown into parent and child nodes for recommendations and their context. |
| `code/corpus` | `llm_extract`, `llm_reconcile`, `numeric_assertions`, `extraction_audit`, `population_axes`, `backfill_populations`, `backfill_rec_context` | Stages 1–5 extract and reconcile recommendations, parse numeric assertions, audit extraction with a different model family, label populations, and recover context. |
| `code/evaluation` | `contracts`, `judge_surface`, `runner`, `judged_gold`, `action_reference`, `selector`, `action_reader`, `pop_fair_exactkey`, `rerank_arm`, `graph_retrieval`, `embed_local`, `embed_cohere`, `availability`, `second_embedder_local`, `bm25_arm` | Defines model output schemas and runs the Bedrock stages. Measures retrieval availability (D1), judges applicability and scores selectors (D2), and compares action coverage across retrieval methods (D3). |
| `code/local` | `llamacpp_client`, `reader_sweep_local`, `mimic_local_judge_agreement` | Compares reader sizes and checks judge agreement using a loopback `llama.cpp` server. |
| `code/analysis` | `dim2_pooled_posthoc_m3`, `long_query_arm`, `encoder_parity`, `claude_excluded_sensitivity`, `fewcluster_robustness` | Pools applicability comparisons across cohorts, checks encoder settings and query length, and runs action-coverage sensitivity analyses. |

### Prompt-to-code map

| Stage | Prompt file | Source module |
|---|---|---|
| 1. Extraction | `prompts/stage1_extraction.txt` | `code/corpus/llm_extract.py` |
| 1. Validation and reconciliation | `prompts/stage1_validator.txt` | `code/corpus/llm_reconcile.py` |
| 2. Numeric assertions | `prompts/stage2_numeric_assertions.txt` | `code/corpus/numeric_assertions.py` |
| 2. Extraction audit | `prompts/stage2_audit_kept.txt`, `prompts/stage2_audit_empty.txt` | `code/corpus/extraction_audit.py` |
| 3. Population axes | `prompts/stage3_population_axes.txt` | `code/corpus/population_axes.py` |
| 4. Population recovery | `prompts/stage4_population_recovery.txt` | `code/corpus/backfill_populations.py` |
| 5. Supporting context | `prompts/stage5_supporting_context.txt` | `code/corpus/backfill_rec_context.py` |
| 6. Applicability selector | `prompts/stage6_selector.txt` | `code/evaluation/selector.py` |
| 7. Applicability reference judge | `prompts/stage7_applicability_judge.txt` | `code/evaluation/judge_surface.py` |
| A1. Action proposer | `prompts/stageA1_action_proposer.txt` | `code/evaluation/action_reference.py` |
| A2. Action verification judge | `prompts/stageA2_action_judge.txt` | `code/evaluation/action_reference.py`, `code/evaluation/contracts.py` |
| A3. Action reader | `prompts/stageA3_action_reader.txt` | `code/evaluation/action_reader.py` |
| Output contracts | `prompts/schemas.json` | `code/evaluation/contracts.py` |

## Data access and reproduction

The study scripts list their frozen inputs in the `FROZEN_INPUTS` comments and nearby path definitions in `code/`. You can inspect the data contracts, prompts, and estimators here. A full study run also requires the original inputs, supporting modules, and infrastructure.

To respect dataset access terms and third-party copyrights, the release omits these materials.

- Clinical guideline PDFs, Markdown conversions, document manifests, and extracted recommendation corpora.
- Patient records from MIMIC-IV, eICU-CRD, NHANES, or EHRSHOT, along with patient-level items, packets, vignettes, embeddings, and per-decision exports. Obtain any datasets you need under their access terms. MIMIC-IV and eICU-CRD are subject to PhysioNet data use agreements.
- Patient-linked model caches, clinician annotation sheets and keys, API credentials, and private infrastructure endpoints.

The automated reference labels come from agreement among model judges. The paper reports inter-judge agreement and extraction-fidelity audits and describes the study with three pharmacists.

## Citation

Cite the paper when you use the code or prompts.

```bibtex
@inproceedings{bersamin2026samevalue,
  title     = {Same Value, Wrong Population: Evaluation of Applicability and Action Coverage in Guideline-Based Decision Systems},
  author    = {Bersamin, Justin Timothy Carmona and Lin, Lexuan and Tao, Xiyan and Krishnaswamy, Pavitra and Zhou, Nina},
  booktitle = {Machine Learning for Health (ML4H) Findings Track},
  year      = {2026},
  url       = {https://openreview.net/forum?id=sOnBvF74O6}
}
```
