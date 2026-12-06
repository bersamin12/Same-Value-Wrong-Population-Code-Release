#!/usr/bin/env python3
"""Compare local Qwen3.5 Q4_K_M action readers at different sizes.

Each tier uses the same MIMIC-IV reference, retrieval arms (hash_index,
reranked, rec_units), scope (recommendations), budget (k=20), and local
vectors. The dense models are 4B, 9B, and 27B. The report lists the
35B-A3B mixture-of-experts model separately (about 3B active parameters).
A rule-based reader provides the model-free comparison.

prep writes the model hashes and inference settings to M3_SWEEP_FREEZE.json
before any reader runs. Per-tier reports go to reports/m3/mimic/sweep.

    python reader_sweep_local.py prep                 # pins + freeze + query cache
    python reader_sweep_local.py warmup               # rule-reader pass, builds the rerank cache
    python reader_sweep_local.py probe --tier qwen4b  # 5-case conformance
    python reader_sweep_local.py run   --tier qwen4b  # full run, gated on the probe
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

faulthandler.register(signal.SIGUSR1, all_threads=True)   # stack dump on USR1, never death

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/m3/mimic/pop_fair_gold_m3.json          action gold (panel majority)
#   reports/mimic/benchmark/action_candidates.json  case surface (vignettes, windows)
#   reports/m3/embed_local/query_embed_cache_mimic_local.json   local query-vector freeze
#   reports/m3/embed_local/corpus_recs_local.npz                local recommendation vectors

import numpy as np  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

import action_reader as AR  # noqa: E402  (the action-reader arms and scoring)
import llamacpp_client as LC  # noqa: E402  (loopback transport + pinned runtime)

# the protocol manifest hash check runs here

M3 = ROOT / "reports/m3/mimic"
EMB_LOCAL = ROOT / "reports/m3/embed_local"
SWEEP = M3 / "sweep"
GOLD = M3 / "pop_fair_gold_m3.json"
CAND = ROOT / "reports/mimic/benchmark/action_candidates.json"
# GGUF files live on a local volume outside the repository and are never distributed.
GGUF_DIR = LC.MODEL_DIR / "reader_sweep"
FREEZE = SWEEP / "M3_SWEEP_FREEZE.json"
QCACHE = SWEEP / "query_embed_cache_m3_local.json"
RERANK_CACHE = SWEEP / "rerank_scores_m3.json"
SERVER_LOG = SWEEP / "llama_server_sweep.log"

TIERS = {
    "qwen4b":  {"gguf": "Qwen3.5-4B-Q4_K_M.gguf",      "series": "dense", "ctx": 16384},
    "qwen9b":  {"gguf": "Qwen3.5-9B-Q4_K_M.gguf",      "series": "dense", "ctx": 16384},
    "qwen27b": {"gguf": "Qwen3.5-27B-Q4_K_M.gguf",     "series": "dense", "ctx": 16384},
    "qwen35b": {"gguf": "Qwen3.5-35B-A3B-Q4_K_M.gguf", "series": "OFF-SERIES (MoE, ~3B active)",
                "ctx": 16384},
}
MAX_TOKENS = 2048
PROBE_N = 5
LONG_POLE_S = 180          # fixed rule: 35B probe > 180 s/call -> 210-case half-sample
HALF_SAMPLE = 210
# The fixed arm subset every tier reads.
ARM_SUBSET = ["rec_units", "reranked", "hash_index"]


def norm_ws(s) -> str:
    """The whitespace normalization the local query-vector freeze is keyed on."""
    return " ".join(str(s or "").split())


# ---- local-vector wiring (side-car only; endpoint refusal) ------------------
def install_local_vectors() -> None:
    import graph_retrieval as gr  # evaluation/graph_retrieval.py

    npz = np.load(EMB_LOCAL / "corpus_recs_local.npz", allow_pickle=False)
    ids, vecs = [str(x) for x in npz["ids"]], npz["vecs"].astype(np.float32)

    def _dense_recs_local(driver, qvec, k):
        qv = np.asarray(qvec, dtype=np.float32)
        s = vecs @ qv
        order = np.argsort(-s)[:k]
        top = [ids[i] for i in order]
        rows = driver.execute_query(
            "MATCH (r:Recommendation) WHERE r.id IN $ids "
            "OPTIONAL MATCH (g:Guideline)-[:HAS_RECOMMENDATION]->(r) "
            f"RETURN {gr._REC_FIELDS}", ids=top).records
        by_id = {}
        for r in rows:
            d = dict(r)
            by_id[d.get("node_id") or d.get("id")] = d
        out = []
        for i in order:
            d = by_id.get(ids[i])
            if d is None:
                continue
            d = dict(d)
            d["score"] = float(s[i])
            out.append(d)
        return out

    def _refuse_embed(texts, client=None):
        raise SystemExit("reader_sweep_local: embed_queries REFUSED. Every query vector must "
                         "come from the local Qwen freeze cache; an uncached vignette is a "
                         "build error")

    gr._dense_recs = _dense_recs_local
    gr.embed_queries = _refuse_embed
    print(f"[sweep] dense recs -> side-car corpus_recs_local.npz ({len(ids)} recs); "
          "embed endpoint REFUSED")


def install_arm_subset() -> None:
    """Set the three arms all tiers retrieve and score.

    Cross-arm comparisons that name an excluded arm are reported as null.
    """
    AR.ARMS = list(ARM_SUBSET)
    print(f"[sweep] arms -> {ARM_SUBSET}")


# ---- server lifecycle (one tier at a time, standard runtime) ----------------
_SERVER: subprocess.Popen | None = None


def _stop_server() -> None:
    global _SERVER
    if _SERVER is not None and _SERVER.poll() is None:
        _SERVER.terminate()
        try:
            _SERVER.wait(30)
        except subprocess.TimeoutExpired:
            _SERVER.kill()
    _SERVER = None
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            cmd = (pid_dir / "cmdline").read_bytes().replace(b"\x00", b" ").decode()
        except OSError:
            continue
        if "llama-server" in cmd and f"--port {LC.PORT}" in cmd:
            try:
                os.kill(int(pid_dir.name), 15)
            except OSError:
                pass
    time.sleep(2)


def _start_server(tier: str, timeout: int = 900) -> None:
    global _SERVER
    _stop_server()
    spec = TIERS[tier]
    path = GGUF_DIR / spec["gguf"]
    if not path.is_file():
        raise SystemExit(f"{path} missing, downloads incomplete")
    binary = LC.STANDARD_SERVER
    args = [str(binary), "-m", str(path), "--alias", tier,
            "--host", LC.HOST, "--port", str(LC.PORT), "--no-webui",
            "--cors-origins", "localhost", "-c", str(spec["ctx"]),
            "-n", str(MAX_TOKENS), "-np", "1", "-fa", "on", "--fit", "on",
            "--fit-target", "768", "--fit-ctx", str(spec["ctx"]),
            "-ctk", "q8_0", "-ctv", "q8_0",
            "--reasoning", "on", "--reasoning-format", "deepseek",
            "--reasoning-budget", "0"]      # thinking DISABLED for every tier
    SWEEP.mkdir(parents=True, exist_ok=True)
    log = SERVER_LOG.open("ab", buffering=0)
    os.chmod(SERVER_LOG, 0o600)
    _SERVER = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    import urllib.request
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _SERVER.poll() is not None:
            raise SystemExit(f"llama-server for {tier} exited at startup, see {SERVER_LOG}")
        try:
            with urllib.request.urlopen(f"http://{LC.HOST}:{LC.PORT}/health", timeout=3) as r:
                if r.status == 200:
                    print(f"[sweep] {tier} server up ({spec['gguf']})")
                    return
        except OSError:
            time.sleep(3)
    raise SystemExit(f"llama-server for {tier} did not become healthy in {timeout}s")


def _gguf_sha12(tier: str) -> str:
    fz = json.loads(FREEZE.read_text())
    return fz["tiers"][tier]["gguf_sha256"][:12]


class _LocalReaderBackend:
    """Implement the action reader's generate(prompt, schema) API over loopback.

    Strip any reasoning block the local server emits before extracting JSON.
    """

    def __init__(self, alias: str, max_retries: int = 3, retry_base: float = 4.0):
        self.alias, self.max_retries, self.retry_base = alias, max_retries, retry_base

    def generate(self, prompt: str, json_schema: dict) -> dict:
        full = (f"{prompt}\n\nReturn ONLY a JSON object that conforms to this JSON Schema:\n"
                f"{json.dumps(json_schema)}")
        last = None
        for attempt in range(self.max_retries):
            try:
                response = LC.chat_completion(
                    self.alias, full, timeout=1800, max_tokens=MAX_TOKENS, temperature=0,
                    response_format={"type": "json_object"},
                    # The server-side reasoning budget does not stop this model family
                    # from thinking on this build (measured: the whole completion budget
                    # is spent in reasoning_content, empty content, finish_reason=length).
                    # The chat-template switch does.
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                raw = LC.message_content(response)
                cleaned = re.sub(r"<think>.*?</think>", "", raw,
                                 flags=re.DOTALL | re.IGNORECASE).strip()
                return LC._extract_json_object(cleaned)
            except Exception as e:  # noqa: BLE001, retry any transient/parse failure
                last = e
                time.sleep(self.retry_base * (attempt + 1))
        raise RuntimeError(f"local reader backend failed after {self.max_retries}: {last}")


def make_local_backend(tier: str) -> _LocalReaderBackend:
    return _LocalReaderBackend(tier)


# ---- subcommands ------------------------------------------------------------
def cmd_prep() -> None:
    SWEEP.mkdir(parents=True, exist_ok=True)
    # 1. raw-keyed local query cache (from the norm_ws-keyed local freeze; NO endpoint)
    local = json.loads((EMB_LOCAL / "query_embed_cache_mimic_local.json").read_text())
    cases = json.loads(CAND.read_text())["cases"]
    out, missing = {}, []
    for c in cases:
        raw = c["vignette"]
        v = local.get(norm_ws(raw))
        if v is None:
            missing.append((c["patient_id"], c["param"]))
        else:
            out[raw] = v
    if missing:
        raise SystemExit(f"{len(missing)} vignettes absent from the local query freeze, "
                         f"e.g. {missing[:3]}. Re-run the local query embedding stage")
    QCACHE.write_text(json.dumps(out))
    print(f"[prep] query cache: {len(out)} raw-keyed vignettes -> {QCACHE.name}")

    # 2. GGUF pins + freeze doc (refuses while downloads are incomplete)
    tiers = {}
    for tier, spec in TIERS.items():
        p = GGUF_DIR / spec["gguf"]
        if not p.is_file():
            raise SystemExit(f"[prep] {p} missing. Wait for downloads, then re-run prep")
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        tiers[tier] = {"gguf": spec["gguf"], "bytes": p.stat().st_size,
                       "gguf_sha256": h.hexdigest(), "series": spec["series"],
                       "ctx": spec["ctx"],
                       "source_repo": f"unsloth/{spec['gguf'].rsplit('-Q4', 1)[0]}-GGUF"}
        print(f"[prep] pinned {tier}: {spec['gguf']} {tiers[tier]['gguf_sha256'][:16]}")
    FREEZE.write_text(json.dumps({
        "schema": "m3_sweep_freeze", "protocol": "ml4h_2026_bedrock/m3_sweep_local",
        "series": "dense 4B -> 9B -> 27B; the 35B-A3B tier is an MoE (~3B active) and is "
                  "reported as a labelled OFF-SERIES architecture point",
        "llama_cpp": {"binary": str(LC.STANDARD_SERVER), "commit": LC.RUNTIME_COMMIT},
        "arms": list(ARM_SUBSET),
        "baseline_pool": ["reranked", "rec_units"],
        "endpoint_per_tier": "predicate (hash_index) minus strongest baseline in the pool",
        "reader": {"transport": "llama.cpp OpenAI-compatible /v1, response_format json_object",
                   "temperature": 0, "max_tokens": MAX_TOKENS,
                   "thinking": ("disabled; mechanism: chat_template_kwargs enable_thinking=false "
                                "per request, since the server-side reasoning budget alone was "
                                "measured ineffective for this model family on this build. The "
                                "server flag is kept as belt-and-braces"),
                   "identity": "local/<gguf_sha256_12>/temp0/json"},
        "vectors": {"queries": str(QCACHE.relative_to(ROOT)),
                    "corpus": "reports/m3/embed_local/corpus_recs_local.npz (side-car; graph "
                              "vector index and remote endpoint never touched)",
                    "encoder": "Qwen3-Embedding-8B local (WEIGHTS_PIN.json)"},
        "rerank": {"model": "bge-reranker-v2-m3 (local CrossEncoder)",
                   "cache": str(RERANK_CACHE.relative_to(ROOT)), "fresh": True},
        "excerpt_cap": 2000, "k": 20, "scope": "recommendation",
        "gold": str(GOLD.relative_to(ROOT)),
        "probe": {"n_cases": PROBE_N, "long_pole_rule": f"35B probe > {LONG_POLE_S}s/call -> "
                  f"{HALF_SAMPLE}-case stratified half-sample (fixed rule, decided by the probe "
                  "number, never mid-run)"},
        "tiers": tiers, "frozen_on": time.strftime("%Y-%m-%d")}, indent=1))
    print(f"[prep] wrote {FREEZE.relative_to(ROOT)}")


def _run_reader(tier: str | None, limit: int, rule_reader: bool) -> Path:
    install_local_vectors()
    install_arm_subset()

    slug = tier or "rulewarmup"
    out = SWEEP / f"pop_fair_completeness_m3_sweep_{slug}.json"
    argv = ["reader_sweep",
            "--gold", str(GOLD),
            "--cand", str(CAND),
            "--out", str(out),
            "--k", "20", "--scope", "recommendation",
            "--emb-cache", str(QCACHE),
            "--rerank-cache", str(RERANK_CACHE)]
    if rule_reader:
        argv += ["--reader", "rule"]
    else:
        ident = f"local/{_gguf_sha12(tier)}/temp0/json"
        backend = make_local_backend(tier)
        # The action reader builds a Bedrock backend by default; for this sweep every
        # reader call goes to the loopback server instead, under a reader identity that
        # names the served model file, so a tier swap misses the cache rather than
        # replaying another tier's outputs under this tier's label.
        AR._reader_backend = lambda: backend
        AR._reader_identity = lambda: ident
        argv += ["--reader-cache", str(SWEEP / f"reader_cache_m3_sweep_{slug}.json")]
        print(f"[sweep] reader {slug} = {ident}")
    if limit:
        argv += ["--limit", str(limit)]
    sys.argv = argv
    t0 = time.time()
    AR.main()
    print(f"[sweep] {slug}: wall {time.time()-t0:.0f}s -> {out.name}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "warmup", "probe", "run"])
    ap.add_argument("--tier", choices=sorted(TIERS))
    a = ap.parse_args()
    if a.cmd == "prep":
        cmd_prep()
        return
    if a.cmd == "warmup":
        _run_reader(None, 0, rule_reader=True)
        return
    if not a.tier:
        raise SystemExit("--tier required for probe/run")
    if not FREEZE.exists():
        raise SystemExit("run `prep` first: the sweep freeze must exist before any tier call")
    probe_p = SWEEP / f"PROBE_{a.tier}.json"
    if a.cmd == "probe":
        _start_server(a.tier)
        try:
            t0 = time.time()
            out = _run_reader(a.tier, PROBE_N, rule_reader=False)
            wall = time.time() - t0
        finally:
            _stop_server()
        rep = json.loads(out.read_text())
        n_nonempty = sum(1 for r in rep["per_case"] for arm, p in r["pred"].items() if p)
        per_call = wall / (PROBE_N * 3)
        doc = {"tier": a.tier, "n_cases": PROBE_N, "wall_s": round(wall, 1),
               "s_per_call_upper_bound": round(per_call, 1),
               "nonempty_pred_sets": n_nonempty,
               "conformance": "OK" if n_nonempty else "DEGENERATE, do NOT run full",
               "long_pole_rule_applies": a.tier == "qwen35b" and per_call > LONG_POLE_S,
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        probe_p.write_text(json.dumps(doc, indent=1))
        print(json.dumps(doc, indent=1))
        return
    # full run, gated on this tier's probe
    if not probe_p.exists():
        raise SystemExit(f"probe first: PROBE_{a.tier}.json missing")
    probe = json.loads(probe_p.read_text())
    if probe["conformance"] != "OK":
        raise SystemExit(f"probe for {a.tier} was DEGENERATE, refusing the full run")
    limit = HALF_SAMPLE if probe.get("long_pole_rule_applies") else 0
    if limit:
        print(f"[sweep] {a.tier}: long-pole rule fired at probe -> {limit}-case half-sample")
    _start_server(a.tier)
    try:
        _run_reader(a.tier, limit, rule_reader=False)
    finally:
        _stop_server()


if __name__ == "__main__":
    main()
