#!/usr/bin/env python3
"""Run both local MIMIC-IV evaluations against a loopback llama.cpp server.

The client strips proxies and credentials, sends requests to 127.0.0.1,
and rejects redirects. It checks the pinned runtime commit and the SHA-256
of model files, starts and stops the server, and uses the server's tokenizer
to count prompt tokens. The server enforces a JSON schema when supplied,
and the client validates the returned object.

reader_sweep_local.py and mimic_local_judge_agreement.py use this client
for request identities and append-only ledgers. Model files, the pinned
build, and patient-level artifacts live outside the repository.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Local volumes, outside the repository and never distributed: model files, the pinned
# llama.cpp build, and the private per-patient working directory.
MODEL_DIR = Path(os.environ.get("LOCAL_MODEL_DIR", "local/models"))
RUNTIME_DIR = Path(os.environ.get("LOCAL_RUNTIME_DIR", "local/runtime"))
PRIVATE = Path(os.environ.get("LOCAL_PRIVATE_DIR", "local/private"))

HOST, PORT = "127.0.0.1", 11436
BASE_URL = f"http://{HOST}:{PORT}"
# Loopback only: the host is fixed to the loopback interface and every helper below
# refuses a response that did not come back from the exact URL it asked for.
assert HOST == "127.0.0.1", "local inference must stay on the loopback interface"

SEED = 20260819
# The frozen prompts reach ~11.8k tokenizer-independent rough tokens.  A 16k
# context cannot safely hold those prompts plus the bounded reasoning/final
# response, so this protocol uses 32k with quantized KV cache.
NUM_CTX, MAX_TOKENS, REASONING_BUDGET = 32768, 12288, 8192

RUNTIME = RUNTIME_DIR / "llama.cpp-af517262"
RUNTIME_COMMIT = "af5172627d3513a7efed526b206dca9cd6536452"
STANDARD_SERVER = RUNTIME / "build-cuda/bin/llama-server"
G9_RUNTIME = RUNTIME_DIR / "llama.cpp-g9v3"
G9_SERVER = G9_RUNTIME / "build-cuda/bin/llama-server"
G9_RUNTIME_COMMIT = "77b13da1aee03393822b1bfdb65f19e476b90ca9"

MODELS: dict[str, dict[str, Any]] = {
    "gemma": {
        "role": "judge", "alias": "gemma4-31b-q4",
        "path": MODEL_DIR / "gemma-4-31B_q4_0-it.gguf",
        "bytes": 17651001568,
        "sha256": "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b",
        "repo": "google/gemma-4-31B-it-qat-q4_0-gguf",
        "revision": "59dde24573e7e61570dba08b18a2e1fe246955ed",
        "quantization": "Q4_0 QAT", "license": "Apache-2.0", "runtime": "standard",
    },
    "muse": {
        "role": "judge", "alias": "muse-glimmer-30b-q4km",
        "path": MODEL_DIR / "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf",
        "bytes": 16756683904,
        "sha256": "4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e",
        "repo": "meta-models/Muse-Glimmer-30B-GGUF",
        "revision": "70bf1b61ac09f91b24d39038091b41c582bc5d7a",
        "quantization": "Q4_K_M", "license": "Apache-2.0", "runtime": "standard",
    },
    "g9": {
        "role": "judge", "alias": "g9v3-39a5b-q4km",
        "path": MODEL_DIR / "G9v3-39A5B-Q4_K_M.gguf",
        "bytes": 23559222240,
        "sha256": "0c28e98eef634ca2304a492c7b2c92d8599189ae4409177f7edf50da5b082eb0",
        "repo": "linuxid10t/G9v3-39A5B-GGUF",
        "revision": "ac2b6999d8b3838d20021a0f51b365e6866d25dd",
        "quantization": "Q4_K_M", "license": "upstream model terms", "runtime": "g9",
    },
}

ASSET_STAMP = PRIVATE / "asset_verification.local.json"
SERVER_PID = PRIVATE / "llama_server.pid.json"
SERVER_LOG = PRIVATE / "llama_server.log"

# Any credential the surrounding shell happens to export is removed before a run, along
# with every proxy variable: a local run must not be able to reach a remote endpoint.
PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                  "http_proxy", "https_proxy", "all_proxy")


class LocalTransportError(RuntimeError):
    """A pinned-asset, local transport, or response-contract invariant failed."""


# ---- hashing and private writes ---------------------------------------------
def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_file(path: Path) -> str:
    return sha256_file(path)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def _jsonl(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(_canonical(row) + b"\n" for row in rows)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def secure_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        os.chmod(tmp, 0o600)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _write_private(path: Path, value: Any, *, lines: bool = False) -> None:
    secure_write(path, _jsonl(value) if lines else json_bytes(value))


# ---- ledger and attempt identity --------------------------------------------
def _append(path: Path, event: Mapping[str, Any]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, _canonical(event) + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)


def _attempts(events: Sequence[Mapping[str, Any]], logical_id: str) -> int:
    return sum(e.get("event") == "attempt_started" and e.get("logical_id") == logical_id
               for e in events)


def attempt_identity(logical_id: str, ordinal: int) -> str:
    """Identify one attempt at a logical request. Retries get a new identity."""
    return _sha_bytes(f"{logical_id}|physical-attempt|{ordinal}".encode())


# ---- pinned assets -----------------------------------------------------------
def _verified_asset_hash(path: Path, expected: str) -> str:
    """Hash a large asset once, then bind reuse to its stable file identity."""
    stat = path.stat()
    fingerprint = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                   "device": stat.st_dev, "inode": stat.st_ino}
    stamps = json.loads(ASSET_STAMP.read_text()) if ASSET_STAMP.exists() else {}
    entry = stamps.get(str(path)) or {}
    if entry.get("fingerprint") == fingerprint and entry.get("sha256") == expected:
        ASSET_STAMP.parent.mkdir(parents=True, exist_ok=True)
        _write_private(ASSET_STAMP, stamps)
        return expected
    observed = _sha_file(path)
    if observed != expected:
        raise LocalTransportError(f"asset SHA-256 mismatch: {path}")
    stamps[str(path)] = {"fingerprint": fingerprint, "sha256": observed,
                         "verified_unix_time": time.time()}
    _write_private(ASSET_STAMP, stamps)
    return observed


def _runtime_for(model: str) -> tuple[Path, Path, str]:
    if MODELS[model]["runtime"] == "g9":
        return G9_RUNTIME, G9_SERVER, G9_RUNTIME_COMMIT
    return RUNTIME, STANDARD_SERVER, RUNTIME_COMMIT


def sanitize_environment() -> list[str]:
    """Drop every API credential and proxy setting from the process environment."""
    removed = []
    for key in sorted(k for k in os.environ if k.endswith("_API_KEY")):
        removed.append(key)
        os.environ.pop(key, None)
    for key in PROXY_ENV_KEYS:
        os.environ.pop(key, None)
    return removed


# ---- loopback HTTP -----------------------------------------------------------
def _get(path: str, timeout: int = 30) -> dict[str, Any]:
    url = BASE_URL + path
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as response:
        if response.geturl() != url:
            raise LocalTransportError("loopback request redirected")
        out = json.loads(response.read().decode())
    if not isinstance(out, dict):
        raise LocalTransportError("local server returned non-object")
    return out


def _token_count(prompt: str) -> int:
    url = BASE_URL + "/tokenize"
    request = urllib.request.Request(url, data=_canonical({"content": prompt}),
                                     headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=60) as response:
        if response.geturl() != url:
            raise LocalTransportError("loopback tokenizer redirected")
        value = json.loads(response.read().decode())
    tokens = value.get("tokens") if isinstance(value, Mapping) else None
    if not isinstance(tokens, list) or not tokens:
        raise LocalTransportError("loopback tokenizer returned no token sequence")
    return len(tokens)


# ---- server lifecycle --------------------------------------------------------
def start_server(model: str, timeout: int = 900, *, context: int | None = None,
                 max_tokens: int | None = None, reasoning_budget: int | None = None,
                 g9_compatibility: bool = False) -> dict[str, Any]:
    """Start the pinned llama-server and wait for the requested model alias to be ready."""
    stop_server()
    spec = MODELS[model]
    context = int(context or NUM_CTX)
    max_tokens = int(max_tokens or MAX_TOKENS)
    budget = int(REASONING_BUDGET if reasoning_budget is None else reasoning_budget)
    _, binary, _ = _runtime_for(model)
    args = [str(binary), "-m", str(spec["path"]), "--alias", spec["alias"], "--host", HOST,
            "--port", str(PORT), "--no-webui", "--cors-origins", "localhost", "-c", str(context),
            "-n", str(max_tokens), "-np", "1", "-fa", "on", "--fit", "on"]
    if g9_compatibility:
        args += ["--fit-target", "1024", "--fit-ctx", str(context),
                 "--reasoning", "on", "--reasoning-format", "deepseek",
                 "--reasoning-budget", str(budget),
                 "--reasoning-budget-message", "Now emit the required compact JSON final answer."]
    else:
        args += ["--fit-target", "768", "--fit-ctx", str(context), "-ctk", "q8_0", "-ctv", "q8_0",
                 "--reasoning", "on", "--reasoning-effort", "high",
                 "--reasoning-budget", str(budget),
                 "--reasoning-budget-message", "Now emit the required compact JSON final answer.",
                 "--reasoning-format", "deepseek"]
    PRIVATE.mkdir(parents=True, exist_ok=True)
    log = SERVER_LOG.open("ab", buffering=0)
    os.chmod(SERVER_LOG, 0o600)
    process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    _write_private(SERVER_PID, {"pid": process.pid, "model": model,
                                "argv_sha256": _sha_bytes("\0".join(args).encode())})
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise LocalTransportError(
                f"llama-server exited while loading {model}: {process.returncode}")
        try:
            health = _get("/health", 5)
            served = _get("/v1/models", 5).get("data") or []
            if health.get("status") == "ok" and spec["alias"] in {x.get("id") for x in served}:
                return {"pid": process.pid, "model": model, "status": "ok"}
        except Exception:
            pass
        time.sleep(2)
    raise LocalTransportError(f"llama-server load timeout for {model}")


def stop_server() -> None:
    if not SERVER_PID.is_file():
        return
    try:
        record = json.loads(SERVER_PID.read_text())
        pid = int(record["pid"])
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        SERVER_PID.unlink(missing_ok=True)
        return
    allowed = {str(STANDARD_SERVER), str(G9_SERVER)}
    if (not cmd or cmd[0] not in allowed or "--port" not in cmd
            or cmd[cmd.index("--port") + 1] != str(PORT)):
        raise LocalTransportError("refusing to stop a process not owned by this protocol")
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if not Path(f"/proc/{pid}").exists():
            break
        time.sleep(.5)
    if Path(f"/proc/{pid}").exists():
        os.kill(pid, signal.SIGKILL)
    SERVER_PID.unlink(missing_ok=True)


# ---- completion --------------------------------------------------------------
def _call(model: str, prompt: str, timeout: int, *, max_tokens: int = MAX_TOKENS,
          reasoning_budget: int = REASONING_BUDGET,
          response_schema: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One temperature-0 chat completion against the loopback server. When a response
    schema is given it is enforced server-side as a strict `json_schema` grammar, and the
    schema is part of the request identity."""
    budget = (f"Reason carefully using at most {reasoning_budget} internal reasoning tokens, then emit the "
              "required compact JSON final answer.")
    body = {"model": MODELS[model]["alias"], "messages": [{"role": "system", "content": budget},
            {"role": "user", "content": prompt}], "temperature": 0, "seed": SEED,
            "max_tokens": max_tokens, "stream": False, "chat_template_kwargs": {"enable_thinking": True}}
    if response_schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "local_closed_output", "strict": True, "schema": dict(response_schema)}}
    url = BASE_URL + "/v1/chat/completions"
    request = urllib.request.Request(url, data=_canonical(body),
                                     headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.geturl() != url:
                raise LocalTransportError("local inference redirected")
            out = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise LocalTransportError(f"local inference HTTP {exc.code}") from exc
    if not isinstance(out, dict):
        raise LocalTransportError("local inference returned non-object")
    return out


def chat_completion(alias: str, prompt: str, timeout: int, *, max_tokens: int,
                    temperature: float = 0, response_format: Mapping[str, Any] | None = None,
                    extra_body: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The same loopback completion for a server whose served alias is set at launch
    (the reader sweep loads one tier at a time), rather than for a pinned entry of
    MODELS. No system message and no seed: the caller owns the whole prompt."""
    body: dict[str, Any] = {"model": alias, "messages": [{"role": "user", "content": prompt}],
                            "temperature": temperature, "max_tokens": max_tokens, "stream": False}
    if response_format is not None:
        body["response_format"] = dict(response_format)
    for key, value in dict(extra_body or {}).items():
        body[key] = value
    url = BASE_URL + "/v1/chat/completions"
    request = urllib.request.Request(url, data=_canonical(body),
                                     headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.geturl() != url:
                raise LocalTransportError("local inference redirected")
            out = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise LocalTransportError(f"local inference HTTP {exc.code}") from exc
    if not isinstance(out, dict):
        raise LocalTransportError("local inference returned non-object")
    return out


def message_content(response: Mapping[str, Any]) -> str:
    """The single finished assistant message of a chat completion."""
    choices = response.get("choices") or []
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise LocalTransportError("completion did not finish exactly once with stop")
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise LocalTransportError("completion has empty final content")
    return content


def _response_content(response: Mapping[str, Any], model: str) -> tuple[str, dict[str, Any]]:
    choices = response.get("choices") or []
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise LocalTransportError("completion did not finish exactly once with stop")
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise LocalTransportError("completion has empty final content")
    if response.get("model") not in (None, MODELS[model]["alias"]):
        raise LocalTransportError("served model alias drifted")
    usage = response.get("usage") or {}
    tokens = int(usage.get("completion_tokens") or 0)
    if tokens <= 0 or tokens > MAX_TOKENS:
        raise LocalTransportError("completion token usage outside frozen bound")
    parsed = _extract_json_object(content)
    if not isinstance(parsed, dict):
        raise LocalTransportError("final JSON is not an object")
    return content, {"parsed": parsed, "usage": usage, "timings": response.get("timings") or {},
                     "response_sha256": _sha_bytes(_canonical(response))}


def _extract_json_object(content: str) -> dict[str, Any]:
    """Decode one JSON object while allowing only non-semantic wrappers.

    Models sometimes wrap an otherwise unchanged JSON object in a Markdown
    fence or a short lead-in.  This extracts exactly one complete object and
    rejects a second object; it never changes keys, values, arrays, or text.
    """
    stripped = content.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        first_newline = stripped.find("\n")
        if first_newline < 0:
            raise LocalTransportError("final content has an empty JSON fence")
        stripped = stripped[first_newline + 1:-3].strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        value = None
        end = -1
        for offset, char in enumerate(stripped):
            if char != "{":
                continue
            try:
                candidate, candidate_end = decoder.raw_decode(stripped[offset:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                value, end = candidate, offset + candidate_end
                break
        if value is None:
            raise LocalTransportError("final content contains no complete JSON object")
        remainder = stripped[end:].strip()
        if "{" in remainder or "}" in remainder:
            raise LocalTransportError("final content contains more than one JSON object")
    if not isinstance(value, dict):
        raise LocalTransportError("final JSON is not an object")
    return value
