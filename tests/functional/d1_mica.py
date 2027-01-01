#!/usr/bin/env python3
"""Live HTTP /v1/systemone conformance suite for Mica-v0.5-4B (mica-4b).

Exercises:
  1. /v1/models discovery (text-only decision model)
  2. Noul primitive (calibrated probability in [0, 1])
  3. Single Choice primitive (argmax choice, normalized probabilities, confidence)
  4. Multi Choice (`multi: true`) primitive (inclusion, selected, count_distribution, expected_count)
  5. Score primitive with `allow_cannot_grade: true`
  6. Per-question `abstain_threshold` (triggers `abstain: true` + `confidence_pmax`)
  7. Top-level `abstain_threshold` -> HTTP 400
  8. Text-only rejection (`images: []`) -> HTTP 400
  9. Oversized input exceeding context -> HTTP 400 (`invalid_request_error`, `context_length_exceeded`)
 10. In-flight client disconnect -> HTTP 499 / server cancellation + clean post-cancel recovery
 11. `--seqs 8` batched shared-prefix suffix execution (>8 questions + agreement with single-question calls)
 12. Shared-state prefix cache reuse across consecutive requests

Usage:
  # Against an already-running `gufo serve decision` instance:
  python3 tests/functional/d1_mica.py --url http://127.0.0.1:8080 --context 8192

  # Or spawn and manage `gufo serve decision` automatically:
  python3 tests/functional/d1_mica.py \
    --gufo /path/to/gufo \
    --model /mnt/offl/models/Mica-v0.5-4B/mica-v0.5-4b-Q8_0.gguf \
    --context 8192 --seqs 8
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def require(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any] | str, float]:
    url = base_url.rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            elapsed = time.perf_counter() - t0
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body), elapsed
            except json.JSONDecodeError:
                return resp.status, body, elapsed
    except urllib.error.HTTPError as err:
        elapsed = time.perf_counter() - t0
        body = err.read().decode("utf-8", errors="replace")
        try:
            return err.code, json.loads(body), elapsed
        except json.JSONDecodeError:
            return err.code, body, elapsed


def wait_ready(base_url: str, proc: subprocess.Popen[str] | None, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            fail(f"gufo server exited early with code {proc.returncode}")
        try:
            status, _, _ = http_json(base_url, "GET", "/ready", timeout=2.0)
            if status == 200:
                return
            last_err = f"HTTP {status}"
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
        time.sleep(0.25)
    fail(f"server did not become ready within {timeout_s}s (last error: {last_err})")


def build_long_text(target_words: int, seed_tag: str) -> str:
    sentences = [
        "Service telemetry reported elevated tail latency on shard alpha during nightly compaction.",
        "Operators verified the primary ledger checksum matched the archived snapshot without drift.",
        "Canary nodes in region west passed synthetic readiness probes after rolling restart.",
        "Queue depth remained below the warning threshold while ingestion workers drained backlog.",
        "Incident review noted that manual failover remained disabled under change freeze policy.",
        "Storage controllers flushed writeback buffers before entering maintenance window.",
        "Audit logs confirmed no unauthorized credential rotation occurred during the deployment.",
        "Capacity planners reserved sixteen gigabytes of unified memory headroom for system tasks.",
    ]
    out: list[str] = [f"Document {seed_tag}."]
    words = 2
    idx = 0
    while words < target_words:
        s = f"[{idx}] {sentences[idx % len(sentences)]}"
        out.append(s)
        words += len(s.split())
        idx += 1
    return " ".join(out)


def send_and_abort_inflight(base_url: str, payload: dict[str, Any], abort_after_s: float) -> None:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    body = json.dumps(payload).encode("utf-8")
    raw_req = (
        f"POST /v1/systemone HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    ).encode("ascii") + body

    sock = socket.create_connection((host, port), timeout=10.0)
    try:
        sock.sendall(raw_req)
        time.sleep(abort_after_s)
        # Send TCP RST (SO_LINGER onoff=1, linger=0) or immediate close so the
        # server observes disconnect while prefill is still running.
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    finally:
        sock.close()


def run_suite(
    base_url: str,
    context_tokens: int,
    server_log_path: Path | None = None,
    long_input_mode: bool = False,
) -> dict[str, Any]:
    receipt: dict[str, Any] = {"checks": {}}

    # 1. /v1/models discovery
    status, models_body, _ = http_json(base_url, "GET", "/v1/models")
    require(status == 200 and isinstance(models_body, dict), f"/v1/models failed: {status} {models_body}")
    model_ids = [m.get("id") for m in models_body.get("data", []) if isinstance(m, dict)]
    require(len(model_ids) >= 1, f"/v1/models returned empty data: {models_body}")
    receipt["checks"]["models"] = {"status": status, "ids": model_ids}
    print(f"[PASS] /v1/models: {model_ids}")

    # 2. Noul + single Choice + multi Choice + Score(allow_cannot_grade) + per-question abstain_threshold
    req_primitives = {
        "state": {
            "service": "billing-api",
            "status": "degraded",
            "error_rate_pct": 14.2,
            "region": "us-east",
            "alerts": ["high_5xx", "db_pool_exhausted"],
            "note": "Primary database connection pool is saturated; cache hit ratio is normal.",
        },
        "questions": {
            "is_degraded": {
                "type": "noul",
                "instructions": "Is the billing-api service currently degraded?",
            },
            "is_healthy_abstain": {
                "type": "noul",
                "instructions": "Is the billing-api service operating with zero errors?",
                "abstain_threshold": 0.999999,
            },
            "root_cause": {
                "type": "choice",
                "instructions": "Which component is the primary bottleneck?",
                "criteria": {
                    "db_pool": "Database connection pool exhaustion",
                    "cache": "Cache hit ratio collapse",
                    "dns": "DNS resolution timeout",
                },
            },
            "active_alerts": {
                "type": "choice",
                "multi": True,
                "instructions": "Which alerts are currently active for billing-api?",
                "criteria": {
                    "high_5xx": "Elevated HTTP 5xx error rate",
                    "db_pool_exhausted": "Database connection pool exhausted",
                    "disk_full": "Root filesystem out of space",
                },
            },
            "severity_score": {
                "type": "score",
                "instructions": "Rate the operational severity of this incident from minor to complete outage.",
                "criteria": [
                    "Minor cosmetic issue",
                    "Low impact",
                    "Moderate degradation",
                    "High impact customer-facing degradation",
                    "Complete outage",
                ],
                "allow_cannot_grade": True,
            },
        },
    }
    status, body, elapsed = http_json(base_url, "POST", "/v1/systemone", req_primitives)
    require(status == 200 and isinstance(body, dict), f"primitives request failed: {status} {body}")
    answers = body.get("answers", {})
    require(isinstance(answers, dict), f"missing answers dict: {body}")

    # Validate Noul
    noul = answers.get("is_degraded", {})
    require(noul.get("type") == "noul", f"bad noul type: {noul}")
    require(0.5 < float(noul["noul"]) <= 1.0, f"expected high degraded prob, got {noul}")

    # Validate per-question abstain_threshold
    abstain_ans = answers.get("is_healthy_abstain", {})
    require(abstain_ans.get("type") == "noul", f"bad abstain noul type: {abstain_ans}")
    require("abstain" in abstain_ans and isinstance(abstain_ans["abstain"], bool), f"missing abstain bool: {abstain_ans}")
    require("confidence_pmax" in abstain_ans, f"missing confidence_pmax: {abstain_ans}")
    require(abstain_ans["abstain"] is True, f"expected abstain=true for threshold 0.999999, got {abstain_ans}")

    # Validate single Choice
    choice = answers.get("root_cause", {})
    require(choice.get("type") == "choice", f"bad choice type: {choice}")
    require(choice.get("choice") == "db_pool", f"expected db_pool choice, got {choice}")
    probs = choice.get("probabilities", {})
    require(abs(sum(probs.values()) - 1.0) < 1e-5, f"choice probs do not sum to 1: {probs}")
    require("confidence" in choice, f"missing confidence in choice: {choice}")

    # Validate multi: true Choice
    multi = answers.get("active_alerts", {})
    require(multi.get("type") == "choice" and multi.get("multi") is True, f"bad multi choice: {multi}")
    inclusion = multi.get("inclusion", {})
    require(set(inclusion.keys()) == {"high_5xx", "db_pool_exhausted", "disk_full"}, f"bad inclusion keys: {inclusion}")
    require(inclusion["high_5xx"] > 0.5 and inclusion["db_pool_exhausted"] > 0.5 and inclusion["disk_full"] < 0.5,
            f"unexpected multi inclusion probs: {inclusion}")
    count_dist = multi.get("count_distribution", [])
    require(len(count_dist) == 4 and abs(sum(count_dist) - 1.0) < 1e-5, f"bad count_distribution: {count_dist}")
    expected_count = float(multi.get("expected_count", -1.0))
    require(abs(expected_count - sum(inclusion.values())) < 1e-5, f"expected_count mismatch: {multi}")
    require("high_5xx" in multi.get("selected", []) and "db_pool_exhausted" in multi.get("selected", []),
            f"bad multi selected: {multi}")

    # Validate Score + allow_cannot_grade
    score = answers.get("severity_score", {})
    require(score.get("type") == "score", f"bad score type: {score}")
    score_probs = score.get("probabilities", {})
    require("cannot_grade_probability" in score, f"allow_cannot_grade absent from score response: {score}")
    cg_prob = float(score["cannot_grade_probability"])
    require(0.0 <= cg_prob <= 1.0, f"invalid cannot_grade_probability: {cg_prob}")
    require(abs(sum(score_probs.values()) + cg_prob - 1.0) < 1e-5,
            f"score probs + cannot_grade_probability do not sum to 1: {score_probs} + {cg_prob}")

    receipt["checks"]["primitives"] = {
        "status": 200,
        "elapsed_s": round(elapsed, 4),
        "is_degraded": round(float(noul["noul"]), 6),
        "abstain": abstain_ans["abstain"],
        "root_cause": choice["choice"],
        "multi_selected": multi["selected"],
        "score": score.get("score"),
        "cannot_grade_probability": round(cg_prob, 6),
    }
    print(f"[PASS] Primitives (Noul, Choice, multi Choice, Score+allow_cannot_grade, abstain_threshold) in {elapsed*1000:.1f} ms")

    # 3. Top-level abstain_threshold -> HTTP 400
    bad_top_abstain = {
        "state": "Simple state.",
        "abstain_threshold": 0.8,
        "questions": {"q": {"type": "noul", "instructions": "True?"}},
    }
    status, body, _ = http_json(base_url, "POST", "/v1/systemone", bad_top_abstain)
    require(status == 400, f"top-level abstain_threshold expected 400, got {status}: {body}")
    receipt["checks"]["top_level_abstain_400"] = {"status": status}
    print(f"[PASS] Top-level abstain_threshold rejected with HTTP {status}")

    # 4. Text-only images rejection -> HTTP 400
    bad_images = {
        "state": "Simple state.",
        "images": [],
        "questions": {"q": {"type": "noul", "instructions": "True?"}},
    }
    status, body, _ = http_json(base_url, "POST", "/v1/systemone", bad_images)
    require(status == 400, f"images field expected 400, got {status}: {body}")
    receipt["checks"]["images_400"] = {"status": status}
    print(f"[PASS] Text-only images rejection returned HTTP {status}")

    # 5. Oversized input -> HTTP 400 invalid_request_error / context_length_exceeded
    oversized_state = build_long_text(int(context_tokens * 1.35) + 256, "oversized")
    req_400 = {
        "state": oversized_state,
        "questions": {"q": {"type": "noul", "instructions": "Does this exceed context?"}},
    }
    status, body, _ = http_json(base_url, "POST", "/v1/systemone", req_400)
    require(status == 400, f"oversized input expected 400, got {status}: {body}")
    require(isinstance(body, dict) and isinstance(body.get("error"), dict), f"400 missing error object: {body}")
    err_obj = body["error"]
    require(err_obj.get("type") == "invalid_request_error", f"400 bad error.type: {err_obj}")
    require(err_obj.get("code") == "context_length_exceeded", f"400 bad error.code: {err_obj}")
    receipt["checks"]["oversized_400"] = {"status": status, "error_type": err_obj.get("type"), "error_code": err_obj.get("code")}
    print(f"[PASS] Oversized input returned HTTP 400 (type={err_obj.get('type')}, code={err_obj.get('code')})")

    # 6. --seqs 8 batching (>8 questions sharing one state) + agreement with single-question calls
    batch_state = build_long_text(350, "seqs8-batch") + " Final verdict: deployment approved by security and release teams."
    batch_questions: dict[str, Any] = {}
    for i in range(12):
        batch_questions[f"q{i:02d}"] = {
            "type": "noul",
            "instructions": f"Question #{i}: Was the deployment approved by the security team?",
        }
    status, batch_body, batch_elapsed = http_json(
        base_url, "POST", "/v1/systemone", {"state": batch_state, "questions": batch_questions}
    )
    require(status == 200 and isinstance(batch_body, dict), f"--seqs 8 batch failed: {status} {batch_body}")
    batch_answers = batch_body["answers"]
    require(len(batch_answers) == 12, f"expected 12 batched answers, got {len(batch_answers)}")

    # Compare 3 sampled questions run individually against the 12-question batched call
    max_batch_diff = 0.0
    for qk in ("q00", "q07", "q11"):
        status_s, single_body, _ = http_json(
            base_url,
            "POST",
            "/v1/systemone",
            {"state": batch_state, "questions": {qk: batch_questions[qk]}},
        )
        require(status_s == 200 and isinstance(single_body, dict), f"single compare {qk} failed: {status_s}")
        p_batch = float(batch_answers[qk]["noul"])
        p_single = float(single_body["answers"][qk]["noul"])
        diff = abs(p_batch - p_single)
        max_batch_diff = max(max_batch_diff, diff)
        require(diff <= 5e-3, f"batched vs single mismatch on {qk}: batch={p_batch}, single={p_single}, diff={diff}")
    receipt["checks"]["seqs8_batching"] = {
        "questions": 12,
        "elapsed_s": round(batch_elapsed, 4),
        "max_abs_diff_vs_single": round(max_batch_diff, 8),
    }
    print(f"[PASS] --seqs 8 batching (12 questions in {batch_elapsed*1000:.1f} ms, max |Δp| vs single = {max_batch_diff:.2e})")

    # 7. Shared-state prefix cache reuse across consecutive requests
    cache_words = min(1400, max(500, int(context_tokens * 0.4)))
    cache_state = build_long_text(cache_words, "cache-reuse") + " Secret marker: ORBIT-77 is active."
    req_cold = {
        "state": cache_state,
        "questions": {"q1": {"type": "noul", "instructions": "Is ORBIT-77 active according to the document?"}},
    }
    req_warm = {
        "state": cache_state,
        "questions": {"q2": {"type": "noul", "instructions": "Does the document mention shard alpha telemetry?"}},
    }
    req_repeat = {
        "state": cache_state,
        "questions": {"q1": {"type": "noul", "instructions": "Is ORBIT-77 active according to the document?"}},
    }
    s1, b1, t_cold = http_json(base_url, "POST", "/v1/systemone", req_cold)
    s2, b2, t_warm = http_json(base_url, "POST", "/v1/systemone", req_warm)
    s3, b3, t_repeat = http_json(base_url, "POST", "/v1/systemone", req_repeat)
    require(s1 == 200 and s2 == 200 and s3 == 200, f"cache reuse HTTP failed: {s1}, {s2}, {s3}")
    p_cold = float(b1["answers"]["q1"]["noul"])
    p_repeat = float(b3["answers"]["q1"]["noul"])
    require(p_cold > 0.5 and float(b2["answers"]["q2"]["noul"]) > 0.5, f"cache reuse wrong answers: {b1}, {b2}")
    require(abs(p_cold - p_repeat) <= 1e-5, f"cache reuse non-deterministic repeat: cold={p_cold} vs warm={p_repeat}")
    require(t_warm < t_cold, f"expected warm cached state ({t_warm:.4f}s) to be faster than cold ({t_cold:.4f}s)")
    receipt["checks"]["cache_reuse"] = {
        "cold_s": round(t_cold, 4),
        "warm_s": round(t_warm, 4),
        "repeat_s": round(t_repeat, 4),
        "speedup": round(t_cold / max(t_warm, 1e-6), 2),
        "repeat_abs_diff": round(abs(p_cold - p_repeat), 8),
    }
    print(f"[PASS] Cache reuse: cold={t_cold*1000:.1f} ms -> warm={t_warm*1000:.1f} ms ({t_cold/max(t_warm,1e-6):.2f}x), repeat Δ={abs(p_cold-p_repeat):.2e}")

    # 8. In-flight client disconnect -> 499 + clean post-cancel recovery
    cancel_words = min(2800, max(1200, int(context_tokens * 0.6)))
    cancel_state = build_long_text(cancel_words, f"cancel-{time.time_ns()}")
    cancel_questions = {
        f"c{i:02d}": {"type": "noul", "instructions": f"Cancel probe question {i}: Is shard alpha degraded?"}
        for i in range(16)
    }
    log_offset = server_log_path.stat().st_size if (server_log_path and server_log_path.exists()) else 0
    send_and_abort_inflight(
        base_url,
        {"state": cancel_state, "questions": cancel_questions},
        abort_after_s=0.05,
    )
    # Give the server a brief moment to observe the disconnect and flush logs.
    time.sleep(0.35)

    # Confirm server recovers cleanly and answers a normal request immediately.
    s_rec, b_rec, t_rec = http_json(
        base_url,
        "POST",
        "/v1/systemone",
        {
            "state": "Recovery check: all systems nominal.",
            "questions": {"ok": {"type": "noul", "instructions": "Are all systems nominal?"}},
        },
    )
    require(s_rec == 200 and isinstance(b_rec, dict), f"post-cancel recovery failed: {s_rec} {b_rec}")
    require(float(b_rec["answers"]["ok"]["noul"]) > 0.5, f"post-cancel bad answer: {b_rec}")

    saw_499_log = None
    if server_log_path and server_log_path.exists():
        # Retry briefly if log line flushes right after request unwinds
        deadline = time.monotonic() + 2.0
        saw_499_log = False
        while time.monotonic() < deadline:
            new_log = server_log_path.read_text(encoding="utf-8", errors="replace")[log_offset:]
            if "499" in new_log or "cancel" in new_log.lower():
                saw_499_log = True
                break
            time.sleep(0.1)
        require(saw_499_log, f"server log did not record 499/cancel after in-flight disconnect:\n{new_log[-1000:]}")
    receipt["checks"]["inflight_cancel_499"] = {
        "saw_499_or_cancel_in_log": saw_499_log,
        "post_cancel_recovery_status": s_rec,
        "post_cancel_recovery_s": round(t_rec, 4),
    }
    print(f"[PASS] In-flight client disconnect (499/cancel log={saw_499_log}) + clean recovery ({t_rec*1000:.1f} ms)")

    # 13. When running with --long-input, verify growing multi-turn transcript
    # incremental `long_start` cache parity vs cold + short/long mode switching.
    if long_input_mode:
        entries = [
            f"[turn {i:03d}] service=worker-{i%9} status=ok p95={10 + (i * 5) % 25}ms "
            f"note='validated shard checksum {i:04x} without errors or retries.'"
            for i in range(1, 95)
        ]
        turn_states = [
            {"transcript": "\n".join(entries[:60])},
            {"transcript": "\n".join(entries[:75])},
            {"transcript": "\n".join(entries[:90])},
        ]
        turn_q = {
            "has_error": {
                "type": "noul",
                "instructions": "Does `transcript` report any error or outage?",
            }
        }
        # Bust cache, then run growing turns back-to-back (incremental)
        http_json(base_url, "POST", "/v1/systemone", {"state": {"bust": "grow_start"}, "questions": turn_q})
        inc_probs: list[float] = []
        inc_ms: list[float] = []
        for st in turn_states:
            s_i, b_i, t_i = http_json(base_url, "POST", "/v1/systemone", {"state": st, "questions": turn_q})
            require(s_i == 200 and isinstance(b_i, dict), f"long-input incremental turn failed: {s_i} {b_i}")
            inc_probs.append(float(b_i["answers"]["has_error"]["noul"]))
            inc_ms.append(t_i * 1000.0)
        # Re-run each turn cold (bust cache before each) and assert parity <= 1e-4
        cold_probs: list[float] = []
        cold_ms: list[float] = []
        for idx, st in enumerate(turn_states):
            http_json(base_url, "POST", "/v1/systemone", {"state": {"bust": f"cold_{idx}"}, "questions": turn_q})
            s_c, b_c, t_c = http_json(base_url, "POST", "/v1/systemone", {"state": st, "questions": turn_q})
            require(s_c == 200 and isinstance(b_c, dict), f"long-input cold turn failed: {s_c} {b_c}")
            cold_probs.append(float(b_c["answers"]["has_error"]["noul"]))
            cold_ms.append(t_c * 1000.0)
        max_dp = max(abs(a - b) for a, b in zip(inc_probs, cold_probs))
        require(max_dp <= 1e-4, f"long-input incremental cache drifted from cold: max|dp|={max_dp}")
        receipt["checks"]["long_input_growing_transcript"] = {
            "max_abs_dp_vs_cold": max_dp,
            "inc_ms": [round(x, 1) for x in inc_ms],
            "cold_ms": [round(x, 1) for x in cold_ms],
        }
        print(
            f"[PASS] --long-input growing 3-turn transcript incremental cache "
            f"(max|dp|={max_dp:.2e}, T3 cold={cold_ms[-1]:.1f}ms vs inc={inc_ms[-1]:.1f}ms)"
        )

    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Live HTTP /v1/systemone conformance suite for mica-4b")
    parser.add_argument("--url", help="Base URL of an already-running gufo serve decision server")
    parser.add_argument("--server-log", help="Optional path to server log for verifying 499 cancel event")
    parser.add_argument("--gufo", help="Path to gufo binary (spawns a temporary server if --url is omitted)")
    parser.add_argument("--model", help="Path to Mica GGUF model (required with --gufo)")
    parser.add_argument("--context", type=int, default=8192, help="Context token limit (default: 8192)")
    parser.add_argument("--seqs", type=int, default=8, help="--seqs value when spawning gufo (default: 8)")
    parser.add_argument("--long-input", action="store_true", help="Enable --long-input (cut=20, ext=128) and run growing-transcript checks")
    parser.add_argument("--extensions-dir", help="Optional GUFO_EXTENSIONS_DIR for loadable module testing")
    parser.add_argument("--ready-timeout", type=float, default=120.0, help="Seconds to wait for /ready")
    parser.add_argument("--receipt-json", help="Optional path to write machine-readable receipt JSON")
    args = parser.parse_args()

    if not args.url and not (args.gufo and args.model):
        parser.error("Provide either --url or both --gufo and --model")

    proc: subprocess.Popen[str] | None = None
    temp_log: Path | None = None
    try:
        if args.url:
            base_url = args.url
            log_path = Path(args.server_log) if args.server_log else None
            wait_ready(base_url, None, args.ready_timeout)
        else:
            port = find_free_port()
            base_url = f"http://127.0.0.1:{port}"
            fd, tmp_name = tempfile.mkstemp(prefix="d1_mica_server_", suffix=".log")
            os.close(fd)
            temp_log = Path(tmp_name)
            log_path = temp_log
            env = os.environ.copy()
            if args.extensions_dir:
                env["GUFO_EXTENSIONS_DIR"] = args.extensions_dir
            cmd = [
                args.gufo,
                "serve",
                "decision",
                "--model",
                args.model,
                "--context",
                str(args.context),
                "--seqs",
                str(args.seqs),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
            if args.long_input:
                cmd.append("--long-input")
            with temp_log.open("w", encoding="utf-8") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=env,
                    text=True,
                )
            wait_ready(base_url, proc, args.ready_timeout)

        receipt = run_suite(base_url, args.context, log_path, long_input_mode=args.long_input)
        receipt["passed"] = True
        if args.receipt_json:
            Path(args.receipt_json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("d1_mica.py: ALL CONFORMANCE CHECKS PASSED")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if temp_log is not None and temp_log.exists():
            try:
                temp_log.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
