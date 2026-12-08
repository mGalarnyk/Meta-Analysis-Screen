#!/usr/bin/env python3
"""Nemotron generation with an all-topic pilot and offline review diagnostics.

Builds pin either a supplied config or a completed matching Qwen baseline.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import fcntl
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request

import yaml

MODEL = "nemotron-3-nano:30b"
TOKENIZER = "meta-llama/Meta-Llama-3-8B-Instruct"
REPO = Path(__file__).resolve().parents[1]
LICENSE_VALIDATOR = REPO / "scripts/validate_licenses.py"
DEMO_FINALIZER = REPO / "scripts/finalize_demo.py"
# Load the sibling by its exact path; never change the scientific package or sys.path.
_completion_spec = importlib.util.spec_from_file_location("ablation_completion", LICENSE_VALIDATOR)
_completion = importlib.util.module_from_spec(_completion_spec)
_completion_spec.loader.exec_module(_completion)
construction_status = _completion.construction_status


def upstream_host():
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    parsed = urllib.parse.urlparse(host)
    if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("This ablation requires a local Ollama server.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise ValueError("Use a plain local Ollama host URL without credentials, queries or paths.")
    return host.rstrip("/")


def request_payload(path, payload):
    """Apply the model-specific request control without touching scientific prompts."""
    body = copy.deepcopy(payload)
    if path == "/api/chat":
        if body.get("model") != MODEL or body.get("stream") is True:
            raise ValueError("The Nemotron bridge accepts only non-streaming Nano chat requests.")
        body["think"] = False
        body["stream"] = False
    return body


def bridge_response(path, content):
    if path == "/api/chat":
        response = json.loads(content)
        if response.get("message", {}).get("thinking"):
            raise ValueError("Ollama returned reasoning despite think=false; generation refused.")
    return content


@contextmanager
def nemotron_api(upstream, root):
    """Process-local API bridge: only Nemotron children use its loopback address.

    Keeping request adaptation outside meta_screening preserves the active Qwen
    code hash. The launcher hash and request control are pinned in the run plan.
    No prompts, source text or credentials are recorded by this bridge.
    """
    counts = {"chat_requests": 0}
    mutex = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def forward(self):
            path = self.path
            allowed = {"GET": {"/api/tags", "/api/ps", "/api/version"},
                       "POST": {"/api/chat", "/api/show"}}
            if path not in allowed[self.command]:
                self.reply(404, b'{"error":"Unsupported Nemotron bridge endpoint"}')
                return
            try:
                data = None
                if self.command == "POST":
                    payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    data = json.dumps(request_payload(path, payload)).encode()
                request = urllib.request.Request(upstream + path, data=data, method=self.command,
                                                 headers={"Content-Type": "application/json"})
                if path == "/api/chat":
                    with mutex:
                        counts["chat_requests"] += 1
                with urllib.request.urlopen(request, timeout=300) as response:
                    content = bridge_response(path, response.read())
                    self.reply(response.status, content)
            except urllib.error.HTTPError as exc:
                self.reply(exc.code, exc.read())
            except (ValueError, OSError, urllib.error.URLError) as exc:
                self.reply(502, json.dumps({"error": str(exc)}).encode())

        def reply(self, status, content):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        do_GET = forward
        do_POST = forward

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        yield endpoint
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
        with (root / "transport_sessions.jsonl").open("a") as handle:
            handle.write(json.dumps({"model": MODEL, "think": False, "upstream": upstream,
                                     "launcher_sha256": sha(__file__), **counts}) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def require_pass(path):
    if not Path(path).is_file() or read_json(path).get("passed") is not True:
        raise ValueError(f"Required passing report is unavailable: {path}")


def pilot_coverage(root, config):
    from meta_screening.release_check import clean_topic_coverage

    split_dir = root / "splits"
    cfg = yaml.safe_load(config.read_text())
    coverage = clean_topic_coverage(
        split_dir, [topic["topic_id"] for topic in cfg["topics"]], parquet=False,
        minimum_reviews_per_topic=1, require_each_split=False,
    )
    path = split_dir / "pilot_coverage_report.json"
    path.write_text(json.dumps(coverage, indent=2) + "\n")
    if not coverage["passed"]:
        raise ValueError(f"Pilot has no clean review group with both labels for "
                         f"{', '.join(coverage['underpowered_topics'])}. Report: {path}")
    return coverage


def complete_coverage(root):
    from meta_screening.release_check import clean_topic_coverage

    splits = root / "splits"
    cfg = yaml.safe_load((splits / "config_snapshot.yaml").read_text())
    return clean_topic_coverage(
        splits, [topic["topic_id"] for topic in cfg["topics"]], parquet=True,
        minimum_reviews_per_topic=int(cfg["split"].get("min_meta_analyses_per_topic", 1)),
        require_each_split=True,
    )


def baseline_inputs(root):
    """Require completed sound construction; publication has a separate gate."""
    from meta_screening.config_inputs import package_fingerprint
    from meta_screening.generation_quality import fingerprint

    root = Path(root).resolve()
    try:
        construction_status(root)
    except OSError as exc:
        raise ValueError(f"Required construction report is unavailable: {exc.filename}") from exc
    checkpoint = read_json(root / "splits/checkpoint/run_config.json")
    cfg = yaml.safe_load((root / "splits/config_snapshot.yaml").read_text())
    if checkpoint["code_sha256"] != package_fingerprint():
        raise ValueError("Package differs from the Qwen baseline; use its frozen implementation.")
    if checkpoint["configuration_sha256"] != fingerprint(cfg):
        raise ValueError("Qwen configuration snapshot differs from its checkpoint.")
    llm = cfg["llm"]
    if (llm["model"], llm["temperature"], llm["seed"]) != ("qwen2.5:14b", 0, 42):
        raise ValueError("Expected the completed Qwen temperature-0, seed-42 baseline.")
    return cfg, checkpoint


def configs_for(cfg, digest, root, pilot_targets):
    """Derive configs without maintaining another copy of the scientific gates."""
    full = copy.deepcopy(cfg)
    full["llm"]["model"] = MODEL
    full["llm"]["expected_digest"] = digest
    full["ablation_transport"] = {"model": MODEL, "think": False,
                                  "launcher_sha256": sha(__file__)}
    full["paths"]["raw_csv"] = str(root / "full/raw.csv")
    full["paths"]["split_dir"] = str(root / "full/splits")
    smoke = copy.deepcopy(full)
    smoke["dataset"]["validation_profile"] = "smoke"
    smoke["retrieval"]["num_meta_analyses_per_topic"] = pilot_targets
    smoke["split"]["min_meta_analyses_per_topic"] = 1
    smoke["paths"]["raw_csv"] = str(root / "smoke/raw.csv")
    smoke["paths"]["split_dir"] = str(root / "smoke/splits")
    return full, smoke


def as_dict(value):
    return value.model_dump() if hasattr(value, "model_dump") else value


def model_digest(client):
    models = as_dict(client.list()).get("models", [])
    for entry in models:
        entry = as_dict(entry)
        if (entry.get("model") or entry.get("name")) == MODEL:
            digest = entry.get("digest", "")
            if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
                return digest
    raise ValueError(f"No valid local digest for {MODEL}; model preparation failed.")


def probe_model(client):
    """Two small owner-run compatibility calls, using production decoding limits."""
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"], "additionalProperties": False}
    checks = []
    for structured in (False, True):
        extra = {"format": schema} if structured else {}
        response = as_dict(client.chat(
            model=MODEL,
            messages=[{"role": "user", "content": 'Return exactly this JSON object: {"ok": true}'}],
            options={"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1200},
            think=False,
            **extra,
        ))
        message = as_dict(response["message"])
        if message.get("thinking"):
            raise ValueError("Unexpected reasoning output; this profile requires think=false.")
        used = response.get("prompt_eval_count")
        if type(used) is not int or used > 8192 - 1200 - 128 or response.get("done_reason") == "length":
            raise ValueError("Nemotron probe has missing/exhausted context usage or truncated output.")
        if json.loads(message["content"]) != {"ok": True}:
            raise ValueError("Nemotron did not return the expected JSON object.")
        checks.append({"structured": structured, "prompt_tokens": used,
                       "output_tokens": response.get("eval_count")})
    resident = next((as_dict(m) for m in as_dict(client.ps()).get("models", [])
                     if as_dict(m).get("model", as_dict(m).get("name")) == MODEL), None)
    if not resident or not resident.get("size") or resident.get("size_vram", 0) < resident["size"] * 0.99:
        raise ValueError("Nemotron is not fully GPU-resident; inspect `ollama ps` before generation.")
    return {"passed": True, "checks": checks, "gpu": resident}


def run(argv, log, *, ollama_host=None):
    print("+ " + " ".join(map(str, argv)), flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if ollama_host is not None:
        env["OLLAMA_HOST"] = ollama_host
    with Path(log).open("a") as handle:
        child = subprocess.Popen(list(map(str, argv)), stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, env=env)
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            code = child.wait()
        except KeyboardInterrupt:
            child.send_signal(signal.SIGINT)
            child.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, argv)


def execute(root, stage, cfg, cap, log, *, ollama_host, timing=None):
    report = root / ("splits/smoke_ready_report.json" if stage == "smoke"
                     else "independent_verification.json")
    checkpoint = root / "splits/checkpoint/run_config.json"
    def finish():
        from contextlib import nullcontext

        measurement = timing.measure(f"{root.name}_demo_finalize") if timing else nullcontext()
        with measurement:
            run([sys.executable, DEMO_FINALIZER, "--run", root], log)
        require_pass(root / "demo_ready_report.json")
        status = construction_status(root)
        status["demo_report_sha256"] = sha(root / "demo_ready_report.json")
        (root / "generation_complete_report.json").write_text(json.dumps(status, indent=2) + "\n")
        return status

    if stage == "full" and (root / "demo_ready_report.json").is_file():
        status = construction_status(root)
        print(f"[full] Verified completed demo: {root}", flush=True)
        return status
    if report.is_file() and read_json(report).get("passed") is True:
        if stage == "full":
            require_pass(root / "splits/dataset_ready_report.json")
        print(f"[{stage}] Already passed: {report}", flush=True)
        return finish() if stage == "full" else pilot_coverage(root, cfg)
    if stage == "full" and (root / "splits/dataset_ready_report.json").is_file():
        try:
            status = finish()
        except (OSError, ValueError):
            pass
        else:
            print("[full] Generation already complete; publication status is separate.", flush=True)
            return status
    mode = "resume" if checkpoint.is_file() else "build"
    argv = [sys.executable, "-m", "meta_screening.cli", mode, "--config", cfg,
            "--output-dir", root, "--num-per-topic", cap, "--add-token-counts",
            "--token-batch-size", 8, "--tokenizer", TOKENIZER]
    try:
        run(argv, log, ollama_host=ollama_host)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 75 or stage != "full":
            raise
        try:
            status = finish()
        except (OSError, ValueError):
            raise
        print("[full] Demo data checks complete.", flush=True)
        return status
    if stage == "full":
        return finish()
    require_pass(report)
    return pilot_coverage(root, cfg)


def run_topic_pilot(args):
    """Run the smoke builder for one topic, with an explicit retrieval budget."""
    import ollama
    from meta_screening.cli import resolve_config_path

    root = args.output_dir.resolve()
    if not 1 <= args.candidate_record_cap <= 9999:
        raise ValueError("--candidate-record-cap must be between 1 and 9999.")
    config = resolve_config_path(args.config)
    cfg = yaml.safe_load(config.read_text())
    cfg["topics"] = [topic for topic in cfg["topics"] if topic["topic_id"] == args.topic]
    if len(cfg["topics"]) != 1:
        raise ValueError(f"Expected one configured topic named {args.topic}.")
    upstream = upstream_host()
    digest = model_digest(ollama.Client(host=upstream, timeout=300))
    _, smoke = configs_for(cfg, digest, root, args.pilot_targets)
    smoke["retrieval"]["nonref_search_max_records"] = args.candidate_record_cap
    root.mkdir(parents=True, exist_ok=False)
    path = root / "smoke.yaml"
    path.write_text(yaml.safe_dump(smoke, sort_keys=False))
    with nemotron_api(upstream, root) as endpoint:
        if args.target_pmid:
            argv = [sys.executable, "-m", "meta_screening.quality_pilot", "--config", path,
                    "--out", root / "diagnostic", "--stop-at-minimum-nonrefs",
                    "--max-targets-per-topic", str(args.pilot_targets)]
            for pmid in args.target_pmid:
                argv.extend(["--target-pmid", pmid])
            run(argv, root / "build.log", ollama_host=endpoint)
        else:
            execute(root / "smoke", "smoke", path, args.pilot_targets, root / "build.log",
                    ollama_host=endpoint)
    return 0


def independent_inputs(value, num_per_topic):
    from meta_screening.cli import resolve_config_path
    from meta_screening.config_inputs import package_fingerprint
    from meta_screening.dataset_builder import _require_config

    path = resolve_config_path(value).resolve()
    cfg = yaml.safe_load(path.read_text())
    _require_config(cfg)
    if not cfg.get("generation_quality", {}).get("enabled"):
        raise ValueError("Independent Nemotron generation requires generation quality checks.")
    if cfg["llm"].get("temperature") != 0 or cfg["llm"].get("seed") != 42:
        raise ValueError("Nemotron generation requires temperature 0 and seed 42.")
    for key in ("source_cache_dirs", "llm_cache_files"):
        if cfg.get("generation_quality", {}).get(key):
            raise ValueError(f"Independent Nemotron generation cannot reuse {key}.")
    cap = num_per_topic if num_per_topic is not None else int(cfg["retrieval"]["num_meta_analyses_per_topic"])
    if cap < 1:
        raise ValueError("--num-per-topic must be positive.")
    cfg["retrieval"]["num_meta_analyses_per_topic"] = cap
    inputs = {"input_mode": "independent_config", "source_config": str(path),
              "source_config_sha256": sha(path), "full_targets_per_topic": cap,
              "code_sha256": package_fingerprint()}
    return cfg, inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "resume", "pilot", "inspect"])
    parser.add_argument("--baseline", type=Path, help="Completed Qwen baseline; defaults to runs/qwen-001")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/nemotron-001"))
    parser.add_argument("--pilot-targets", type=int, default=25, help="Search cap per topic for the pilot")
    parser.add_argument("--config", help="Configuration for an independent build or single-topic pilot")
    parser.add_argument("--num-per-topic", type=int, help="Review search cap for an independent full build")
    parser.add_argument("--topic", default="cardio_oncology", help="Topic ID for the single-topic pilot")
    parser.add_argument("--candidate-record-cap", type=int, default=100,
                        help="PubMed records per candidate query in the single-topic pilot")
    parser.add_argument("--from-run", type=Path, help="Recorded arm to inspect offline")
    parser.add_argument("--target-pmid", action="append", default=[],
                        help="Explicit review for the single-topic pilot or offline inspection; repeatable")
    parser.add_argument("--candidate-pmid", action="append", default=[], help="Candidate PMID to inspect; repeatable")
    args = parser.parse_args(argv)
    if args.mode == "inspect":
        from meta_screening.quality_pilot import inspect_recorded_reviews

        if args.from_run is None or not args.target_pmid:
            parser.error("inspect requires --from-run and at least one --target-pmid.")
        report = inspect_recorded_reviews(args.from_run, args.target_pmid, args.candidate_pmid)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    if args.from_run or args.candidate_pmid or (args.target_pmid and args.mode != "pilot"):
        parser.error("Supply review identities to the single-topic pilot or offline inspection.")
    if args.config and args.baseline:
        parser.error("Use one of --config or --baseline.")
    if args.num_per_topic is not None and (not args.config or args.mode == "pilot"):
        parser.error("--num-per-topic requires an independent build config. Pilots use --pilot-targets.")
    if args.pilot_targets < 1:
        raise ValueError("--pilot-targets must be positive.")
    os.chdir(REPO)
    if args.mode == "pilot":
        return run_topic_pilot(args)
    upstream = upstream_host()
    root = args.output_dir.resolve()
    baseline = None
    if args.config:
        cfg, input_pin = independent_inputs(args.config, args.num_per_topic)
    else:
        baseline = (args.baseline or Path("runs/qwen-001")).resolve()
        cfg, checkpoint = baseline_inputs(baseline)
        print("[baseline] Completed generation verified.", flush=True)
        if root == baseline or root in baseline.parents or baseline in root.parents:
            raise ValueError("Use an output directory separate from the Qwen baseline.")
        input_pin = {"baseline": str(baseline),
                     "baseline_checkpoint_sha256": sha(baseline / "splits/checkpoint/run_config.json"),
                     "code_sha256": checkpoint["code_sha256"],
                     "full_targets_per_topic": checkpoint["num_meta_analyses_per_topic"]}
    if args.mode == "build":
        root.mkdir(parents=True, exist_ok=False)
    elif not (root / "request.json").is_file():
        raise ValueError("No saved preparation request found; use build with a fresh output directory.")
    with (root / "launcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another Nemotron launcher is using this directory.") from None
        log = root / "build.log"
        plan_path = root / "plan.json"
        request = {**input_pin, "launcher_sha256": sha(__file__),
                   "pilot_targets": args.pilot_targets, "output_dir": str(root), "model": MODEL,
                   "think": False, "upstream": upstream,
                   "completion_validator_sha256": sha(LICENSE_VALIDATOR),
                   "demo_finalizer_sha256": sha(DEMO_FINALIZER)}
        request_path = root / "request.json"
        if request_path.is_file():
            if read_json(request_path) != request:
                raise ValueError("Saved preparation inputs differ; use the original command and launcher.")
        else:
            request_path.write_text(json.dumps(request, indent=2) + "\n")
        if plan_path.is_file():
            plan = read_json(plan_path)
            flight_pin = {**input_pin, "launcher_sha256": sha(__file__), "pilot_targets": args.pilot_targets}
            if any(plan.get(key) != value for key, value in flight_pin.items()):
                raise ValueError("Frozen ablation inputs differ; preserve this run and its original launcher.")
            for name, digest in plan["config_sha256"].items():
                if sha(root / name) != digest:
                    raise ValueError(f"Frozen config changed: {name}")
        run([sys.executable, "-m", "pytest", "-q"], log)
        import ollama
        client = ollama.Client(host=upstream, timeout=300)
        if not plan_path.is_file():
            # No service restart, dependency update or scientific implementation change.
            run(["ollama", "pull", MODEL], log)
            digest = model_digest(client)
            full, smoke = configs_for(cfg, digest, root, args.pilot_targets)
            for name, config in (("full.yaml", full), ("smoke.yaml", smoke)):
                (root / name).write_text(yaml.safe_dump(config, sort_keys=False))
            plan = {**input_pin, "model": MODEL, "digest": digest,
                    "think": False,
                    **({"baseline_status": construction_status(baseline)} if baseline else {}),
                    "completion_validator_sha256": sha(LICENSE_VALIDATOR),
                    "demo_finalizer_sha256": sha(DEMO_FINALIZER),
                    "launcher_sha256": sha(__file__), "pilot_targets": args.pilot_targets,
                    "tokenizer": TOKENIZER,
                    "model_details": as_dict(client.show(MODEL)),
                    "config_sha256": {name: sha(root / name) for name in ("full.yaml", "smoke.yaml")}}
            temporary = root / "plan.json.tmp"
            temporary.write_text(json.dumps(plan, indent=2, default=str) + "\n")
            temporary.replace(plan_path)
        elif model_digest(client) != plan["digest"]:
            raise ValueError("Installed Nemotron digest differs from this run's frozen plan.")
        run(["ollama", "stop", "qwen2.5:14b"], log)
        with nemotron_api(upstream, root) as endpoint:
            print("[nemotron] Checking think=false, two small responses and GPU residency...", flush=True)
            probe = probe_model(ollama.Client(host=endpoint, timeout=300))
            probe["think"] = False
            (root / "model_probe.json").write_text(json.dumps(probe, indent=2, default=str) + "\n")
            execute(root / "smoke", "smoke", root / "smoke.yaml", plan["pilot_targets"], log,
                    ollama_host=endpoint)
            status = execute(root / "full", "full", root / "full.yaml", plan["full_targets_per_topic"], log,
                             ollama_host=endpoint)
        print(f"Nemotron demo complete: {root / 'full'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped. Wait for child work to exit, then rerun this launcher with resume.", file=sys.stderr)
        raise SystemExit(130)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(2)
