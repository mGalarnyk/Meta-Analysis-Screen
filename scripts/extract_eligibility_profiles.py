"""Run inspiration_prompts/eligibilityCriteria.txt once per target meta-analysis.

Reads target_meta_context.json (meta_id -> {title, abstract, ...}),
formats the prompt, calls Ollama, parses JSON, writes:
  data/hf/meta-screening-benchmark/eligibility_profiles.json
(meta_id -> full profile JSON as returned by the model)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import ollama


def load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_json_maybe(raw: str) -> tuple[dict | None, str]:
    if not raw:
        return None, "empty response"
    try:
        return json.loads(raw), ""
    except json.JSONDecodeError:
        pass
    # find the outermost JSON object
    depth = 0
    start = None
    for i, ch in enumerate(raw):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                candidate = raw[start:i + 1]
                try:
                    return json.loads(candidate), ""
                except json.JSONDecodeError as e:
                    return None, f"nested JSON decode: {e}"
    return None, "no complete JSON object found"


def call_ollama(model: str, prompt: str, temperature: float, retries: int) -> tuple[str, str]:
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            r = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": temperature},
                format="json",
            )
            return (r.get("message") or {}).get("content", "").strip(), ""
        except Exception as e:
            last_err = str(e)
            if attempt < retries:
                time.sleep(2 * attempt)
    return "", last_err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--context-json", required=True, type=Path,
                    help="JSON produced by fetch_target_meta_abstracts.py")
    ap.add_argument("--prompt", type=Path,
                    default=Path("inspiration_prompts/eligibilityCriteria.txt"))
    ap.add_argument("--out", required=True, type=Path,
                    help="Path to write eligibility profiles JSON (meta_id -> profile)")
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    template = load_prompt(args.prompt)
    context = json.loads(args.context_json.read_text())
    print(f"[data] {len(context)} target meta-analyses")
    print(f"[model] {args.model} temperature={args.temperature}")
    print(f"[prompt] {args.prompt}")

    profiles: dict[str, dict] = {}
    failures: list[tuple[str, str]] = []
    t0 = time.time()
    for i, (meta_id, entry) in enumerate(sorted(context.items(), key=lambda kv: int(kv[0])), start=1):
        abstract = entry.get("target_meta_abstract", "") or "(not available)"
        methods = entry.get("target_meta_methods", "") or "not_available"
        prompt = template.replace("{target_meta_title}", entry.get("target_meta_title", "")) \
                          .replace("{target_meta_abstract}", abstract) \
                          .replace("{target_meta_methods}", methods) \
                          .replace("{meta_id}", str(meta_id))
        t_call = time.time()
        raw, err = call_ollama(args.model, prompt, args.temperature, args.retries)
        elapsed = time.time() - t_call
        parsed, parse_err = parse_json_maybe(raw)
        err = err or parse_err
        if parsed is None:
            failures.append((meta_id, err))
            profiles[meta_id] = {
                "review_id": meta_id,
                "extraction_ok": False,
                "extraction_error": err,
                "raw_response": raw,
            }
        else:
            parsed.setdefault("review_id", meta_id)
            parsed["extraction_ok"] = True
            profiles[meta_id] = parsed
        print(f"  [{i}/{len(context)}] meta_id={meta_id}  ok={parsed is not None}  {elapsed:.1f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profiles, indent=2))
    dt = time.time() - t0
    print(f"\n[wrote] {args.out}  ({len(profiles)} profiles, {len(failures)} failures)  total {dt/60:.1f} min")
    for mid, err in failures:
        print(f"  FAILED meta_id={mid}: {err}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
