"""Cache for non-deterministic Ollama responses, keyed by call identity.

The same prompt sent to an LLM twice can produce two different answers. If a
build crashes after generating a research question or search query and gets
resumed, it must not re-ask the question -- it must replay the exact answer
it already got, or the resumed run silently diverges from the one that
crashed (a different search query means different "hard negative" papers).

Storage is a flat append-only JSONL file: one line per cached answer, written
and flushed immediately after the LLM responds, before that answer is used
for anything else. A truncated final line (from a hard crash mid-write) is
skipped rather than failing the whole load.
"""
from __future__ import annotations

import hashlib
import json
from .io_utils import retry_transient_io
import threading
from .execution import locked
import os
from pathlib import Path
from typing import Callable, Optional


def _hash(prompt: str, model: str) -> str:
    return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()


class LLMCache:
    def __init__(self, path: str | Path, fallback_paths=(), *, record_empty=False, replay=False):
        self._lock = threading.RLock()
        self.path = Path(path)
        self._state: dict[str, dict] = {}
        self._load()
        self._fallbacks = [LLMCache(p) for p in fallback_paths]
        self.record_empty = record_empty
        self.replay = replay

    def _load(self) -> None:
        if not self.path.exists():
            return

        def read_records() -> dict[str, dict]:
            state: dict[str, dict] = {}
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    state[record["key"]] = record
            return state

        self._state = retry_transient_io(
            read_records,
            description=f"read LLM cache {self.path}",
        )

    @locked
    def get(self, key: str, prompt: str, model: str) -> Optional[str]:
        record = self._state.get(key)
        if record is None:
            for cache in self._fallbacks:
                response = cache.get(key, prompt, model)
                if response is not None:
                    self.put(key, prompt, model, response)
                    return response
            return None
        if record.get("prompt_hash") != _hash(prompt, model):
            return None  # prompt/template changed since caching; treat as a miss
        return record["response"]

    @locked
    def put(self, key: str, prompt: str, model: str, response: str) -> None:
        record = {
            "key": key,
            "prompt_hash": _hash(prompt, model),
            "model": model,
            "response": response,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)

        def append_record() -> None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())

        retry_transient_io(
            append_record,
            description=f"append LLM cache {self.path}",
        )
        self._state[key] = record

    def get_or_call(
        self, key: str, prompt: str, model: str, call_fn: Callable[[], Optional[str]]
    ) -> Optional[str]:
        cached = self.get(key, prompt, model)
        if cached is not None:
            return cached
        if self.replay:
            raise ValueError(f"Missing recorded model response for {model}: {key}")
        response = call_fn()
        if response or (self.record_empty and response == ""):
            self.put(key, prompt, model, response)
        return response
