"""Bounded verification concurrency with stable consumption order."""
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from itertools import islice
from collections import deque


def verification_workers(cfg):
    value = cfg.get("execution", {}).get("verification_workers", 1)
    if type(value) is not int or not 1 <= value <= 16:
        raise ValueError("execution.verification_workers must be an integer between 1 and 16")
    return value


def locked(method):
    """Protect short cache/audit operations, never the model invocation."""
    @wraps(method)
    def invoke(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return invoke


def ordered_checks(items, check, workers=1):
    """Yield input/check pairs in source order; keep at most workers checks in flight.

    A caller stopping early can leave at most workers-1 speculative checks ahead
    of the last consumed item. Their responses are cached/audited, never added as rows.
    Exceptions from consumed checks propagate; no candidate is silently skipped.
    """
    if workers == 1:
        for item in items:
            yield item, check(item)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="candidate-verification") as pool:
        pending = deque((item, pool.submit(check, item)) for item in islice(iterator, workers))
        try:
            while pending:
                item, future = pending.popleft()
                yield item, future.result()
                try:
                    next_item = next(iterator)
                except StopIteration:
                    continue
                pending.append((next_item, pool.submit(check, next_item)))
        finally:
            for _, future in pending:
                future.cancel()
