"""One long-lived thread for all native (JAX/torch) work.

Short-lived request and script threads calling native libraries can crash the
process on Windows, and serialising compute also bounds GPU memory use.
"""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future
from typing import Any, Callable, TypeVar

T = TypeVar("T")


class ComputeThread:
    def __init__(self) -> None:
        self._jobs: queue.Queue[tuple[Callable[[], Any], Future]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _loop(self) -> None:
        while True:
            fn, future = self._jobs.get()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn())
            except BaseException as exc:  # handed back to the caller
                future.set_exception(exc)

    def submit(self, fn: Callable[[], T]) -> "Future[T]":
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, daemon=True, name="hbf-compute")
                self._thread.start()
        future: Future = Future()
        self._jobs.put((fn, future))
        return future

    def run(self, fn: Callable[[], T]) -> T:
        if threading.current_thread() is self._thread:
            return fn()
        return self.submit(fn).result()


COMPUTE = ComputeThread()
