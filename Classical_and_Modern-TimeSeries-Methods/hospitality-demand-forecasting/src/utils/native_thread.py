"""A single never-exiting thread for native (CUDA / OpenMP) model code.

On Windows, torch and XGBoost can kill the process (0xC0000409) when a thread that
ran them exits, or when they are called from successive short-lived threads such as
Streamlit's script runners. A daemon thread is never torn down, so neither happens.
"""
import queue
import threading
from concurrent.futures import Future


class NativeThread:
    def __init__(self, name: str = "inference"):
        self._jobs: queue.Queue = queue.Queue()
        threading.Thread(target=self._loop, name=name, daemon=True).start()

    def _loop(self) -> None:
        while True:
            future, fn, args = self._jobs.get()
            try:
                future.set_result(fn(*args))
            except BaseException as exc:  # hand every failure back to the caller
                future.set_exception(exc)

    def run(self, fn, *args):
        """Execute fn(*args) on the worker and return its result; calls are serialised."""
        future: Future = Future()
        self._jobs.put((future, fn, args))
        return future.result()


NATIVE = NativeThread()
