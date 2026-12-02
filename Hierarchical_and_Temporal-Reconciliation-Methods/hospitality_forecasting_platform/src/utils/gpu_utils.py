"""Hardware detection, mixed precision, memory telemetry and a safe native worker thread."""
import contextlib
import logging
import queue
import threading
import warnings
from concurrent.futures import Future

import numpy as np
import torch

from config import settings

log = logging.getLogger("hfp.gpu")


def get_device(use_gpu: bool = True) -> torch.device:
    return torch.device(settings.detect_device(use_gpu))


def amp_dtype(device: torch.device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(device: torch.device):
    dtype = amp_dtype(device)
    return contextlib.nullcontext() if dtype is None else torch.amp.autocast("cuda", dtype=dtype)


def to_tensor(x, device: torch.device, dtype=torch.float64) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def gpu_info() -> dict:
    info = {"cuda_available": torch.cuda.is_available(), "device_name": "CPU", "cuda_version": None,
            "vram_total_gb": 0.0, "vram_used_gb": 0.0, "torch_allocated_gb": 0.0,
            "torch_version": torch.__version__}
    if info["cuda_available"]:
        free, total = torch.cuda.mem_get_info()
        info.update(device_name=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                    vram_total_gb=round(total / 1e9, 2), vram_used_gb=round((total - free) / 1e9, 2),
                    torch_allocated_gb=round(torch.cuda.memory_allocated() / 1e9, 3))
    return info


def peak_memory_gb() -> float:
    return round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0


def lightgbm_device(use_gpu: bool = True) -> str:
    """Probe the OpenCL build of LightGBM with a tiny fit; fall back to CPU."""
    if not use_gpu:
        return "cpu"
    import lightgbm as lgb
    try:
        x = np.random.default_rng(0).random((200, 3))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lgb.train({"device": "gpu", "verbosity": -1, "objective": "regression"},
                      lgb.Dataset(x, x[:, 0]), num_boost_round=2)
        return "gpu"
    except Exception as exc:  # LightGBM raises its own error type when OpenCL is absent
        log.warning("LightGBM GPU unavailable (%s); using CPU", exc)
        return "cpu"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NativeThread:
    """One never-exiting thread for CUDA work.

    On Windows, torch can kill the process (0xC0000409) when called from successive
    short-lived threads such as web request handlers. A daemon thread avoids that.
    """

    def __init__(self, name: str = "native"):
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
        future: Future = Future()
        self._jobs.put((future, fn, args))
        return future.result()
