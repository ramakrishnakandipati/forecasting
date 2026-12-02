"""CUDA detection for JAX, PyTorch and CuPy, with CPU fallback."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from functools import lru_cache
from typing import Any

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402

log = logging.getLogger("hbf.hardware")


@lru_cache(maxsize=1)
def _nvidia_smi() -> tuple[str, float] | None:
    """Name and total VRAM (GiB) of the first GPU according to the driver."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.splitlines()[0]
        name, mib = out.rsplit(",", 1)
        return name.strip(), round(float(mib) / 1024, 1)
    except (subprocess.SubprocessError, ValueError, IndexError, OSError):
        return None


def _jax_status() -> dict[str, Any]:
    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        gpus = []
    return {"available": bool(gpus), "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()], "version": jax.__version__}


def _torch_status() -> dict[str, Any]:
    try:
        import torch
    except (ImportError, OSError) as exc:
        return {"installed": False, "available": False, "detail": type(exc).__name__}
    available = bool(torch.cuda.is_available())
    return {"installed": True, "available": available, "version": torch.__version__,
            "device": torch.cuda.get_device_name(0) if available else None}


def _cupy_status() -> dict[str, Any]:
    try:
        import cupy
        return {"installed": True, "available": cupy.cuda.runtime.getDeviceCount() > 0}
    except ImportError:
        return {"installed": False, "available": False}
    except Exception as exc:  # CuPy raises its own CUDA runtime errors
        return {"installed": True, "available": False, "detail": type(exc).__name__}


def hardware_status() -> dict[str, Any]:
    """Unified payload. `gpu_available` and `backend` describe the JAX compute path."""
    jx = _jax_status()
    smi = _nvidia_smi()
    use_gpu = jx["available"]
    return {
        "gpu_available": use_gpu,
        "backend": jx["backend"],
        "device_name": (smi[0] if smi else jx["devices"][0]) if use_gpu else "CPU",
        "vram_gb": smi[1] if (smi and use_gpu) else 0.0,
        "host_gpu": smi[0] if smi else None,
        "jax": jx, "torch": _torch_status(), "cupy": _cupy_status(),
    }


def log_hardware() -> dict[str, Any]:
    status = hardware_status()
    log.info("backend=%s device=%s vram=%sGB torch_cuda=%s", status["backend"],
             status["device_name"], status["vram_gb"], status["torch"]["available"])
    if status["host_gpu"] and not status["gpu_available"]:
        log.warning("An NVIDIA GPU is present but JAX is on CPU "
                    "(native Windows has no CUDA JAX; use WSL2).")
    return status
