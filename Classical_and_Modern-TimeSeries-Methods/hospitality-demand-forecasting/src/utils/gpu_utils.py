"""CUDA detection, mixed-precision helpers and GPU memory telemetry."""
import contextlib

import numpy as np
import torch

from src.utils.logger import get_logger, log_event

log = get_logger("gpu")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype():
    if not torch.cuda.is_available():
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def precision_name() -> str:
    return {torch.bfloat16: "bf16-mixed", torch.float16: "16-mixed", None: "32-true"}[amp_dtype()]


def autocast():
    dtype = amp_dtype()
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=dtype)


def gpu_info() -> dict:
    info = {"cuda_available": torch.cuda.is_available(), "device_name": "CPU", "cuda_version": None,
            "vram_total_gb": 0.0, "vram_used_gb": 0.0, "torch_allocated_gb": 0.0,
            "precision": precision_name(), "torch_version": torch.__version__}
    if info["cuda_available"]:
        free, total = torch.cuda.mem_get_info()
        info.update(device_name=torch.cuda.get_device_name(0), cuda_version=torch.version.cuda,
                    vram_total_gb=round(total / 1e9, 2), vram_used_gb=round((total - free) / 1e9, 2),
                    torch_allocated_gb=round(torch.cuda.memory_allocated() / 1e9, 3))
    return info


def log_gpu_info() -> dict:
    info = gpu_info()
    log.info("device=%s cuda=%s vram=%.1fGB precision=%s", info["device_name"],
             info["cuda_version"], info["vram_total_gb"], info["precision"])
    log_event("training_metrics.jsonl", "device_detected", **info)
    return info


def xgb_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
