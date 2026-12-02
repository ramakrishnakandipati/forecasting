"""Hospitality state space and Bayesian demand forecasting."""

import os
import shutil
import sys

# Must be set before the first JAX import so the API and UI can share one GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# XLA's Triton GEMM lost precision in the batched float32 Kalman filter on an RTX 3090
# (error near 1e-4 against a float64 reference, near 1e-8 with it off).
if sys.platform.startswith("linux") and shutil.which("nvidia-smi"):
    _flag = "--xla_gpu_enable_triton_gemm=false"
    if "xla_gpu_enable_triton_gemm" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {_flag}".strip()
