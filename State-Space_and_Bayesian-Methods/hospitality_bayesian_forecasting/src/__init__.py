"""Hospitality state space and Bayesian demand forecasting."""

import os
import shutil
import sys

# Must be set before the first JAX import so the API and UI can share one GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# On an RTX 3090 some XLA matrix kernels lost precision in the batched float32 Kalman filter
# (about 1e-4 against a float64 reference, 1e-8 otherwise). Triton GEMM caused it, and the
# autotuner could still pick an inaccurate kernel in some processes, so both are turned off.
if sys.platform.startswith("linux") and shutil.which("nvidia-smi"):
    for _flag in ("--xla_gpu_enable_triton_gemm=false", "--xla_gpu_autotune_level=0"):
        if _flag.split("=")[0] not in os.environ.get("XLA_FLAGS", ""):
            os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {_flag}".strip()
