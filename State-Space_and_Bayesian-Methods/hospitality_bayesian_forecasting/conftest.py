"""Make the project root importable in tests."""

import src  # noqa: F401  (sets XLA memory options before JAX loads)
