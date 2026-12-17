"""ColdContext - Offline documentation for AI coding agents."""

import os as _os

# Keep BLAS/OpenMP/ONNX thread pools small to minimize memory footprint
# and avoid OpenBLAS allocation failures on machines with many cores.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

from coldcontext.cli import main  # noqa: E402
from coldcontext.config import Settings, get_settings  # noqa: E402
from coldcontext.service import ColdContextService  # noqa: E402

__version__ = "0.1.0"

__all__ = [
    "main",
    "Settings",
    "get_settings",
    "ColdContextService",
]