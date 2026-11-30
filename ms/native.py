"""Optional exact acceleration. Set MINESWIFT_PYTHON_ONLY=1 for reference runs."""
import os

try:
    if os.getenv("MINESWIFT_PYTHON_ONLY") == "1":
        raise ImportError
    import _mineswift_core as core
except ImportError:
    core = None
