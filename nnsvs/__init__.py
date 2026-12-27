from typing import Any

from .version import version as __version__

__all__ = ["__version__", "util"]


def __getattr__(name: str) -> Any:  # noqa: ANN401  # module
    """Import nnsvs.util (and PyTorch) on first use, so that nnsvs.llsm is light."""
    if name == "util":
        import importlib

        return importlib.import_module("nnsvs.util")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
