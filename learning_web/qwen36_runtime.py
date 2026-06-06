from __future__ import annotations

import builtins
import importlib.util
import os

_PATCHED_TORCHVISION = False
_ORIGINAL_FIND_SPEC = importlib.util.find_spec
_ORIGINAL_IMPORT = builtins.__import__


def _is_torchvision_name(name: str) -> bool:
    return name == "torchvision" or name.startswith("torchvision.")


def hide_incompatible_torchvision() -> bool:
    """Hide system torchvision for the Qwen3.6 Web Demo text runtime."""
    global _PATCHED_TORCHVISION
    if os.environ.get("QWEN36_HIDE_TORCHVISION", "1") != "1":
        return False
    if _PATCHED_TORCHVISION:
        return True

    def find_spec_without_torchvision(name: str, package: str | None = None):
        if _is_torchvision_name(name):
            return None
        return _ORIGINAL_FIND_SPEC(name, package)

    def import_without_torchvision(name, globals=None, locals=None, fromlist=(), level=0):
        if _is_torchvision_name(name):
            raise ImportError("torchvision is hidden for the Qwen3.6 Web Demo runtime")
        return _ORIGINAL_IMPORT(name, globals, locals, fromlist, level)

    importlib.util.find_spec = find_spec_without_torchvision
    builtins.__import__ = import_without_torchvision
    _PATCHED_TORCHVISION = True
    return True


def patch_torch_float8_for_transformers() -> bool:
    """Provide the float8 symbol expected by the local Transformers dev wheel.

    The Web Demo keeps the system torch 2.6/cu124 runtime for driver
    compatibility. The Qwen3.6 Transformers wheel imports a newer finegrained
    FP8 helper that references ``torch.float8_e8m0fnu`` at import time. The text
    path does not use that dtype directly, so aliasing it to an existing float8
    dtype is enough to let Transformers initialize without moving to CUDA 13
    torch.
    """
    if os.environ.get("QWEN36_PATCH_TORCH_FLOAT8", "1") != "1":
        return False
    import torch

    if hasattr(torch, "float8_e8m0fnu"):
        return False
    fallback = getattr(torch, "float8_e4m3fn", None) or getattr(torch, "float8_e5m2", None)
    if fallback is None:
        return False
    torch.float8_e8m0fnu = fallback
    return True


def prepare_qwen36_text_runtime() -> None:
    patch_torch_float8_for_transformers()
    hide_incompatible_torchvision()
