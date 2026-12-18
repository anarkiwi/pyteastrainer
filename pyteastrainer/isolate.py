"""Make what a test reaches a property of the test: whole-package import and cache resets."""

from __future__ import annotations

import importlib
import pkgutil
import sys
import types
from typing import Dict, List

import pytest


def import_all(packages) -> List[object]:
    """Import every module of ``packages``; return the objects with a ``cache_clear``
    that their modules and classes hold."""
    failed: List[str] = []
    for name in packages:
        try:
            pkg = importlib.import_module(name)
        except Exception as e:  # pylint: disable=broad-exception-caught
            failed.append(f"{name}: {type(e).__name__}: {e}")
            continue
        for info in pkgutil.walk_packages(
            getattr(pkg, "__path__", ()), prefix=name + ".", onerror=failed.append
        ):
            try:
                importlib.import_module(info.name)
            except Exception as e:  # pylint: disable=broad-exception-caught
                failed.append(f"{info.name}: {type(e).__name__}: {e}")
    if failed:
        raise pytest.UsageError(
            "pyteastrainer: strain_isolate cannot import " + "; ".join(failed)
        )
    caches: Dict[int, object] = {}
    for name, module in list(sys.modules.items()):
        if module is None or not any(
            name == p or name.startswith(p + ".") for p in packages
        ):
            continue
        for obj in list(vars(module).values()):
            held = [obj]
            if isinstance(obj, type) and obj.__module__ == name:
                held += [getattr(a, "__func__", a) for a in vars(obj).values()]
            for h in held:
                if not isinstance(h, types.ModuleType) and callable(
                    getattr(h, "cache_clear", None)
                ):
                    caches[id(h)] = h
    return list(caches.values())
