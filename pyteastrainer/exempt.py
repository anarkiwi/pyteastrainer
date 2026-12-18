"""The ``strain_exempt`` mark: its kinds and the findings the gate raises on it."""

from __future__ import annotations

from typing import Dict

import pytest

NO_REASON = (
    "is marked strain_exempt without a reason: give reason=... or remove the mark"
)


KINDS = {
    "outside": "its subject is code coverage does not measure, named by path=",
    "source": "it reads source, documentation or data tables",
    "differential": "it holds two implementations to the same result",
    "value": "it asserts a boundary, absence or rate through branches others reach",
}


CHECKED_KINDS = ("value", "differential")


def exemption(mark: pytest.Mark) -> Dict[str, object]:
    reason = mark.kwargs.get("reason", mark.args[0] if mark.args else "")
    path = mark.kwargs.get("path") or []
    return {
        "reason": str(reason or ""),
        "kind": str(mark.kwargs.get("kind") or ""),
        "path": [str(p) for p in ([path] if isinstance(path, str) else path)],
    }
