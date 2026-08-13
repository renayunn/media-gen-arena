"""Prompt-set loading.

A prompt set is a JSONL file, one object per line:

    {"id": "p001", "text": "a red bicycle leaning on a stone wall", "category": "objects"}

``id`` must be unique and stable: it is the join key between generated outputs,
pairs, and votes, so renaming one silently invalidates historical comparisons.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class PromptSetError(ValueError):
    """Raised when a prompt set is malformed."""


@dataclass(frozen=True)
class Prompt:
    id: str
    text: str
    category: str = "uncategorized"


def load_prompts(path: str | Path) -> list[Prompt]:
    """Load and validate a JSONL prompt set.

    Raises:
        PromptSetError: on missing file, malformed JSON, missing keys, or duplicate ids.
    """
    p = Path(path)
    if not p.exists():
        raise PromptSetError(f"prompt set not found: {p}")

    prompts: list[Prompt] = []
    seen: set[str] = set()

    for lineno, line in enumerate(p.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PromptSetError(f"{p}:{lineno}: invalid JSON — {exc.msg}") from exc

        for key in ("id", "text"):
            if key not in obj:
                raise PromptSetError(f"{p}:{lineno}: missing required key {key!r}")

        pid = str(obj["id"])
        if pid in seen:
            raise PromptSetError(f"{p}:{lineno}: duplicate prompt id {pid!r}")
        seen.add(pid)

        prompts.append(
            Prompt(id=pid, text=str(obj["text"]), category=str(obj.get("category", "uncategorized")))
        )

    if not prompts:
        raise PromptSetError(f"{p}: prompt set is empty")
    return prompts
