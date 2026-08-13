"""Study construction and the vote store.

A *study* freezes one generation run into a fixed set of blind pairwise
comparisons, then collects votes against it. Both live in a single SQLite file
so a study is one portable artifact you can archive alongside the run.

Design choices that protect the results:

* **Blind.** The interface never receives model names — only opaque pair ids and
  media paths. The mapping from pair to models exists only in the database.
* **Position randomized per pair**, from a seeded RNG, so left/right assignment
  is reproducible but carries no information about model identity.
* **Repeat items.** A fraction of pairs are re-shown to the same rater with the
  sides swapped. Agreement across the two showings measures intra-rater
  consistency; systematic disagreement in the direction of the swap measures
  that rater's position bias. Repeats are excluded from the ratings fit.
* **Latency recorded** on every vote, so implausibly fast raters can be found.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .ratings import Comparison
from .storage import Artifact

SCHEMA = """
CREATE TABLE IF NOT EXISTS study (
    id           TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL,
    config_id    TEXT NOT NULL,
    modality     TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    params       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pairs (
    pair_id      TEXT PRIMARY KEY,
    study_id     TEXT NOT NULL,
    prompt_id    TEXT NOT NULL,
    prompt_text  TEXT NOT NULL,
    model_left   TEXT NOT NULL,
    model_right  TEXT NOT NULL,
    left_path    TEXT NOT NULL,
    right_path   TEXT NOT NULL,
    kind         TEXT NOT NULL,
    repeat_of    TEXT,
    ordinal      INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS votes (
    vote_id      TEXT PRIMARY KEY,
    pair_id      TEXT NOT NULL REFERENCES pairs(pair_id),
    rater_id     TEXT NOT NULL,
    choice       TEXT NOT NULL CHECK (choice IN ('left','right','tie')),
    latency_ms   INTEGER,
    created_at   TEXT NOT NULL,
    UNIQUE (pair_id, rater_id)
);
CREATE INDEX IF NOT EXISTS idx_pairs_study ON pairs(study_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_votes_rater ON votes(rater_id);
"""


@dataclass(frozen=True)
class PairItem:
    pair_id: str
    prompt_id: str
    prompt_text: str
    model_left: str
    model_right: str
    left_path: str
    right_path: str
    kind: str  # "main" | "repeat"
    repeat_of: str | None
    ordinal: int


# ---------------------------------------------------------------------------
# Study construction
# ---------------------------------------------------------------------------


def build_pairs(
    artifacts: Iterable[Artifact],
    prompt_texts: dict[str, str],
    *,
    seed: int = 0,
    max_pairs_per_prompt: int | None = None,
    repeat_fraction: float = 0.1,
) -> list[PairItem]:
    """Build the blind comparison queue for a run.

    Only successful artifacts are eligible. For each prompt, all distinct model
    pairs that both produced output are candidates; if ``max_pairs_per_prompt``
    is set, a seeded sample is taken. Where a prompt has several seeds, one
    artifact per model is chosen deterministically so that a single prompt does
    not flood the queue.
    """
    if not 0.0 <= repeat_fraction < 1.0:
        raise ValueError("repeat_fraction must be in [0, 1)")

    rng = np.random.default_rng(seed)

    # prompt_id -> model_id -> artifact (lowest seed wins, for determinism)
    by_prompt: dict[str, dict[str, Artifact]] = {}
    for a in artifacts:
        if not a.ok or not a.path:
            continue
        slot = by_prompt.setdefault(a.prompt_id, {})
        current = slot.get(a.model_id)
        if current is None or a.seed < current.seed:
            slot[a.model_id] = a

    items: list[PairItem] = []
    ordinal = 0

    for prompt_id in sorted(by_prompt):
        models = sorted(by_prompt[prompt_id])
        if len(models) < 2:
            continue  # nothing to compare against

        candidates = [(models[i], models[j]) for i in range(len(models)) for j in range(i + 1, len(models))]
        if max_pairs_per_prompt is not None and len(candidates) > max_pairs_per_prompt:
            picks = rng.choice(len(candidates), size=max_pairs_per_prompt, replace=False)
            candidates = [candidates[k] for k in sorted(picks)]

        for model_x, model_y in candidates:
            # Randomize which model is shown on the left.
            flip = bool(rng.integers(0, 2))
            left, right = (model_y, model_x) if flip else (model_x, model_y)
            items.append(
                PairItem(
                    pair_id=uuid.uuid4().hex[:16],
                    prompt_id=prompt_id,
                    prompt_text=prompt_texts.get(prompt_id, ""),
                    model_left=left,
                    model_right=right,
                    left_path=by_prompt[prompt_id][left].path or "",
                    right_path=by_prompt[prompt_id][right].path or "",
                    kind="main",
                    repeat_of=None,
                    ordinal=ordinal,
                )
            )
            ordinal += 1

    if not items:
        raise ValueError(
            "no comparable pairs — every prompt has successful output from fewer than "
            "two models. Check the run manifest for provider failures."
        )

    # Repeat items: same pair, sides swapped, appended after the main block.
    n_repeats = int(round(len(items) * repeat_fraction))
    if n_repeats:
        picks = rng.choice(len(items), size=min(n_repeats, len(items)), replace=False)
        for k in sorted(picks):
            src = items[k]
            items.append(
                PairItem(
                    pair_id=uuid.uuid4().hex[:16],
                    prompt_id=src.prompt_id,
                    prompt_text=src.prompt_text,
                    model_left=src.model_right,
                    model_right=src.model_left,
                    left_path=src.right_path,
                    right_path=src.left_path,
                    kind="repeat",
                    repeat_of=src.pair_id,
                    ordinal=ordinal,
                )
            )
            ordinal += 1

    return items


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class StudyStore:
    """SQLite-backed store for one or more studies."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")  # concurrent raters
        return conn

    # ---- writes -------------------------------------------------------

    def create_study(
        self,
        *,
        run_id: str,
        config_id: str,
        modality: str,
        items: list[PairItem],
        params: dict | None = None,
    ) -> str:
        study_id = uuid.uuid4().hex[:12]
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO study (id, run_id, config_id, modality, created_at, params) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    study_id,
                    run_id,
                    config_id,
                    modality,
                    datetime.now(timezone.utc).isoformat(),
                    json.dumps(params or {}, sort_keys=True),
                ),
            )
            conn.executemany(
                "INSERT INTO pairs (pair_id, study_id, prompt_id, prompt_text, model_left, "
                "model_right, left_path, right_path, kind, repeat_of, ordinal) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        i.pair_id, study_id, i.prompt_id, i.prompt_text, i.model_left,
                        i.model_right, i.left_path, i.right_path, i.kind, i.repeat_of, i.ordinal,
                    )
                    for i in items
                ],
            )
            conn.commit()
        return study_id

    def record_vote(
        self, *, pair_id: str, rater_id: str, choice: str, latency_ms: int | None = None
    ) -> str:
        if choice not in ("left", "right", "tie"):
            raise ValueError(f"choice must be left/right/tie, got {choice!r}")
        vote_id = uuid.uuid4().hex[:16]
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO votes (vote_id, pair_id, rater_id, choice, latency_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (vote_id, pair_id, rater_id, choice, latency_ms,
                 datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        return vote_id

    # ---- reads --------------------------------------------------------

    def latest_study_id(self) -> str | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT id FROM study ORDER BY created_at DESC LIMIT 1").fetchone()
        return row["id"] if row else None

    def study_meta(self, study_id: str) -> dict:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM study WHERE id = ?", (study_id,)).fetchone()
        if not row:
            raise KeyError(f"no study {study_id!r}")
        return dict(row)

    def next_pair(self, study_id: str, rater_id: str) -> dict | None:
        """The lowest-ordinal pair this rater has not yet voted on."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT p.* FROM pairs p "
                "WHERE p.study_id = ? "
                "  AND p.pair_id NOT IN (SELECT pair_id FROM votes WHERE rater_id = ?) "
                "ORDER BY p.ordinal LIMIT 1",
                (study_id, rater_id),
            ).fetchone()
        return dict(row) if row else None

    def progress(self, study_id: str, rater_id: str) -> tuple[int, int]:
        with closing(self._connect()) as conn:
            total = conn.execute(
                "SELECT COUNT(*) c FROM pairs WHERE study_id = ?", (study_id,)
            ).fetchone()["c"]
            done = conn.execute(
                "SELECT COUNT(*) c FROM votes v JOIN pairs p ON p.pair_id = v.pair_id "
                "WHERE p.study_id = ? AND v.rater_id = ?",
                (study_id, rater_id),
            ).fetchone()["c"]
        return done, total

    def vote_rows(self, study_id: str) -> list[dict]:
        """All votes joined to their pair, for analysis."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT v.vote_id, v.rater_id, v.choice, v.latency_ms, v.created_at, "
                "       p.pair_id, p.prompt_id, p.model_left, p.model_right, p.kind, p.repeat_of "
                "FROM votes v JOIN pairs p ON p.pair_id = v.pair_id "
                "WHERE p.study_id = ? ORDER BY v.created_at",
                (study_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def pair_count(self, study_id: str) -> int:
        with closing(self._connect()) as conn:
            return conn.execute(
                "SELECT COUNT(*) c FROM pairs WHERE study_id = ?", (study_id,)
            ).fetchone()["c"]


# ---------------------------------------------------------------------------
# Vote -> Comparison
# ---------------------------------------------------------------------------


def votes_to_comparisons(
    rows: list[dict], *, exclude_raters: set[str] | None = None, include_repeats: bool = False
) -> list[Comparison]:
    """Convert vote rows into Comparisons for the rating fit.

    Repeat items are excluded by default: they are quality-control instruments,
    and counting them would double-weight the pairs chosen for repetition.
    """
    exclude_raters = exclude_raters or set()
    out: list[Comparison] = []
    for r in rows:
        if r["rater_id"] in exclude_raters:
            continue
        if r["kind"] == "repeat" and not include_repeats:
            continue
        if r["choice"] == "left":
            outcome = 1.0
        elif r["choice"] == "right":
            outcome = 0.0
        else:
            outcome = 0.5
        out.append(Comparison(model_a=r["model_left"], model_b=r["model_right"], outcome=outcome))
    return out
