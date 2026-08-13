"""Run executor: prompt set x models x seeds -> stored artifacts.

Guarantees that matter for benchmark validity:

* **Every model sees an identical prompt set.** The grid is built from one
  loaded prompt list; there is no per-model filtering.
* **Seeds are fixed by config**, not drawn at run time.
* **Failures are recorded**, never silently skipped, so downstream analysis can
  see that a model produced 180 of 200 requested outputs.
* **Runs are resumable.** Re-running against an existing run id skips cells that
  already succeeded, so a rate-limit interruption does not force a full redo.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone

from .config import ModelSpec, RunConfig
from .prompts import Prompt, load_prompts
from .providers import ProviderError, get_provider
from .storage import Artifact, RunStore

MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 2.0


@dataclass(frozen=True)
class Cell:
    """One unit of work in the run grid."""

    model: ModelSpec
    prompt: Prompt
    seed: int

    @property
    def key(self) -> str:
        return f"{self.model.id}|{self.prompt.id}|{self.seed}"


def build_grid(config: RunConfig, prompts: Iterable[Prompt]) -> list[Cell]:
    """Full cross product, in a deterministic order."""
    return [
        Cell(model=model, prompt=prompt, seed=seed)
        for model in config.models
        for prompt in prompts
        for seed in config.seeds
    ]


def make_run_id(config: RunConfig, now: datetime | None = None) -> str:
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}__{config.name}__{config.config_id}"


def _generate_cell(cell: Cell, config: RunConfig, store: RunStore, run_id: str) -> Artifact:
    """Generate one cell, retrying only failures marked retryable."""
    provider = get_provider(cell.model.provider)
    last_error = "unknown error"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.monotonic()
        try:
            gen = provider.generate(
                model=cell.model.model,
                prompt=cell.prompt.text,
                seed=cell.seed,
                modality=cell.model.modality,
                params=dict(cell.model.params),
            )
            digest, path, size = store.put_media(gen.data, gen.ext)
            return Artifact(
                run_id=run_id,
                config_id=config.config_id,
                model_id=cell.model.id,
                prompt_id=cell.prompt.id,
                seed=cell.seed,
                modality=cell.model.modality,
                status="ok",
                sha256=digest,
                path=str(path),
                bytes=size,
                latency_ms=int((time.monotonic() - started) * 1000),
                provider_meta=gen.meta,
            )
        except ProviderError as exc:
            last_error = str(exc)
            if not exc.retryable or attempt == MAX_ATTEMPTS:
                break
            time.sleep(BACKOFF_BASE_S * (2 ** (attempt - 1)))
        except Exception as exc:  # noqa: BLE001 - never let one cell kill the run
            last_error = f"{type(exc).__name__}: {exc}"
            break

    return Artifact(
        run_id=run_id,
        config_id=config.config_id,
        model_id=cell.model.id,
        prompt_id=cell.prompt.id,
        seed=cell.seed,
        modality=cell.model.modality,
        status="error",
        error=last_error,
    )


def execute_run(
    config: RunConfig,
    *,
    run_id: str | None = None,
    prompts: list[Prompt] | None = None,
    resume: bool = True,
    on_progress: Callable[[int, int, Artifact], None] | None = None,
) -> tuple[str, dict]:
    """Execute a full generation run. Returns (run_id, manifest)."""
    prompts = prompts if prompts is not None else load_prompts(config.prompt_set)
    run_id = run_id or make_run_id(config)
    store = RunStore(config.output_dir, run_id)

    grid = build_grid(config, prompts)
    already = store.completed_keys() if resume else set()
    todo = [c for c in grid if c.key not in already]

    started_at = datetime.now(timezone.utc)
    results: list[Artifact] = []

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, config.concurrency)) as pool:
            futures = {pool.submit(_generate_cell, c, config, store, run_id): c for c in todo}
            for done, future in enumerate(as_completed(futures), start=1):
                artifact = future.result()
                store.append_artifact(artifact)
                results.append(artifact)
                if on_progress:
                    on_progress(done, len(todo), artifact)

    finished_at = datetime.now(timezone.utc)

    all_artifacts = list(store.artifacts())
    per_model: dict[str, dict[str, int]] = {}
    for a in all_artifacts:
        bucket = per_model.setdefault(a.model_id, {"ok": 0, "error": 0})
        bucket["ok" if a.ok else "error"] += 1

    manifest = {
        "run_id": run_id,
        "config_id": config.config_id,
        "config": config.semantic_dict(),
        "prompt_set": config.prompt_set,
        "prompt_count": len(prompts),
        "seeds": list(config.seeds),
        "modality": config.modality,
        "grid_size": len(grid),
        "skipped_existing": len(already),
        "attempted": len(todo),
        "succeeded": sum(1 for a in all_artifacts if a.ok),
        "failed": sum(1 for a in all_artifacts if not a.ok),
        "per_model": per_model,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_s": round((finished_at - started_at).total_seconds(), 2),
    }
    store.write_manifest(manifest)
    return run_id, manifest
