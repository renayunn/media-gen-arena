"""Run configuration: load, validate, and fingerprint.

Every generation run is defined by a YAML config. The config is hashed into a
short, stable ``config_id`` that is recorded on every artifact the run produces.
Two runs with the same ``config_id`` were produced by byte-identical settings,
which is what makes results comparable across evaluation rounds.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "1"

# Fields that do not affect the content of generated outputs and are therefore
# excluded from the fingerprint (changing them should not invalidate a run).
_NON_SEMANTIC_KEYS = {"name", "description", "notes", "concurrency", "output_dir"}


class ConfigError(ValueError):
    """Raised when a config file is missing required fields or malformed."""


@dataclass(frozen=True)
class ModelSpec:
    """A single model entry in a run config.

    Attributes:
        id: Short stable identifier used in results and filenames, e.g. ``flux-schnell``.
        provider: Registered provider name, e.g. ``replicate`` or ``mock``.
        model: Provider-specific model reference, e.g. a Replicate ``owner/name:version``.
        modality: ``image`` or ``video``.
        params: Provider-specific generation parameters held fixed across the run.
    """

    id: str
    provider: str
    model: str
    modality: str = "image"
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modality not in ("image", "video"):
            raise ConfigError(
                f"model {self.id!r}: modality must be 'image' or 'video', got {self.modality!r}"
            )
        if not self.id or not self.id.strip():
            raise ConfigError("every model needs a non-empty 'id'")


@dataclass(frozen=True)
class RunConfig:
    """A fully specified generation run."""

    name: str
    prompt_set: str
    models: tuple[ModelSpec, ...]
    seeds: tuple[int, ...] = (0,)
    output_dir: str = "runs"
    concurrency: int = 4
    description: str = ""

    # ---- construction -------------------------------------------------

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> RunConfig:
        missing = [k for k in ("name", "prompt_set", "models") if k not in raw]
        if missing:
            raise ConfigError(f"config is missing required field(s): {', '.join(missing)}")
        if not isinstance(raw["models"], list) or not raw["models"]:
            raise ConfigError("'models' must be a non-empty list")

        models = tuple(ModelSpec(**m) for m in raw["models"])

        ids = [m.id for m in models]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ConfigError(f"duplicate model id(s): {', '.join(dupes)}")

        modalities = {m.modality for m in models}
        if len(modalities) > 1:
            raise ConfigError(
                "all models in a run must share one modality so that pairs are "
                f"comparable; got {sorted(modalities)}"
            )

        seeds = tuple(int(s) for s in raw.get("seeds", [0]))
        if not seeds:
            raise ConfigError("'seeds' must contain at least one value")

        return RunConfig(
            name=raw["name"],
            prompt_set=raw["prompt_set"],
            models=models,
            seeds=seeds,
            output_dir=raw.get("output_dir", "runs"),
            concurrency=int(raw.get("concurrency", 4)),
            description=raw.get("description", ""),
        )

    @staticmethod
    def load(path: str | Path) -> RunConfig:
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        raw = yaml.safe_load(p.read_text())
        if not isinstance(raw, dict):
            raise ConfigError(f"config must be a YAML mapping, got {type(raw).__name__}")
        return RunConfig.from_dict(raw)

    # ---- fingerprinting -----------------------------------------------

    @property
    def modality(self) -> str:
        return self.models[0].modality

    def semantic_dict(self) -> dict[str, Any]:
        """The subset of config that actually determines generated output."""
        d = asdict(self)
        for key in _NON_SEMANTIC_KEYS:
            d.pop(key, None)
        d["schema_version"] = SCHEMA_VERSION
        return d

    @property
    def config_id(self) -> str:
        """Stable 12-char fingerprint of the semantic configuration."""
        payload = json.dumps(self.semantic_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def model_by_id(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(f"no model with id {model_id!r} in config {self.name!r}")
