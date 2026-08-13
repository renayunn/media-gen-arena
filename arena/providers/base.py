"""Provider interface.

A provider turns (prompt, seed, params) into bytes. Everything provider-specific
— auth, polling, output-format quirks, rate limits — is confined behind this
interface so the run executor stays identical across vendors.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    """A generation attempt failed.

    ``retryable`` distinguishes transient failures (rate limits, 5xx, timeouts)
    from permanent ones (content refusal, invalid model). Retrying a refusal
    just burns quota and never succeeds.
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class Generation:
    """A successful generation."""

    data: bytes
    ext: str  # "png", "jpg", "mp4", "webp"
    meta: dict[str, Any] = field(default_factory=dict)


class Provider(abc.ABC):
    """Base class for generation backends."""

    name: str = "base"

    @abc.abstractmethod
    def generate(
        self,
        *,
        model: str,
        prompt: str,
        seed: int,
        modality: str,
        params: dict[str, Any],
    ) -> Generation:
        """Generate one output.

        Implementations must be deterministic with respect to ``seed`` wherever
        the underlying model supports it, and must raise ProviderError (rather
        than returning empty bytes) on failure.
        """

    def close(self) -> None:  # noqa: B027 - optional hook, deliberately not abstract
        """Release any held resources. Override only if the provider holds any."""
