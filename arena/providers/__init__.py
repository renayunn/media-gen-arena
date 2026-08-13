"""Provider registry.

Providers are resolved by name at run time so a config can reference
``provider: replicate`` without the rest of the codebase importing vendor SDKs.
"""

from __future__ import annotations

from .base import Generation, Provider, ProviderError
from .mock import MockProvider

__all__ = ["Generation", "Provider", "ProviderError", "MockProvider", "get_provider"]

_CACHE: dict[str, Provider] = {}


def get_provider(name: str) -> Provider:
    """Return a cached provider instance by registered name."""
    if name in _CACHE:
        return _CACHE[name]

    if name == "mock":
        provider: Provider = MockProvider()
    elif name == "replicate":
        from .replicate_provider import ReplicateProvider  # noqa: PLC0415 - lazy vendor import

        provider = ReplicateProvider()
    else:
        raise ProviderError(
            f"unknown provider {name!r}; available: mock, replicate", retryable=False
        )

    _CACHE[name] = provider
    return provider


def reset_cache() -> None:
    """Drop cached providers (used by tests)."""
    _CACHE.clear()
