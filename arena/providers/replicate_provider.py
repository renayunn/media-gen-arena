"""Replicate-backed provider.

One API token gives access to image models (FLUX, SDXL, Stable Diffusion) and
video models (Kling, Wan, and similar), which is why it is the default backend
here — a multi-model arena otherwise needs a separate integration per vendor.

Requires ``REPLICATE_API_TOKEN`` in the environment. See ``.env.example``.
"""

from __future__ import annotations

import os
import time
from typing import Any
from urllib.parse import urlparse

from .base import Generation, Provider, ProviderError

# Replicate returns either file-like output objects or URLs depending on model
# and client version; both are handled below.
_EXT_BY_CONTENT_TYPE = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "video/mp4": "mp4",
    "video/webm": "webm",
}

_RETRYABLE_MARKERS = ("rate limit", "429", "timeout", "timed out", "502", "503", "504", "capacity")


class ReplicateProvider(Provider):
    """Generate via the Replicate API."""

    name = "replicate"

    def __init__(self, token: str | None = None, *, poll_timeout_s: int = 900) -> None:
        self.token = token or os.environ.get("REPLICATE_API_TOKEN")
        if not self.token:
            raise ProviderError(
                "REPLICATE_API_TOKEN is not set. Copy .env.example to .env and add your "
                "token, or export it in your shell.",
                retryable=False,
            )
        self.poll_timeout_s = poll_timeout_s
        try:
            import replicate  # noqa: PLC0415 - imported lazily so mock runs need no dependency
        except ImportError as exc:  # pragma: no cover
            raise ProviderError(
                "the 'replicate' package is not installed; run: pip install replicate",
                retryable=False,
            ) from exc
        self._client = replicate.Client(api_token=self.token)

    # ---- helpers ------------------------------------------------------

    @staticmethod
    def _classify(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(marker in text for marker in _RETRYABLE_MARKERS)

    @staticmethod
    def _ext_from_url(url: str, modality: str) -> str:
        suffix = os.path.splitext(urlparse(url).path)[1].lstrip(".").lower()
        if suffix in {"png", "jpg", "jpeg", "webp", "mp4", "webm", "gif"}:
            return "jpg" if suffix == "jpeg" else suffix
        return "mp4" if modality == "video" else "png"

    def _read_output(self, item: Any, modality: str) -> tuple[bytes, str]:
        """Normalise the several shapes Replicate outputs can take into bytes."""
        # Newer clients return FileOutput objects exposing .read() and .url
        if hasattr(item, "read"):
            data = item.read()
            url = getattr(item, "url", "") or ""
            return data, self._ext_from_url(url, modality)

        if isinstance(item, str) and item.startswith("http"):
            import httpx  # noqa: PLC0415

            resp = httpx.get(item, timeout=120, follow_redirects=True)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").split(";")[0].strip()
            ext = _EXT_BY_CONTENT_TYPE.get(ctype) or self._ext_from_url(item, modality)
            return resp.content, ext

        raise ProviderError(
            f"unrecognised Replicate output type: {type(item).__name__}", retryable=False
        )

    # ---- interface ----------------------------------------------------

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        seed: int,
        modality: str,
        params: dict[str, Any],
    ) -> Generation:
        payload: dict[str, Any] = {"prompt": prompt, **params}
        payload.pop("fail_rate", None)  # mock-only knob; never send it upstream

        # Not every hosted model accepts a seed. Where it does, passing one is
        # what makes a run reproducible, so it is set unless explicitly disabled.
        if params.get("supports_seed", True):
            payload["seed"] = seed
        payload.pop("supports_seed", None)

        started = time.monotonic()
        try:
            output = self._client.run(model, input=payload)
        except Exception as exc:  # noqa: BLE001 - vendor client raises many types
            raise ProviderError(
                f"replicate.run failed for {model}: {exc}", retryable=self._classify(exc)
            ) from exc

        elapsed_ms = int((time.monotonic() - started) * 1000)

        if isinstance(output, list):
            if not output:
                raise ProviderError(
                    f"{model} returned an empty output list — most often a silent content "
                    "filter; inspect the prediction on replicate.com",
                    retryable=False,
                )
            output = output[0]
        if output is None:
            raise ProviderError(f"{model} returned no output", retryable=False)

        data, ext = self._read_output(output, modality)
        if not data:
            raise ProviderError(f"{model} returned zero bytes", retryable=True)

        return Generation(
            data=data,
            ext=ext,
            meta={
                "provider": "replicate",
                "model": model,
                "seed": seed,
                "provider_latency_ms": elapsed_ms,
            },
        )
