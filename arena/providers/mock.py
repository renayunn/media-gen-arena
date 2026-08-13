"""Deterministic offline provider.

Produces real PNG bytes without any network call or API key, so the full
pipeline — generate, pair, vote, rate — runs end to end for free. Used by the
test suite and by ``make demo``.

Output is a deterministic function of (model, prompt, seed): the same inputs
always produce byte-identical images, which is what lets the reproducibility
tests assert something meaningful.

Each mock model carries a hidden ``quality`` in its params. The synthetic voter
in ``arena.simulate`` uses it as ground truth, so the Bradley-Terry
implementation can be checked against a known answer.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from typing import Any

from .base import Generation, Provider, ProviderError

_SIZE = 96  # px; small on purpose — the demo writes hundreds of these


def _png(width: int, height: int, rgb: tuple[int, int, int], accent: tuple[int, int, int]) -> bytes:
    """Encode a minimal RGB PNG: solid background with a diagonal accent band."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # PNG filter type 0 (None) per scanline
        for x in range(width):
            in_band = ((x + y) // 12) % 2 == 0
            r, g, b = accent if in_band else rgb
            rows += bytes((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
        + chunk(b"IEND", b"")
    )


class MockProvider(Provider):
    """Offline provider producing deterministic synthetic images."""

    name = "mock"

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        seed: int,
        modality: str,
        params: dict[str, Any],
    ) -> Generation:
        if modality != "image":
            raise ProviderError(
                f"mock provider only supports modality 'image', got {modality!r}", retryable=False
            )

        # Simulated failure rate, so downstream code is exercised against the
        # partial-data case that real providers always eventually produce.
        fail_rate = float(params.get("fail_rate", 0.0))
        if fail_rate > 0:
            roll = int(hashlib.sha256(f"fail|{model}|{prompt}|{seed}".encode()).hexdigest()[:8], 16)
            if (roll % 10_000) / 10_000 < fail_rate:
                raise ProviderError(
                    f"mock: simulated content refusal for prompt {prompt[:32]!r}", retryable=False
                )

        digest = hashlib.sha256(f"{model}|{prompt}|{seed}".encode()).digest()
        bg = (digest[0], digest[1], digest[2])
        accent = (digest[3], digest[4], digest[5])
        data = _png(_SIZE, _SIZE, bg, accent)

        return Generation(
            data=data,
            ext="png",
            meta={"provider": "mock", "model": model, "seed": seed, "size": _SIZE},
        )
