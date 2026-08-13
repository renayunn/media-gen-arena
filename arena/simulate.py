"""Synthetic raters, for validating the analysis end to end.

The point is not to fake results. It is that a rating pipeline whose output you
cannot check against a known answer is a pipeline you are trusting on faith.
Here, mock models carry a hidden ``quality`` value; synthetic raters vote
according to the Bradley-Terry probability implied by those values, plus
configurable noise. Refitting should recover the ordering and place the true
strengths inside the bootstrap intervals — which the test suite asserts.

Three rater archetypes exercise the quality-control checks:

* ``honest``   — votes with the Bradley-Terry probability implied by true quality.
* ``lazy``     — votes at random, very fast.
* ``positional`` — mostly picks whichever side is on the left.

A note on ``error_rate``, which defaults to 0. An honest rater is *already*
noisy: on models 0.25 apart they pick the better one only 56% of the time,
because that is what the Bradley-Terry probability says. Flipping the answer
again on top of that is a second noise process the model cannot represent, and
it attenuates every measured gap — at an 8% flip rate a true gap of 2.0 is
recovered as 1.5. That attenuation is real and worth being able to demonstrate,
which is why the knob exists, but it must not be on by default or the
"recovers known strengths" check is quietly measuring the wrong thing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RATER_KINDS = ("honest", "lazy", "positional")


@dataclass(frozen=True)
class SyntheticRater:
    rater_id: str
    kind: str = "honest"
    # Extra flips applied on top of the Bradley-Terry draw. Default 0: see the
    # module docstring for why anything else attenuates the recovered gaps.
    error_rate: float = 0.0
    left_bias: float = 0.85  # used by 'positional'
    latency_range_ms: tuple[int, int] = (1500, 6000)

    def latency(self, rng: np.random.Generator) -> int:
        if self.kind == "lazy":
            return int(rng.integers(150, 600))
        low, high = self.latency_range_ms
        return int(rng.integers(low, high))

    def vote(
        self, *, quality_left: float, quality_right: float, rng: np.random.Generator
    ) -> str:
        if self.kind == "lazy":
            return str(rng.choice(["left", "right"]))

        if self.kind == "positional":
            return "left" if rng.random() < self.left_bias else "right"

        # Honest: draw from the Bradley-Terry probability on the true qualities.
        p_left = 1.0 / (1.0 + np.exp(-(quality_left - quality_right)))
        choice = "left" if rng.random() < p_left else "right"
        if self.error_rate and rng.random() < self.error_rate:
            choice = "right" if choice == "left" else "left"
        return choice


def default_panel(n_honest: int = 12, n_lazy: int = 1, n_positional: int = 1) -> list[SyntheticRater]:
    panel = [SyntheticRater(f"honest-{i:02d}", "honest") for i in range(1, n_honest + 1)]
    panel += [SyntheticRater(f"lazy-{i:02d}", "lazy") for i in range(1, n_lazy + 1)]
    panel += [SyntheticRater(f"pos-{i:02d}", "positional") for i in range(1, n_positional + 1)]
    return panel


def simulate_votes(
    store,
    study_id: str,
    qualities: dict[str, float],
    *,
    raters: list[SyntheticRater] | None = None,
    votes_per_rater: int | None = None,
    seed: int = 0,
) -> int:
    """Have a panel of synthetic raters vote through a study.

    Args:
        store: A ``StudyStore``.
        study_id: Study to vote on.
        qualities: True latent quality per model id (log-strength scale).
        raters: Panel; defaults to ``default_panel()``.
        votes_per_rater: Cap per rater; ``None`` means vote on everything.
        seed: RNG seed.

    Returns:
        Number of votes recorded.
    """
    raters = raters or default_panel()
    rng = np.random.default_rng(seed)
    recorded = 0

    for rater in raters:
        cast = 0
        while True:
            if votes_per_rater is not None and cast >= votes_per_rater:
                break
            pair = store.next_pair(study_id, rater.rater_id)
            if pair is None:
                break
            choice = rater.vote(
                quality_left=qualities.get(pair["model_left"], 0.0),
                quality_right=qualities.get(pair["model_right"], 0.0),
                rng=rng,
            )
            store.record_vote(
                pair_id=pair["pair_id"],
                rater_id=rater.rater_id,
                choice=choice,
                latency_ms=rater.latency(rng),
            )
            recorded += 1
            cast += 1

    return recorded
