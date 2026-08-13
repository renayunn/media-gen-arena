"""Bradley-Terry rating estimation with bootstrap confidence intervals.

The Bradley-Terry model assigns each model a latent strength ``p_i`` and says

    P(i beats j) = p_i / (p_i + p_j)

Fitting is by the minorization-maximization (MM) iteration of Hunter (2004),
which is monotone — every step increases the log-likelihood — and needs no step
size or gradient. Working in strengths and reporting log-strengths keeps the
arithmetic stable.

Two practical details that matter more than the estimator itself:

**Identifiability.** The MLE is finite only if the comparison graph is connected
and no model is undefeated or winless; otherwise a strength runs to 0 or
infinity. A small symmetric prior (``prior_weight`` virtual comparisons against
an average opponent) keeps every estimate finite and shrinks models with thin
data toward the middle, which is the honest place for them to sit.

**Ties** count as half a win to each side. This is the standard arena
convention and is exact under the MM update, which accepts fractional wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Elo-style display scale: a 400-point gap means ~10:1 odds.
ELO_SCALE = 400.0 / np.log(10.0)
ELO_BASE = 1500.0

DEFAULT_PRIOR_WEIGHT = 1.0
MAX_ITERS = 10_000
TOLERANCE = 1e-10


@dataclass(frozen=True)
class Comparison:
    """One pairwise judgement between two models on one prompt."""

    model_a: str
    model_b: str
    # 1.0 = a won, 0.0 = b won, 0.5 = tie
    outcome: float

    def __post_init__(self) -> None:
        if self.outcome not in (0.0, 0.5, 1.0):
            raise ValueError(f"outcome must be 0.0, 0.5, or 1.0; got {self.outcome}")
        if self.model_a == self.model_b:
            raise ValueError(f"cannot compare {self.model_a!r} with itself")


@dataclass
class RatingTable:
    """Fitted ratings for a set of models."""

    models: list[str]
    log_strength: dict[str, float]
    elo: dict[str, float]
    wins: dict[str, float]
    losses: dict[str, float]
    ties: dict[str, int]
    n_comparisons: dict[str, int]
    iterations: int
    converged: bool
    connected: bool
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    ci_level: float = 0.95

    def leaderboard(self) -> list[dict]:
        """Models ordered best first, with win rates and CIs where available."""
        rows = []
        for m in sorted(self.models, key=lambda x: -self.elo[x]):
            n = self.n_comparisons[m]
            lo, hi = self.ci.get(m, (float("nan"), float("nan")))
            rows.append(
                {
                    "model": m,
                    "elo": round(self.elo[m], 1),
                    "elo_ci_low": round(lo, 1) if lo == lo else None,
                    "elo_ci_high": round(hi, 1) if hi == hi else None,
                    "log_strength": round(self.log_strength[m], 4),
                    "wins": self.wins[m],
                    "losses": self.losses[m],
                    "ties": self.ties[m],
                    "comparisons": n,
                    "win_rate": round(self.wins[m] / n, 4) if n else None,
                }
            )
        return rows


def _index(models: list[str]) -> dict[str, int]:
    return {m: i for i, m in enumerate(models)}


def _matrices(comparisons: list[Comparison], models: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (wins, counts) where wins[i, j] is i's win credit over j."""
    idx = _index(models)
    n = len(models)
    wins = np.zeros((n, n), dtype=float)
    counts = np.zeros((n, n), dtype=float)

    for c in comparisons:
        i, j = idx[c.model_a], idx[c.model_b]
        wins[i, j] += c.outcome
        wins[j, i] += 1.0 - c.outcome
        counts[i, j] += 1.0
        counts[j, i] += 1.0
    return wins, counts


def _is_connected(counts: np.ndarray) -> bool:
    """Whether every model is reachable from every other via comparisons."""
    n = counts.shape[0]
    if n <= 1:
        return True
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for other in range(n):
            if other not in seen and counts[node, other] > 0:
                seen.add(other)
                stack.append(other)
    return len(seen) == n


def fit_bradley_terry(
    comparisons: list[Comparison],
    *,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    max_iters: int = MAX_ITERS,
    tolerance: float = TOLERANCE,
) -> RatingTable:
    """Fit Bradley-Terry strengths by MM iteration.

    Args:
        comparisons: Pairwise outcomes.
        prior_weight: Virtual comparisons split evenly win/loss against an
            average opponent. 0 gives the unregularized MLE, which may not exist.
        max_iters: Iteration cap.
        tolerance: Convergence threshold on max change in log-strength.

    Returns:
        A RatingTable. ``ci`` is empty until ``bootstrap_ci`` is applied.
    """
    if not comparisons:
        raise ValueError("no comparisons supplied — nothing to fit")

    models = sorted({m for c in comparisons for m in (c.model_a, c.model_b)})
    if len(models) < 2:
        raise ValueError("need at least two distinct models to fit ratings")

    wins, counts = _matrices(comparisons, models)
    connected = _is_connected(counts)
    n = len(models)

    # Symmetric prior: each model gets prior_weight/2 wins and losses against a
    # virtual average opponent, represented as extra mass spread over rivals.
    if prior_weight > 0:
        spread = prior_weight / max(1, n - 1)
        off_diag = ~np.eye(n, dtype=bool)
        counts[off_diag] += spread
        wins[off_diag] += spread / 2.0

    total_wins = wins.sum(axis=1)
    strengths = np.ones(n, dtype=float)
    iterations = 0
    converged = False

    for step in range(1, max_iters + 1):
        iterations = step
        prev_log = np.log(strengths)

        # p_i <- W_i / sum_j n_ij / (p_i + p_j)
        pairwise_sum = strengths[:, None] + strengths[None, :]
        np.fill_diagonal(pairwise_sum, 1.0)  # diagonal is never used; avoid /0
        denom = (counts / pairwise_sum).sum(axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            updated = np.where(denom > 0, total_wins / denom, strengths)

        # Guard against a model with zero win credit collapsing to exactly 0.
        updated = np.clip(updated, 1e-12, 1e12)
        # Anchor: geometric mean 1, i.e. mean log-strength 0.
        updated /= np.exp(np.mean(np.log(updated)))
        strengths = updated

        if np.max(np.abs(np.log(strengths) - prev_log)) < tolerance:
            converged = True
            break

    log_strength = np.log(strengths)
    log_strength -= log_strength.mean()

    # Reported tallies exclude the prior, so they reflect observed votes only.
    obs_wins, obs_counts = _matrices(comparisons, models)
    tie_counts = {m: 0 for m in models}
    for c in comparisons:
        if c.outcome == 0.5:
            tie_counts[c.model_a] += 1
            tie_counts[c.model_b] += 1

    return RatingTable(
        models=models,
        log_strength={m: float(log_strength[i]) for i, m in enumerate(models)},
        elo={m: float(ELO_BASE + ELO_SCALE * log_strength[i]) for i, m in enumerate(models)},
        wins={m: float(obs_wins[i].sum()) for i, m in enumerate(models)},
        losses={
            m: float(obs_counts[i].sum() - obs_wins[i].sum()) for i, m in enumerate(models)
        },
        ties=tie_counts,
        n_comparisons={m: int(obs_counts[i].sum()) for i, m in enumerate(models)},
        iterations=iterations,
        converged=converged,
        connected=connected,
    )


def bootstrap_ci(
    comparisons: list[Comparison],
    *,
    n_boot: int = 1000,
    level: float = 0.95,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    seed: int = 0,
) -> RatingTable:
    """Fit ratings and attach percentile bootstrap confidence intervals.

    Comparisons are resampled with replacement and the model refit on each
    replicate. Intervals are percentile intervals on the Elo scale. Replicates
    that happen to omit a model entirely contribute nothing for that model.
    """
    table = fit_bradley_terry(comparisons, prior_weight=prior_weight)

    rng = np.random.default_rng(seed)
    n = len(comparisons)
    draws: dict[str, list[float]] = {m: [] for m in table.models}

    for _ in range(n_boot):
        picks = rng.integers(0, n, size=n)
        replicate = [comparisons[k] for k in picks]
        try:
            fit = fit_bradley_terry(replicate, prior_weight=prior_weight)
        except ValueError:
            continue  # replicate degenerated to a single model
        for m, value in fit.elo.items():
            if m in draws:
                draws[m].append(value)

    alpha = (1.0 - level) / 2.0
    table.ci = {
        m: (
            float(np.percentile(vals, 100 * alpha)),
            float(np.percentile(vals, 100 * (1 - alpha))),
        )
        for m, vals in draws.items()
        if len(vals) >= 20  # too few replicates to quote an interval
    }
    table.ci_level = level
    return table


def predict_win_probability(table: RatingTable, model_a: str, model_b: str) -> float:
    """Model-implied P(model_a beats model_b), useful for calibration checks."""
    delta = table.log_strength[model_a] - table.log_strength[model_b]
    return float(1.0 / (1.0 + np.exp(-delta)))
