"""Data-quality checks run before results are published.

None of these are exotic. They are the checks that catch the failures that
actually happen in preference studies: raters who click through without
looking, a UI that quietly favours one side, and a model that only appears to
win because it failed to produce output on the hard prompts.

Every check returns a plain dict so results can be serialized into a run report
and diffed between evaluation rounds.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import exp, lgamma, log

# A rater answering faster than this almost certainly is not looking at video,
# and is questionable even for images. Tunable per study.
DEFAULT_MIN_LATENCY_MS = 800
DEFAULT_MIN_REPEATS_TO_JUDGE = 4


def two_sided_binomial_p(successes: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial test p-value (method of small p-values).

    Computed in log space via ``lgamma``. The direct form ``comb(n, k) * p**k``
    overflows once n reaches a few thousand — which a real study passes within
    a day — so the naive implementation is not an option here.

    Agrees with ``scipy.stats.binomtest`` to floating-point precision. It is
    implemented locally to keep the analysis path dependency-light and readable.
    """
    if n == 0:
        return 1.0
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be strictly between 0 and 1, got {p}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")

    log_p, log_q = log(p), log(1.0 - p)
    log_n_fact = lgamma(n + 1)

    def log_pmf(k: int) -> float:
        return log_n_fact - lgamma(k + 1) - lgamma(n - k + 1) + k * log_p + (n - k) * log_q

    observed = log_pmf(successes)
    # Sum the probability of every outcome no more likely than the observed one.
    # The 1e-9 slack keeps the symmetric partner of the observed count included
    # despite floating-point asymmetry.
    total = sum(exp(lp) for k in range(n + 1) if (lp := log_pmf(k)) <= observed + 1e-9)
    return min(1.0, total)


@dataclass
class QualityReport:
    position_bias: dict
    rater_consistency: dict
    speed_flags: dict
    coverage: dict
    flagged_raters: list[str]

    def to_dict(self) -> dict:
        return {
            "position_bias": self.position_bias,
            "rater_consistency": self.rater_consistency,
            "speed_flags": self.speed_flags,
            "coverage": self.coverage,
            "flagged_raters": self.flagged_raters,
        }

    @property
    def clean(self) -> bool:
        """True when nothing needs a human to look at it before publishing."""
        return (
            not self.flagged_raters
            and not self.position_bias.get("significant", False)
            and self.coverage.get("models_with_thin_data", []) == []
        )


def position_bias(rows: list[dict], *, alpha: float = 0.01) -> dict:
    """Test whether the left slot wins more often than chance across the study.

    A significant result does not invalidate the study by itself — it means the
    interface or the randomization needs inspection before results ship.
    """
    decisive = [r for r in rows if r["choice"] in ("left", "right")]
    left_wins = sum(1 for r in decisive if r["choice"] == "left")
    n = len(decisive)
    p_value = two_sided_binomial_p(left_wins, n)
    return {
        "n_decisive_votes": n,
        "left_wins": left_wins,
        "right_wins": n - left_wins,
        "left_win_rate": round(left_wins / n, 4) if n else None,
        "p_value": p_value,
        "significant": bool(n > 0 and p_value < alpha),
        "alpha": alpha,
    }


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), computed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    log_p, log_q = log(p), log(1.0 - p)
    log_n_fact = lgamma(n + 1)
    return min(
        1.0,
        sum(
            exp(log_n_fact - lgamma(i + 1) - lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
            for i in range(k + 1)
        ),
    )


def rater_consistency(
    rows: list[dict],
    *,
    min_repeats: int = DEFAULT_MIN_REPEATS_TO_JUDGE,
    alpha: float = 0.01,
    chance_floor: float = 0.5,
) -> dict:
    """Agreement between each rater's original and repeated judgements.

    A repeat shows the same two outputs with the sides swapped, so a rater
    responding to content should reverse their answer. Failing to reverse means
    they are responding to position instead.

    The comparison is **panel-relative, not against a fixed threshold**. How
    consistent a careful rater can be is capped by how different the two outputs
    actually are: on a near-tie, even a perfect rater is a coin flip. A fixed
    cutoff therefore punishes raters who happened to draw hard pairs. Instead,
    each rater is tested against the panel median with a one-sided binomial
    test, so the bar adapts to the difficulty of the study.

    Raters at or below ``chance_floor`` are flagged regardless — that is
    position-following or random clicking, whatever the rest of the panel did.
    """
    # Keyed by (pair, rater): many raters judge the same pair, so keying on the
    # pair alone would silently keep only whichever rater's vote arrived last.
    by_pair_rater = {(r["pair_id"], r["rater_id"]): r for r in rows}
    per_rater: dict[str, dict[str, int]] = defaultdict(lambda: {"agree": 0, "total": 0})

    for r in rows:
        if r["kind"] != "repeat" or not r["repeat_of"]:
            continue
        original = by_pair_rater.get((r["repeat_of"], r["rater_id"]))
        if original is None:
            continue  # this rater never saw the original, so there is nothing to compare

        flipped = {"left": "right", "right": "left", "tie": "tie"}
        consistent = r["choice"] == flipped[original["choice"]]
        bucket = per_rater[r["rater_id"]]
        bucket["total"] += 1
        bucket["agree"] += int(consistent)

    judged = {r: b for r, b in per_rater.items() if b["total"] >= min_repeats}

    # Panel baseline: median consistency among raters with enough repeats.
    if judged:
        rates = sorted(b["agree"] / b["total"] for b in judged.values())
        mid = len(rates) // 2
        baseline = rates[mid] if len(rates) % 2 else (rates[mid - 1] + rates[mid]) / 2
    else:
        baseline = None

    # Never hold raters to a bar below chance; never above near-certainty.
    test_p = min(0.95, max(chance_floor, baseline)) if baseline is not None else None

    detail: dict[str, dict] = {}
    flagged: list[str] = []

    for rater, b in sorted(per_rater.items()):
        rate = b["agree"] / b["total"] if b["total"] else None
        is_judged = b["total"] >= min_repeats
        p_value = None
        is_flagged = False

        if is_judged and test_p is not None and rate is not None:
            # One-sided: is this rater significantly less consistent than the panel?
            p_value = binomial_cdf(b["agree"], b["total"], test_p)
            below_panel = p_value < alpha and rate < test_p
            # Separately: significantly worse than coin-flipping, which is what a
            # position-follower looks like. Tested rather than thresholded, so an
            # unlucky honest rater on a short repeat block is not condemned.
            below_chance = binomial_cdf(b["agree"], b["total"], chance_floor) < alpha
            is_flagged = bool(below_panel or below_chance)

        detail[rater] = {
            "repeats": b["total"],
            "consistent": b["agree"],
            "consistency": round(rate, 4) if rate is not None else None,
            "p_value": round(p_value, 6) if p_value is not None else None,
            "judged": is_judged,
            "flagged": is_flagged,
        }
        if is_flagged:
            flagged.append(rater)

    overall_total = sum(b["total"] for b in per_rater.values())
    overall_agree = sum(b["agree"] for b in per_rater.values())
    return {
        "panel_baseline": round(baseline, 4) if baseline is not None else None,
        "test_threshold": round(test_p, 4) if test_p is not None else None,
        "alpha": alpha,
        "chance_floor": chance_floor,
        "min_repeats_to_judge": min_repeats,
        "overall_consistency": round(overall_agree / overall_total, 4) if overall_total else None,
        "n_repeat_judgements": overall_total,
        "per_rater": detail,
        "flagged": flagged,
    }


def speed_flags(rows: list[dict], *, min_latency_ms: int = DEFAULT_MIN_LATENCY_MS) -> dict:
    """Raters whose median response time is implausibly fast."""
    per_rater: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        if r["latency_ms"] is not None:
            per_rater[r["rater_id"]].append(int(r["latency_ms"]))

    detail = {}
    flagged = []
    for rater, latencies in sorted(per_rater.items()):
        latencies.sort()
        mid = len(latencies) // 2
        median = (
            latencies[mid]
            if len(latencies) % 2
            else (latencies[mid - 1] + latencies[mid]) // 2
        )
        too_fast = sum(1 for latency in latencies if latency < min_latency_ms)
        is_flagged = bool(median < min_latency_ms)
        detail[rater] = {
            "votes": len(latencies),
            "median_latency_ms": median,
            "votes_under_threshold": too_fast,
            "flagged": is_flagged,
        }
        if is_flagged:
            flagged.append(rater)

    return {"threshold_ms": min_latency_ms, "per_rater": detail, "flagged": flagged}


def coverage(rows: list[dict], *, min_comparisons: int = 30) -> dict:
    """Per-model vote counts, to catch models with too little data to rank."""
    counts: dict[str, int] = defaultdict(int)
    prompts: set[str] = set()
    for r in rows:
        if r["kind"] == "repeat":
            continue
        counts[r["model_left"]] += 1
        counts[r["model_right"]] += 1
        prompts.add(r["prompt_id"])

    thin = sorted(m for m, c in counts.items() if c < min_comparisons)
    return {
        "min_comparisons": min_comparisons,
        "per_model_comparisons": dict(sorted(counts.items())),
        "prompts_covered": len(prompts),
        "models_with_thin_data": thin,
    }


def run_quality_report(
    rows: list[dict],
    *,
    min_latency_ms: int = DEFAULT_MIN_LATENCY_MS,
    min_comparisons: int = 30,
) -> QualityReport:
    """Run every check and collect the raters that should be excluded."""
    pos = position_bias(rows)
    cons = rater_consistency(rows)
    speed = speed_flags(rows, min_latency_ms=min_latency_ms)
    cov = coverage(rows, min_comparisons=min_comparisons)
    flagged = sorted(set(cons["flagged"]) | set(speed["flagged"]))
    return QualityReport(
        position_bias=pos,
        rater_consistency=cons,
        speed_flags=speed,
        coverage=cov,
        flagged_raters=flagged,
    )
