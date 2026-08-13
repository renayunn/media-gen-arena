"""Tests for the Bradley-Terry implementation.

The first test is the important one: for two models the MLE has a closed form,
so the fit is checked against an exact analytic answer rather than against
itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from arena.ratings import (
    ELO_BASE,
    ELO_SCALE,
    Comparison,
    bootstrap_ci,
    fit_bradley_terry,
    predict_win_probability,
)


def duel(a: str, b: str, a_wins: int, b_wins: int, ties: int = 0) -> list[Comparison]:
    return (
        [Comparison(a, b, 1.0)] * a_wins
        + [Comparison(a, b, 0.0)] * b_wins
        + [Comparison(a, b, 0.5)] * ties
    )


class TestAnalyticSolution:
    """With two models, the unregularized MLE is exactly log(w_a / w_b)."""

    @pytest.mark.parametrize(
        ("a_wins", "b_wins"),
        [(60, 40), (75, 25), (90, 10), (50, 50), (99, 1)],
    )
    def test_two_model_mle_matches_closed_form(self, a_wins: int, b_wins: int) -> None:
        table = fit_bradley_terry(duel("a", "b", a_wins, b_wins), prior_weight=0.0)

        expected_gap = math.log(a_wins / b_wins)
        actual_gap = table.log_strength["a"] - table.log_strength["b"]

        assert actual_gap == pytest.approx(expected_gap, abs=1e-6)
        # Anchored to mean zero.
        assert table.log_strength["a"] + table.log_strength["b"] == pytest.approx(0.0, abs=1e-9)
        assert table.converged

    def test_even_record_gives_equal_strength(self) -> None:
        table = fit_bradley_terry(duel("a", "b", 50, 50), prior_weight=0.0)
        assert table.log_strength["a"] == pytest.approx(0.0, abs=1e-9)
        assert table.log_strength["b"] == pytest.approx(0.0, abs=1e-9)
        assert table.elo["a"] == pytest.approx(ELO_BASE, abs=1e-6)

    def test_implied_win_probability_matches_observed(self) -> None:
        table = fit_bradley_terry(duel("a", "b", 70, 30), prior_weight=0.0)
        assert predict_win_probability(table, "a", "b") == pytest.approx(0.70, abs=1e-6)


class TestTies:
    def test_tie_counts_as_half_a_win_each(self) -> None:
        # 40 wins each plus 20 ties is a dead heat.
        table = fit_bradley_terry(duel("a", "b", 40, 40, ties=20), prior_weight=0.0)
        assert table.log_strength["a"] == pytest.approx(0.0, abs=1e-9)

    def test_all_ties_is_a_dead_heat(self) -> None:
        table = fit_bradley_terry(duel("a", "b", 0, 0, ties=50), prior_weight=0.0)
        assert table.log_strength["a"] == pytest.approx(0.0, abs=1e-9)
        assert table.ties["a"] == 50

    def test_ties_are_tallied_separately(self) -> None:
        table = fit_bradley_terry(duel("a", "b", 10, 5, ties=5), prior_weight=0.0)
        assert table.ties["a"] == 5
        assert table.wins["a"] == pytest.approx(10 + 5 * 0.5)
        assert table.n_comparisons["a"] == 20


class TestOrdering:
    def test_recovers_known_ordering(self) -> None:
        comparisons = (
            duel("strong", "mid", 80, 20)
            + duel("mid", "weak", 75, 25)
            + duel("strong", "weak", 92, 8)
        )
        table = fit_bradley_terry(comparisons)
        ranked = [row["model"] for row in table.leaderboard()]
        assert ranked == ["strong", "mid", "weak"]

    def test_elo_scale_is_consistent_with_log_strength(self) -> None:
        table = fit_bradley_terry(duel("a", "b", 70, 30), prior_weight=0.0)
        for model in table.models:
            assert table.elo[model] == pytest.approx(
                ELO_BASE + ELO_SCALE * table.log_strength[model], abs=1e-9
            )

    def test_400_elo_points_is_ten_to_one_odds(self) -> None:
        # Definitional property of the Elo scale used here.
        assert 1.0 / (1.0 + math.exp(-400 / ELO_SCALE)) == pytest.approx(10 / 11, abs=1e-9)

    def test_argument_order_does_not_change_the_fit(self) -> None:
        forward = fit_bradley_terry(duel("a", "b", 70, 30), prior_weight=0.0)
        backward = fit_bradley_terry(duel("b", "a", 30, 70), prior_weight=0.0)
        assert forward.log_strength["a"] == pytest.approx(backward.log_strength["a"], abs=1e-9)


class TestRegularization:
    def test_undefeated_model_stays_finite_with_prior(self) -> None:
        # Without a prior this MLE diverges; the prior must keep it bounded.
        table = fit_bradley_terry(duel("a", "b", 30, 0), prior_weight=1.0)
        assert math.isfinite(table.log_strength["a"])
        assert table.log_strength["a"] > table.log_strength["b"]
        assert abs(table.log_strength["a"]) < 20

    def test_prior_shrinks_thin_evidence_more_than_thick(self) -> None:
        thin = fit_bradley_terry(duel("a", "b", 6, 0), prior_weight=1.0)
        thick = fit_bradley_terry(duel("a", "b", 600, 0), prior_weight=1.0)
        thin_gap = thin.log_strength["a"] - thin.log_strength["b"]
        thick_gap = thick.log_strength["a"] - thick.log_strength["b"]
        assert thin_gap < thick_gap


class TestConnectivity:
    def test_detects_disconnected_graph(self) -> None:
        comparisons = duel("a", "b", 10, 5) + duel("c", "d", 10, 5)
        table = fit_bradley_terry(comparisons)
        assert table.connected is False

    def test_connected_graph_reports_connected(self) -> None:
        comparisons = duel("a", "b", 10, 5) + duel("b", "c", 10, 5)
        table = fit_bradley_terry(comparisons)
        assert table.connected is True


class TestValidation:
    def test_rejects_empty_input(self) -> None:
        with pytest.raises(ValueError, match="no comparisons"):
            fit_bradley_terry([])

    def test_rejects_single_model(self) -> None:
        # Comparison() forbids self-play, so a one-model input can only arrive
        # via a hand-built object; simulate that with a namespace stand-in.
        class Fake:
            model_a = model_b = "solo"
            outcome = 1.0

        with pytest.raises(ValueError, match="at least two"):
            fit_bradley_terry([Fake()])  # type: ignore[list-item]

    def test_rejects_self_comparison(self) -> None:
        with pytest.raises(ValueError, match="itself"):
            Comparison("a", "a", 1.0)

    def test_rejects_invalid_outcome(self) -> None:
        with pytest.raises(ValueError, match="outcome must be"):
            Comparison("a", "b", 0.75)


class TestBootstrap:
    def test_intervals_bracket_the_point_estimate(self) -> None:
        comparisons = duel("a", "b", 70, 30) + duel("b", "c", 65, 35) + duel("a", "c", 80, 20)
        table = bootstrap_ci(comparisons, n_boot=400, seed=11)
        for model in table.models:
            low, high = table.ci[model]
            assert low <= table.elo[model] <= high

    def test_more_data_gives_tighter_intervals(self) -> None:
        small = bootstrap_ci(duel("a", "b", 30, 20) + duel("b", "c", 30, 20),
                             n_boot=300, seed=5)
        large = bootstrap_ci(duel("a", "b", 300, 200) + duel("b", "c", 300, 200),
                             n_boot=300, seed=5)
        small_width = small.ci["a"][1] - small.ci["a"][0]
        large_width = large.ci["a"][1] - large.ci["a"][0]
        assert large_width < small_width

    def test_bootstrap_is_reproducible_given_a_seed(self) -> None:
        comparisons = duel("a", "b", 70, 30) + duel("b", "c", 60, 40)
        first = bootstrap_ci(comparisons, n_boot=200, seed=42)
        second = bootstrap_ci(comparisons, n_boot=200, seed=42)
        assert first.ci == second.ci


def simulate_round_robin(
    truth: dict[str, float], n_per_pair: int, rng: np.random.Generator
) -> list[Comparison]:
    """Sample comparisons from the Bradley-Terry model with known strengths."""
    models = list(truth)
    out: list[Comparison] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b = models[i], models[j]
            p = 1 / (1 + math.exp(-(truth[a] - truth[b])))
            wins = rng.random(n_per_pair) < p
            out.extend(Comparison(a, b, float(w)) for w in wins)
    return out


class TestSimulatedRecovery:
    """Generate votes from known strengths; check the fit recovers them.

    Coverage is asserted across many replicates rather than on a single draw.
    Asserting that one sample's intervals contain the truth is a coin flip
    dressed up as a test — a correct 95% interval misses 5% of the time by
    construction, so such a test fails for the wrong reasons.
    """

    TRUTH = {"m1": 1.2, "m2": 0.4, "m3": 0.0, "m4": -0.9}

    def test_recovers_ordering(self) -> None:
        rng = np.random.default_rng(0)
        table = fit_bradley_terry(simulate_round_robin(self.TRUTH, 400, rng))
        assert [r["model"] for r in table.leaderboard()] == ["m1", "m2", "m3", "m4"]

    def test_point_estimates_converge_on_truth(self) -> None:
        """With a large sample the estimator should be near-exact (consistency)."""
        rng = np.random.default_rng(99)
        table = fit_bradley_terry(simulate_round_robin(self.TRUTH, 20_000, rng),
                                  prior_weight=0.0)
        mean_truth = sum(self.TRUTH.values()) / len(self.TRUTH)
        for model, value in self.TRUTH.items():
            assert table.log_strength[model] == pytest.approx(value - mean_truth, abs=0.03)

    def test_recovers_pairwise_gaps(self) -> None:
        rng = np.random.default_rng(3)
        comparisons = simulate_round_robin({"a": 0.8, "b": 0.0}, 4000, rng)
        table = fit_bradley_terry(comparisons, prior_weight=0.0)
        gap = table.log_strength["a"] - table.log_strength["b"]
        assert gap == pytest.approx(0.8, abs=0.1)

    def test_interval_coverage_is_near_nominal(self) -> None:
        """The headline claim: a 95% interval should contain the truth ~95% of the time.

        Two models, so the truth has a closed form and no estimation of the
        reference point is involved. 120 replicates gives a standard error on
        the coverage estimate of about 2 points, so the accepted band is wide
        enough not to flake and tight enough to catch a real miscalibration.
        """
        n, p_true = 300, 0.70
        true_gap_elo = ELO_SCALE * math.log(p_true / (1 - p_true))

        hits = 0
        replicates = 120
        for rep in range(replicates):
            rng = np.random.default_rng(rep)
            comparisons = [Comparison("a", "b", float(x)) for x in (rng.random(n) < p_true)]
            table = bootstrap_ci(comparisons, n_boot=100, seed=rep, prior_weight=0.0)
            low, high = table.ci["a"]
            # Ratings are anchored to mean zero, so the gap is twice the offset.
            gap_low, gap_high = 2 * (low - ELO_BASE), 2 * (high - ELO_BASE)
            hits += int(gap_low <= true_gap_elo <= gap_high)

        coverage = hits / replicates
        assert 0.88 <= coverage <= 1.0, f"95% intervals covered {coverage:.1%} of the time"
