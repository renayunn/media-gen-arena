"""Tests for generation, pairing, quality control, and the full pipeline.

The end-to-end test is the one that matters most: it runs the real code path
from generation through to a fitted leaderboard and asserts that the ratings
recover strengths the fit never saw.
"""

from __future__ import annotations

import pytest

from arena.config import RunConfig
from arena.diagnostics import (
    coverage,
    position_bias,
    rater_consistency,
    run_quality_report,
    speed_flags,
    two_sided_binomial_p,
)
from arena.generate import build_grid, execute_run
from arena.prompts import load_prompts
from arena.providers import MockProvider, ProviderError, get_provider
from arena.ratings import bootstrap_ci
from arena.simulate import SyntheticRater, simulate_votes
from arena.storage import RunStore
from arena.study import StudyStore, build_pairs, votes_to_comparisons


@pytest.fixture
def small_config(tmp_path):
    """A three-model, four-prompt mock run written under tmp_path."""
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(
        "\n".join(
            f'{{"id": "p{i:02d}", "text": "prompt number {i}"}}' for i in range(1, 5)
        )
    )
    return RunConfig.from_dict({
        "name": "unit",
        "prompt_set": str(prompts),
        "output_dir": str(tmp_path / "runs"),
        "concurrency": 4,
        "seeds": [0],
        "models": [
            {"id": "strong", "provider": "mock", "model": "mock/s",
             "modality": "image", "params": {"quality": 1.0}},
            {"id": "mid", "provider": "mock", "model": "mock/m",
             "modality": "image", "params": {"quality": 0.0}},
            {"id": "weak", "provider": "mock", "model": "mock/w",
             "modality": "image", "params": {"quality": -1.0}},
        ],
    })


@pytest.fixture
def wide_config(tmp_path):
    """Same three models over 24 prompts — enough votes to rate precisely."""
    prompts = tmp_path / "wide_prompts.jsonl"
    prompts.write_text(
        "\n".join(f'{{"id": "w{i:02d}", "text": "wide prompt {i}"}}' for i in range(1, 25))
    )
    return RunConfig.from_dict({
        "name": "wide",
        "prompt_set": str(prompts),
        "output_dir": str(tmp_path / "runs_wide"),
        "concurrency": 8,
        "seeds": [0],
        "models": [
            {"id": "strong", "provider": "mock", "model": "mock/s",
             "modality": "image", "params": {"quality": 1.0}},
            {"id": "mid", "provider": "mock", "model": "mock/m",
             "modality": "image", "params": {"quality": 0.0}},
            {"id": "weak", "provider": "mock", "model": "mock/w",
             "modality": "image", "params": {"quality": -1.0}},
        ],
    })


class TestMockProvider:
    def test_output_is_deterministic(self) -> None:
        p = MockProvider()
        first = p.generate(model="m", prompt="a cat", seed=0, modality="image", params={})
        second = p.generate(model="m", prompt="a cat", seed=0, modality="image", params={})
        assert first.data == second.data

    def test_seed_changes_output(self) -> None:
        p = MockProvider()
        a = p.generate(model="m", prompt="a cat", seed=0, modality="image", params={})
        b = p.generate(model="m", prompt="a cat", seed=1, modality="image", params={})
        assert a.data != b.data

    def test_model_changes_output(self) -> None:
        p = MockProvider()
        a = p.generate(model="m1", prompt="a cat", seed=0, modality="image", params={})
        b = p.generate(model="m2", prompt="a cat", seed=0, modality="image", params={})
        assert a.data != b.data

    def test_emits_a_valid_png_header(self) -> None:
        gen = MockProvider().generate(
            model="m", prompt="x", seed=0, modality="image", params={}
        )
        assert gen.data.startswith(b"\x89PNG\r\n\x1a\n")
        assert gen.data.endswith(b"IEND\xaeB`\x82")
        assert gen.ext == "png"

    def test_video_modality_rejected(self) -> None:
        with pytest.raises(ProviderError, match="only supports modality"):
            MockProvider().generate(
                model="m", prompt="x", seed=0, modality="video", params={}
            )

    def test_simulated_failures_are_deterministic(self) -> None:
        p = MockProvider()
        outcomes = []
        for trial in range(40):
            try:
                p.generate(model="m", prompt=f"p{trial}", seed=0,
                           modality="image", params={"fail_rate": 0.5})
                outcomes.append(True)
            except ProviderError:
                outcomes.append(False)
        repeat = []
        for trial in range(40):
            try:
                p.generate(model="m", prompt=f"p{trial}", seed=0,
                           modality="image", params={"fail_rate": 0.5})
                repeat.append(True)
            except ProviderError:
                repeat.append(False)
        assert outcomes == repeat
        assert not all(outcomes), "fail_rate=0.5 should produce some failures"

    def test_unknown_provider_is_explicit(self) -> None:
        with pytest.raises(ProviderError, match="unknown provider"):
            get_provider("definitely-not-a-provider")


class TestGeneration:
    def test_grid_is_the_full_cross_product(self, small_config) -> None:
        prompts = load_prompts(small_config.prompt_set)
        grid = build_grid(small_config, prompts)
        assert len(grid) == 3 * 4 * 1
        assert len({c.key for c in grid}) == len(grid)

    def test_every_model_sees_every_prompt(self, small_config) -> None:
        run_id, manifest = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        seen = {}
        for a in store.artifacts():
            seen.setdefault(a.model_id, set()).add(a.prompt_id)
        assert len(seen) == 3
        assert all(prompts == {"p01", "p02", "p03", "p04"} for prompts in seen.values())
        assert manifest["succeeded"] == 12

    def test_run_is_reproducible(self, small_config, tmp_path) -> None:
        """Same config, fresh output dir -> identical content hashes."""
        run_a, _ = execute_run(small_config, run_id="a")
        run_b, _ = execute_run(small_config, run_id="b")

        def hashes(run_id):
            store = RunStore(small_config.output_dir, run_id)
            return {(x.model_id, x.prompt_id, x.seed): x.sha256 for x in store.artifacts()}

        assert hashes(run_a) == hashes(run_b)

    def test_resume_skips_completed_cells(self, small_config) -> None:
        run_id, first = execute_run(small_config)
        assert first["attempted"] == 12

        _, second = execute_run(small_config, run_id=run_id, resume=True)
        assert second["attempted"] == 0
        assert second["skipped_existing"] == 12
        assert second["succeeded"] == 12

    def test_failures_are_recorded_not_dropped(self, tmp_path) -> None:
        prompts = tmp_path / "p.jsonl"
        prompts.write_text(
            "\n".join(f'{{"id": "p{i:02d}", "text": "text {i}"}}' for i in range(1, 21))
        )
        config = RunConfig.from_dict({
            "name": "failing",
            "prompt_set": str(prompts),
            "output_dir": str(tmp_path / "runs"),
            "seeds": [0],
            "models": [
                {"id": "flaky", "provider": "mock", "model": "mock/f",
                 "modality": "image", "params": {"fail_rate": 0.5}},
                {"id": "solid", "provider": "mock", "model": "mock/s", "modality": "image"},
            ],
        })
        _, manifest = execute_run(config)
        assert manifest["failed"] > 0
        assert manifest["succeeded"] + manifest["failed"] == 40
        assert manifest["per_model"]["solid"]["error"] == 0
        assert manifest["per_model"]["flaky"]["error"] > 0

    def test_manifest_records_the_config_fingerprint(self, small_config) -> None:
        run_id, manifest = execute_run(small_config)
        assert manifest["config_id"] == small_config.config_id
        assert run_id.endswith(small_config.config_id)


class TestPairing:
    def test_never_pairs_a_model_with_itself(self, small_config) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        for item in build_pairs(store.artifacts(), prompts, seed=0):
            assert item.model_left != item.model_right

    def test_all_model_pairs_covered_per_prompt(self, small_config) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        items = [i for i in build_pairs(store.artifacts(), prompts, seed=0, repeat_fraction=0)
                 if i.kind == "main"]
        # 3 models -> 3 pairs per prompt, 4 prompts
        assert len(items) == 12

    def test_repeats_swap_sides_and_reference_the_original(self, small_config) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        items = build_pairs(store.artifacts(), prompts, seed=0, repeat_fraction=0.5)

        by_id = {i.pair_id: i for i in items}
        repeats = [i for i in items if i.kind == "repeat"]
        assert repeats
        for r in repeats:
            original = by_id[r.repeat_of]
            assert r.model_left == original.model_right
            assert r.model_right == original.model_left
            assert r.left_path == original.right_path

    def test_pairing_is_deterministic_given_a_seed(self, small_config) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        first = build_pairs(list(store.artifacts()), prompts, seed=7)
        second = build_pairs(list(store.artifacts()), prompts, seed=7)
        assert [(i.prompt_id, i.model_left, i.model_right) for i in first] == [
            (i.prompt_id, i.model_left, i.model_right) for i in second
        ]

    def test_positions_are_randomized_across_the_study(self, small_config) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        items = build_pairs(list(store.artifacts()), prompts, seed=0, repeat_fraction=0)
        # 'strong' should not always land on the same side.
        sides = {i.model_left for i in items}
        assert len(sides) > 1

    def test_prompts_with_one_model_are_skipped(self, tmp_path) -> None:
        prompts = tmp_path / "p.jsonl"
        prompts.write_text('{"id": "p1", "text": "only one model succeeds"}')
        config = RunConfig.from_dict({
            "name": "single", "prompt_set": str(prompts),
            "output_dir": str(tmp_path / "runs"), "seeds": [0],
            "models": [{"id": "only", "provider": "mock", "model": "mock/o",
                        "modality": "image"}],
        })
        run_id, _ = execute_run(config)
        store = RunStore(config.output_dir, run_id)
        with pytest.raises(ValueError, match="no comparable pairs"):
            build_pairs(store.artifacts(), {"p1": "x"}, seed=0)


class TestDiagnostics:
    def test_binomial_matches_known_values(self) -> None:
        assert two_sided_binomial_p(5, 10) == pytest.approx(1.0)
        assert two_sided_binomial_p(10, 10) == pytest.approx(2 * 0.5**10)
        assert two_sided_binomial_p(0, 10) == pytest.approx(2 * 0.5**10)
        assert two_sided_binomial_p(9, 10) == pytest.approx(0.021484375, abs=1e-9)

    def test_position_bias_flags_a_skewed_study(self) -> None:
        rows = [{"choice": "left", "kind": "main"} for _ in range(90)]
        rows += [{"choice": "right", "kind": "main"} for _ in range(10)]
        result = position_bias(rows)
        assert result["significant"] is True
        assert result["left_win_rate"] == pytest.approx(0.9)

    def test_position_bias_accepts_a_balanced_study(self) -> None:
        rows = [{"choice": "left", "kind": "main"} for _ in range(50)]
        rows += [{"choice": "right", "kind": "main"} for _ in range(50)]
        assert position_bias(rows)["significant"] is False

    def test_ties_excluded_from_position_test(self) -> None:
        rows = [{"choice": "tie", "kind": "main"} for _ in range(100)]
        rows += [{"choice": "left", "kind": "main"}, {"choice": "right", "kind": "main"}]
        assert position_bias(rows)["n_decisive_votes"] == 2

    def test_consistency_rewards_a_flipped_repeat(self) -> None:
        rows = [
            {"pair_id": "a1", "repeat_of": None, "kind": "main",
             "rater_id": "r1", "choice": "left"},
            {"pair_id": "a2", "repeat_of": "a1", "kind": "repeat",
             "rater_id": "r1", "choice": "right"},
        ]
        result = rater_consistency(rows, min_repeats=1)
        assert result["per_rater"]["r1"]["consistency"] == 1.0

    def test_consistency_penalizes_a_position_follower(self) -> None:
        rows = []
        for i in range(10):
            rows.append({"pair_id": f"m{i}", "repeat_of": None, "kind": "main",
                         "rater_id": "r1", "choice": "left"})
            rows.append({"pair_id": f"r{i}", "repeat_of": f"m{i}", "kind": "repeat",
                         "rater_id": "r1", "choice": "left"})
        result = rater_consistency(rows, min_repeats=4)
        assert result["per_rater"]["r1"]["consistency"] == 0.0
        assert "r1" in result["flagged"]

    def test_repeats_from_other_raters_are_ignored(self) -> None:
        rows = [
            {"pair_id": "a1", "repeat_of": None, "kind": "main",
             "rater_id": "r1", "choice": "left"},
            {"pair_id": "a2", "repeat_of": "a1", "kind": "repeat",
             "rater_id": "r2", "choice": "left"},
        ]
        assert rater_consistency(rows, min_repeats=1)["n_repeat_judgements"] == 0

    def test_speed_flag_catches_a_fast_clicker(self) -> None:
        rows = [{"rater_id": "fast", "latency_ms": 100} for _ in range(20)]
        rows += [{"rater_id": "careful", "latency_ms": 4000} for _ in range(20)]
        result = speed_flags(rows)
        assert result["flagged"] == ["fast"]
        assert result["per_rater"]["careful"]["flagged"] is False

    def test_coverage_reports_thin_models(self) -> None:
        rows = [{"model_left": "a", "model_right": "b", "kind": "main", "prompt_id": "p1"}] * 5
        result = coverage(rows, min_comparisons=10)
        assert sorted(result["models_with_thin_data"]) == ["a", "b"]


class TestEndToEnd:
    def test_full_pipeline_recovers_known_strengths(self, wide_config, tmp_path) -> None:
        # 1. generate
        run_id, manifest = execute_run(wide_config)
        assert manifest["succeeded"] == 72  # 3 models x 24 prompts

        # 2. build a blind study
        store = RunStore(wide_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(wide_config.prompt_set)}
        items = build_pairs(store.artifacts(), prompts, seed=1, repeat_fraction=0.2)

        study_store = StudyStore(tmp_path / "study.db")
        study_id = study_store.create_study(
            run_id=run_id, config_id=wide_config.config_id,
            modality="image", items=items,
        )

        # 3. collect votes from honest raters with known ground truth
        truth = {m.id: float(m.params.get("quality", 0.0)) for m in wide_config.models}
        panel = [SyntheticRater(f"h{i}", "honest", error_rate=0.05) for i in range(25)]
        n_votes = simulate_votes(study_store, study_id, truth, raters=panel, seed=2)
        assert n_votes > 1500

        # 4. quality control
        rows = study_store.vote_rows(study_id)
        report = run_quality_report(rows, min_comparisons=1)
        assert report.position_bias["significant"] is False, "honest raters show no position bias"
        assert report.flagged_raters == [], "honest raters should not be flagged"

        # 5. ratings recover the true ordering and are close to the true gaps.
        # A tolerance rather than an interval check: a single draw's interval
        # misses 5% of the time by construction, which would make this flaky.
        comparisons = votes_to_comparisons(rows)
        table = bootstrap_ci(comparisons, n_boot=200, seed=4)
        assert [r["model"] for r in table.leaderboard()] == ["strong", "mid", "weak"]

        mean_truth = sum(truth.values()) / len(truth)
        for model, value in truth.items():
            assert table.log_strength[model] == pytest.approx(value - mean_truth, abs=0.30), (
                f"{model}: fitted {table.log_strength[model]:+.3f} "
                f"vs true {value - mean_truth:+.3f}"
            )

    def test_bad_raters_are_flagged_and_excludable(self, wide_config, tmp_path) -> None:
        run_id, _ = execute_run(wide_config)
        store = RunStore(wide_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(wide_config.prompt_set)}
        items = build_pairs(store.artifacts(), prompts, seed=1, repeat_fraction=0.3)

        study_store = StudyStore(tmp_path / "study.db")
        study_id = study_store.create_study(
            run_id=run_id, config_id="c", modality="image", items=items
        )

        truth = {m.id: float(m.params.get("quality", 0.0)) for m in wide_config.models}
        panel = [SyntheticRater(f"h{i}", "honest") for i in range(6)]
        panel += [SyntheticRater("lazy-1", "lazy"), SyntheticRater("pos-1", "positional")]
        simulate_votes(study_store, study_id, truth, raters=panel, seed=5)

        rows = study_store.vote_rows(study_id)
        report = run_quality_report(rows, min_comparisons=1)

        assert "lazy-1" in report.speed_flags["flagged"], "a 150ms clicker should be caught"
        assert "pos-1" in report.rater_consistency["flagged"], "a left-picker should be caught"
        # The honest majority must survive both checks, or the filter is useless.
        honest = {f"h{i}" for i in range(6)}
        assert honest.isdisjoint(report.flagged_raters), (
            f"honest raters wrongly flagged: {honest & set(report.flagged_raters)}"
        )

        clean = votes_to_comparisons(rows, exclude_raters=set(report.flagged_raters))
        assert len(clean) < len(votes_to_comparisons(rows))
        assert [r["model"] for r in bootstrap_ci(clean, n_boot=100, seed=1).leaderboard()] == [
            "strong", "mid", "weak"
        ]

    def test_repeats_are_excluded_from_the_fit(self, small_config, tmp_path) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        items = build_pairs(store.artifacts(), prompts, seed=1, repeat_fraction=0.5)

        study_store = StudyStore(tmp_path / "study.db")
        study_id = study_store.create_study(
            run_id=run_id, config_id="c", modality="image", items=items
        )
        truth = {m.id: 0.0 for m in small_config.models}
        simulate_votes(study_store, study_id, truth,
                       raters=[SyntheticRater("h1", "honest")], seed=1)

        rows = study_store.vote_rows(study_id)
        assert len(votes_to_comparisons(rows, include_repeats=True)) > len(
            votes_to_comparisons(rows)
        )

    def test_one_vote_per_rater_per_pair(self, small_config, tmp_path) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        items = build_pairs(store.artifacts(), prompts, seed=1)

        study_store = StudyStore(tmp_path / "study.db")
        study_store.create_study(
            run_id=run_id, config_id="c", modality="image", items=items
        )
        study_store.record_vote(pair_id=items[0].pair_id, rater_id="r1", choice="left")
        with pytest.raises(Exception, match="UNIQUE"):
            study_store.record_vote(pair_id=items[0].pair_id, rater_id="r1", choice="right")

    def test_next_pair_advances_and_then_exhausts(self, small_config, tmp_path) -> None:
        run_id, _ = execute_run(small_config)
        store = RunStore(small_config.output_dir, run_id)
        prompts = {p.id: p.text for p in load_prompts(small_config.prompt_set)}
        items = build_pairs(store.artifacts(), prompts, seed=1, repeat_fraction=0)

        study_store = StudyStore(tmp_path / "study.db")
        study_id = study_store.create_study(
            run_id=run_id, config_id="c", modality="image", items=items
        )

        seen = set()
        while (pair := study_store.next_pair(study_id, "r1")) is not None:
            assert pair["pair_id"] not in seen
            seen.add(pair["pair_id"])
            study_store.record_vote(pair_id=pair["pair_id"], rater_id="r1", choice="left")

        assert len(seen) == len(items)
        assert study_store.progress(study_id, "r1") == (len(items), len(items))
