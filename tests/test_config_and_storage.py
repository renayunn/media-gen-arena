"""Tests for config fingerprinting, prompt loading, and artifact storage."""

from __future__ import annotations

import json

import pytest
import yaml

from arena.config import ConfigError, ModelSpec, RunConfig
from arena.prompts import PromptSetError, load_prompts
from arena.storage import Artifact, RunStore, find_runs


def base_config(**overrides) -> dict:
    cfg = {
        "name": "test",
        "prompt_set": "prompts/standard_v1.jsonl",
        "models": [
            {"id": "a", "provider": "mock", "model": "mock/a", "modality": "image"},
            {"id": "b", "provider": "mock", "model": "mock/b", "modality": "image"},
        ],
        "seeds": [0, 1],
    }
    cfg.update(overrides)
    return cfg


class TestConfigFingerprint:
    def test_identical_configs_share_an_id(self) -> None:
        assert RunConfig.from_dict(base_config()).config_id == (
            RunConfig.from_dict(base_config()).config_id
        )

    def test_changing_a_seed_changes_the_id(self) -> None:
        a = RunConfig.from_dict(base_config(seeds=[0, 1]))
        b = RunConfig.from_dict(base_config(seeds=[0, 2]))
        assert a.config_id != b.config_id

    def test_changing_a_model_param_changes_the_id(self) -> None:
        changed = base_config()
        changed["models"][0]["params"] = {"steps": 8}
        assert RunConfig.from_dict(base_config()).config_id != (
            RunConfig.from_dict(changed).config_id
        )

    def test_cosmetic_fields_do_not_change_the_id(self) -> None:
        """Renaming a run or changing concurrency must not invalidate a benchmark."""
        original = RunConfig.from_dict(base_config())
        cosmetic = RunConfig.from_dict(
            base_config(name="renamed", description="notes", concurrency=32, output_dir="other")
        )
        assert original.config_id == cosmetic.config_id

    def test_model_order_does_change_the_id(self) -> None:
        # Order is part of the declared config; treating it as semantic is the
        # conservative choice — a false mismatch is safer than a false match.
        flipped = base_config()
        flipped["models"] = list(reversed(flipped["models"]))
        assert RunConfig.from_dict(base_config()).config_id != (
            RunConfig.from_dict(flipped).config_id
        )

    def test_id_is_stable_across_processes(self) -> None:
        """Guards against hashing anything with per-process randomness."""
        cfg = RunConfig.from_dict(base_config())
        payload = json.dumps(cfg.semantic_dict(), sort_keys=True)
        assert "object at 0x" not in payload


class TestConfigValidation:
    def test_missing_required_field(self) -> None:
        cfg = base_config()
        del cfg["prompt_set"]
        with pytest.raises(ConfigError, match="prompt_set"):
            RunConfig.from_dict(cfg)

    def test_duplicate_model_ids(self) -> None:
        cfg = base_config()
        cfg["models"][1]["id"] = "a"
        with pytest.raises(ConfigError, match="duplicate model id"):
            RunConfig.from_dict(cfg)

    def test_mixed_modalities_rejected(self) -> None:
        cfg = base_config()
        cfg["models"][1]["modality"] = "video"
        with pytest.raises(ConfigError, match="share one modality"):
            RunConfig.from_dict(cfg)

    def test_bad_modality_rejected(self) -> None:
        with pytest.raises(ConfigError, match="modality must be"):
            ModelSpec(id="x", provider="mock", model="m", modality="audio")

    def test_empty_model_list_rejected(self) -> None:
        with pytest.raises(ConfigError, match="non-empty list"):
            RunConfig.from_dict(base_config(models=[]))

    def test_missing_file_gives_a_clear_error(self, tmp_path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            RunConfig.load(tmp_path / "nope.yaml")

    def test_roundtrip_through_yaml(self, tmp_path) -> None:
        path = tmp_path / "c.yaml"
        path.write_text(yaml.safe_dump(base_config()))
        assert RunConfig.load(path).config_id == RunConfig.from_dict(base_config()).config_id

    def test_shipped_configs_are_valid(self) -> None:
        """The example configs in the repo must actually load."""
        for name in ("demo_mock", "image_replicate", "video_replicate"):
            cfg = RunConfig.load(f"configs/{name}.yaml")
            assert cfg.models and cfg.config_id


class TestPromptSet:
    def test_loads_the_shipped_set(self) -> None:
        prompts = load_prompts("prompts/standard_v1.jsonl")
        assert len(prompts) == 16
        assert len({p.id for p in prompts}) == len(prompts)

    def test_duplicate_ids_rejected(self, tmp_path) -> None:
        p = tmp_path / "p.jsonl"
        p.write_text('{"id": "x", "text": "a"}\n{"id": "x", "text": "b"}\n')
        with pytest.raises(PromptSetError, match="duplicate prompt id"):
            load_prompts(p)

    def test_missing_key_rejected(self, tmp_path) -> None:
        p = tmp_path / "p.jsonl"
        p.write_text('{"id": "x"}\n')
        with pytest.raises(PromptSetError, match="missing required key"):
            load_prompts(p)

    def test_malformed_json_reports_line_number(self, tmp_path) -> None:
        p = tmp_path / "p.jsonl"
        p.write_text('{"id": "x", "text": "ok"}\nnot json\n')
        with pytest.raises(PromptSetError, match=":2:"):
            load_prompts(p)

    def test_blank_lines_and_comments_ignored(self, tmp_path) -> None:
        p = tmp_path / "p.jsonl"
        p.write_text('# header\n\n{"id": "x", "text": "ok"}\n\n')
        assert len(load_prompts(p)) == 1

    def test_empty_set_rejected(self, tmp_path) -> None:
        p = tmp_path / "p.jsonl"
        p.write_text("\n\n")
        with pytest.raises(PromptSetError, match="empty"):
            load_prompts(p)


class TestStorage:
    def test_content_addressing_is_idempotent(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        first_hash, first_path, size = store.put_media(b"abc", "png")
        second_hash, second_path, _ = store.put_media(b"abc", "png")
        assert first_hash == second_hash
        assert first_path == second_path
        assert size == 3
        assert len(list(store.media_dir.glob("*.png"))) == 1

    def test_different_bytes_get_different_paths(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        a, _, _ = store.put_media(b"abc", "png")
        b, _, _ = store.put_media(b"xyz", "png")
        assert a != b

    def test_empty_artifact_refused(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        with pytest.raises(ValueError, match="empty artifact"):
            store.put_media(b"", "png")

    def test_verify_detects_corruption(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        _, path, _ = store.put_media(b"abc", "png")
        assert store.verify_media() == []
        path.write_bytes(b"tampered")
        assert store.verify_media() == [path.name]

    def test_artifacts_roundtrip_including_failures(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        ok = Artifact(
            run_id="run1", config_id="c", model_id="m", prompt_id="p", seed=0,
            modality="image", status="ok", sha256="deadbeef", bytes=3,
        )
        bad = Artifact(
            run_id="run1", config_id="c", model_id="m", prompt_id="q", seed=0,
            modality="image", status="error", error="refused",
        )
        store.append_artifact(ok)
        store.append_artifact(bad)

        loaded = list(store.artifacts())
        assert len(loaded) == 2
        assert sum(1 for a in loaded if a.ok) == 1
        assert loaded[1].error == "refused"

    def test_completed_keys_excludes_failures(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        store.append_artifact(Artifact(
            run_id="r", config_id="c", model_id="m", prompt_id="p", seed=0,
            modality="image", status="ok",
        ))
        store.append_artifact(Artifact(
            run_id="r", config_id="c", model_id="m", prompt_id="q", seed=0,
            modality="image", status="error", error="x",
        ))
        assert store.completed_keys() == {"m|p|0"}

    def test_paths_are_stored_relative_to_the_run(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        _, path, _ = store.put_media(b"abc", "png")
        store.append_artifact(Artifact(
            run_id="run1", config_id="c", model_id="m", prompt_id="p", seed=0,
            modality="image", status="ok", path=str(path),
        ))
        stored = next(store.artifacts()).path
        assert stored is not None and not stored.startswith("/")
        assert stored.startswith("media/")

    def test_manifest_roundtrip(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        store.write_manifest({"run_id": "run1", "succeeded": 4})
        assert store.read_manifest()["succeeded"] == 4

    def test_missing_manifest_is_explicit(self, tmp_path) -> None:
        store = RunStore(tmp_path, "run1")
        with pytest.raises(FileNotFoundError, match="interrupted"):
            store.read_manifest()

    def test_find_runs_ignores_directories_without_artifacts(self, tmp_path) -> None:
        (tmp_path / "empty").mkdir()
        store = RunStore(tmp_path, "real")
        store.append_artifact(Artifact(
            run_id="real", config_id="c", model_id="m", prompt_id="p", seed=0,
            modality="image", status="ok",
        ))
        assert find_runs(tmp_path) == ["real"]
