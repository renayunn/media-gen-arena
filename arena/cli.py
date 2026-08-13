"""Command line interface.

    arena generate --config configs/demo_mock.yaml
    arena study    --run <run_id>
    arena serve
    arena report
    arena rate     --exclude-flagged
    arena verify   --run <run_id>
    arena demo

Every command prints what it did and where it wrote it. Nothing is silent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ConfigError, RunConfig
from .diagnostics import run_quality_report
from .generate import execute_run
from .prompts import load_prompts
from .ratings import bootstrap_ci
from .storage import RunStore, find_runs
from .study import StudyStore, build_pairs, votes_to_comparisons

DEFAULT_DB = "studies/arena.db"
DEFAULT_RUNS = "runs"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _resolve_run(runs_root: str, run_id: str | None) -> str:
    runs = find_runs(runs_root)
    if not runs:
        sys.exit(f"no runs found under {runs_root!r} — run 'arena generate' first")
    if run_id is None:
        return runs[-1]
    if run_id not in runs:
        sys.exit(f"run {run_id!r} not found. Available:\n  " + "\n  ".join(runs))
    return run_id


def _resolve_study(store: StudyStore, study_id: str | None) -> str:
    resolved = study_id or store.latest_study_id()
    if not resolved:
        sys.exit("no study found — create one with 'arena study --run <run_id>'")
    return resolved


def _print_leaderboard(table, title: str = "LEADERBOARD") -> None:
    print(f"\n{title}")
    print("-" * 78)
    print(f"{'#':<3} {'model':<24} {'elo':>7} {'95% CI':>17} {'votes':>7} {'win rate':>9}")
    print("-" * 78)
    for rank, row in enumerate(table.leaderboard(), start=1):
        if row["elo_ci_low"] is not None:
            ci = f"[{row['elo_ci_low']:.0f}, {row['elo_ci_high']:.0f}]"
        else:
            ci = "--"
        win_rate = f"{row['win_rate']:.1%}" if row["win_rate"] is not None else "--"
        print(
            f"{rank:<3} {row['model']:<24} {row['elo']:>7.1f} {ci:>17} "
            f"{row['comparisons']:>7} {win_rate:>9}"
        )
    print("-" * 78)
    if not table.connected:
        print("WARNING: the comparison graph is disconnected. Ratings across")
        print("         disconnected groups are not comparable.")
    if not table.converged:
        print("WARNING: the fit hit the iteration cap without converging.")


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_generate(args: argparse.Namespace) -> int:
    try:
        config = RunConfig.load(args.config)
    except ConfigError as exc:
        sys.exit(f"config error: {exc}")

    prompts = load_prompts(config.prompt_set)
    total = len(config.models) * len(prompts) * len(config.seeds)

    print(f"run:        {config.name}  (config_id {config.config_id})")
    print(f"models:     {', '.join(m.id for m in config.models)}")
    print(f"prompts:    {len(prompts)}   seeds: {list(config.seeds)}   cells: {total}")
    print(f"output:     {config.output_dir}\n")

    def progress(done: int, todo: int, artifact) -> None:
        mark = "ok " if artifact.ok else "ERR"
        print(f"  [{done:>4}/{todo}] {mark} {artifact.model_id:<20} {artifact.prompt_id}")
        if not artifact.ok:
            print(f"        {artifact.error}")

    run_id, manifest = execute_run(config, resume=not args.no_resume, on_progress=progress)

    print(f"\nrun_id:     {run_id}")
    print(f"succeeded:  {manifest['succeeded']}   failed: {manifest['failed']}")
    for model_id, tally in sorted(manifest["per_model"].items()):
        print(f"  {model_id:<24} ok={tally['ok']:<5} error={tally['error']}")
    print(f"manifest:   {Path(config.output_dir) / run_id / 'manifest.json'}")
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    run_id = _resolve_run(args.runs, args.run)
    store = RunStore(args.runs, run_id)
    manifest = store.read_manifest()
    prompts = {p.id: p.text for p in load_prompts(manifest["prompt_set"])}

    items = build_pairs(
        store.artifacts(),
        prompts,
        seed=args.seed,
        max_pairs_per_prompt=args.max_pairs_per_prompt,
        repeat_fraction=args.repeat_fraction,
    )

    study_store = StudyStore(args.db)
    study_id = study_store.create_study(
        run_id=run_id,
        config_id=manifest["config_id"],
        modality=manifest["modality"],
        items=items,
        params={
            "seed": args.seed,
            "max_pairs_per_prompt": args.max_pairs_per_prompt,
            "repeat_fraction": args.repeat_fraction,
        },
    )

    n_main = sum(1 for i in items if i.kind == "main")
    n_repeat = sum(1 for i in items if i.kind == "repeat")
    print(f"study_id:   {study_id}")
    print(f"run:        {run_id}")
    print(f"pairs:      {n_main} comparisons + {n_repeat} repeat checks = {len(items)}")
    print(f"database:   {args.db}")
    print("\nnext: arena serve")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn  # noqa: PLC0415 - only needed for this command

    from .web.app import create_app  # noqa: PLC0415

    store = StudyStore(args.db)
    study_id = _resolve_study(store, None)
    print(f"study:      {study_id}  ({store.pair_count(study_id)} pairs)")
    print(f"serving:    http://{args.host}:{args.port}")
    print("Open that URL to be assigned a rater id, or share")
    print(f"  http://{args.host}:{args.port}/vote?rater_id=<name>  for a named rater.\n")
    uvicorn.run(create_app(args.db, args.runs), host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    store = StudyStore(args.db)
    study_id = _resolve_study(store, args.study)
    rows = store.vote_rows(study_id)
    if not rows:
        sys.exit(f"study {study_id} has no votes yet — run 'arena serve' and collect some")

    report = run_quality_report(rows)

    print(f"study:      {study_id}")
    print(f"votes:      {len(rows)}")

    pos = report.position_bias
    verdict = "SIGNIFICANT" if pos["significant"] else "ok"
    print(f"\nposition bias    left {pos['left_win_rate']:.1%} of {pos['n_decisive_votes']} "
          f"decisive votes, p={pos['p_value']:.4f}  [{verdict}]")

    cons = report.rater_consistency
    if cons["n_repeat_judgements"]:
        print(f"repeat agreement {cons['overall_consistency']:.1%} across "
              f"{cons['n_repeat_judgements']} repeat items")
    else:
        print("repeat agreement no repeat items judged yet")

    cov = report.coverage
    print(f"coverage         {cov['prompts_covered']} prompts; thin models: "
          f"{cov['models_with_thin_data'] or 'none'}")

    if report.flagged_raters:
        print(f"\nflagged raters ({len(report.flagged_raters)}):")
        for rater in report.flagged_raters:
            reasons = []
            detail = cons["per_rater"].get(rater)
            if detail and detail["flagged"]:
                reasons.append(f"consistency {detail['consistency']:.0%}")
            speed = report.speed_flags["per_rater"].get(rater)
            if speed and speed["flagged"]:
                reasons.append(f"median {speed['median_latency_ms']}ms")
            print(f"  {rater:<16} {', '.join(reasons)}")
        print("\nexclude them from ratings with: arena rate --exclude-flagged")
    else:
        print("\nno raters flagged")

    if args.out:
        Path(args.out).write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        print(f"\nwrote {args.out}")
    return 0


def cmd_rate(args: argparse.Namespace) -> int:
    store = StudyStore(args.db)
    study_id = _resolve_study(store, args.study)
    rows = store.vote_rows(study_id)
    if not rows:
        sys.exit(f"study {study_id} has no votes yet")

    report = run_quality_report(rows)
    excluded = set(report.flagged_raters) if args.exclude_flagged else set()
    if excluded:
        print(f"excluding {len(excluded)} flagged rater(s): {', '.join(sorted(excluded))}")

    comparisons = votes_to_comparisons(rows, exclude_raters=excluded)
    if not comparisons:
        sys.exit("no usable comparisons remain after exclusions")

    print(f"fitting Bradley-Terry on {len(comparisons)} comparisons "
          f"({args.bootstrap} bootstrap replicates)...")
    table = bootstrap_ci(comparisons, n_boot=args.bootstrap, seed=args.seed)
    _print_leaderboard(table)

    payload = {
        "study_id": study_id,
        "n_comparisons": len(comparisons),
        "excluded_raters": sorted(excluded),
        "converged": table.converged,
        "connected": table.connected,
        "ci_level": table.ci_level,
        "bootstrap_replicates": args.bootstrap,
        "leaderboard": table.leaderboard(),
        "quality": report.to_dict(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\nwrote {args.out}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    run_id = _resolve_run(args.runs, args.run)
    store = RunStore(args.runs, run_id)
    manifest = store.read_manifest()
    corrupt = store.verify_media()

    artifacts = list(store.artifacts())
    ok = [a for a in artifacts if a.ok]
    print(f"run:        {run_id}")
    print(f"config_id:  {manifest['config_id']}")
    print(f"artifacts:  {len(ok)} ok, {len(artifacts) - len(ok)} failed")
    print(f"media:      {len(list(store.media_dir.glob('*')))} files")

    if corrupt:
        print(f"\nFAILED: {len(corrupt)} file(s) do not match their content hash:")
        for name in corrupt:
            print(f"  {name}")
        return 1
    print("\nall media files match their content hashes")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Full offline pipeline against the mock provider — no API key needed."""
    from .simulate import simulate_votes  # noqa: PLC0415

    config_path = args.config or str(Path(__file__).parent.parent / "configs" / "demo_mock.yaml")
    config = RunConfig.load(config_path)

    print("=" * 78)
    print("STEP 1 — generate")
    print("=" * 78)
    run_id, manifest = execute_run(config)
    print(f"run_id {run_id}: {manifest['succeeded']} ok, {manifest['failed']} failed")

    print("\n" + "=" * 78)
    print("STEP 2 — build blind comparison study")
    print("=" * 78)
    store = RunStore(config.output_dir, run_id)
    prompts = {p.id: p.text for p in load_prompts(config.prompt_set)}
    items = build_pairs(store.artifacts(), prompts, seed=1, repeat_fraction=0.25)
    study_store = StudyStore(args.db)
    study_id = study_store.create_study(
        run_id=run_id, config_id=config.config_id, modality=config.modality, items=items
    )
    n_repeat = sum(1 for i in items if i.kind == "repeat")
    print(f"study {study_id}: {len(items) - n_repeat} comparisons + {n_repeat} repeat checks")

    print("\n" + "=" * 78)
    print("STEP 3 — collect votes from a synthetic rater panel")
    print("=" * 78)
    qualities = {m.id: float(m.params.get("quality", 0.0)) for m in config.models}
    print("true qualities (hidden from the rating fit):")
    for model_id, q in sorted(qualities.items(), key=lambda kv: -kv[1]):
        print(f"  {model_id:<24} {q:+.2f}")
    n_votes = simulate_votes(study_store, study_id, qualities, seed=7)
    print(f"\ncollected {n_votes} votes from 14 raters (12 honest, 1 lazy, 1 positional)")

    print("\n" + "=" * 78)
    print("STEP 4 — quality control")
    print("=" * 78)
    rows = study_store.vote_rows(study_id)
    report = run_quality_report(rows)
    print(f"position bias:     left wins {report.position_bias['left_win_rate']:.1%} "
          f"(p={report.position_bias['p_value']:.4f})")
    print(f"repeat agreement:  {report.rater_consistency['overall_consistency']:.1%}")
    print(f"flagged raters:    {report.flagged_raters or 'none'}")

    print("\n" + "=" * 78)
    print("STEP 5 — ratings")
    print("=" * 78)
    all_comparisons = votes_to_comparisons(rows)
    clean_comparisons = votes_to_comparisons(rows, exclude_raters=set(report.flagged_raters))

    table_all = bootstrap_ci(all_comparisons, n_boot=300, seed=3)
    _print_leaderboard(table_all, "ALL RATERS INCLUDED")

    table_clean = bootstrap_ci(clean_comparisons, n_boot=300, seed=3)
    _print_leaderboard(table_clean, "FLAGGED RATERS EXCLUDED")

    print("\nrecovery check (excluding flagged raters):")
    print(f"{'model':<24} {'true':>8} {'fitted':>8} {'in 95% CI':>11}")
    print("-" * 55)
    mean_q = sum(qualities.values()) / len(qualities)
    inside = 0
    for model_id, q in sorted(qualities.items(), key=lambda kv: -kv[1]):
        true_centered = q - mean_q
        fitted = table_clean.log_strength[model_id]
        lo, hi = table_clean.ci.get(model_id, (float("-inf"), float("inf")))
        from .ratings import ELO_BASE, ELO_SCALE  # noqa: PLC0415

        true_elo = ELO_BASE + ELO_SCALE * true_centered
        hit = lo <= true_elo <= hi
        inside += int(hit)
        print(f"{model_id:<24} {true_centered:>+8.2f} {fitted:>+8.2f} {'yes' if hit else 'NO':>11}")
    print(f"\n{inside}/{len(qualities)} true strengths fell inside their 95% interval")
    print(f"\ndatabase: {args.db}")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arena",
        description="Media generation preference benchmarking: generate, vote, rate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="run a prompt set across models")
    p.add_argument("--config", required=True, help="path to a run config YAML")
    p.add_argument("--no-resume", action="store_true", help="regenerate cells that already exist")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("study", help="build a blind comparison study from a run")
    p.add_argument("--run", help="run id (default: most recent)")
    p.add_argument("--runs", default=DEFAULT_RUNS, help="runs directory")
    p.add_argument("--db", default=DEFAULT_DB, help="study database path")
    p.add_argument("--seed", type=int, default=0, help="seed for pairing and position assignment")
    p.add_argument("--max-pairs-per-prompt", type=int, default=None)
    p.add_argument("--repeat-fraction", type=float, default=0.1,
                   help="fraction of pairs re-shown swapped as consistency checks")
    p.set_defaults(func=cmd_study)

    p = sub.add_parser("serve", help="serve the blind voting interface")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("report", help="data-quality report for a study")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--study", default=None)
    p.add_argument("--out", default=None, help="also write the report as JSON")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("rate", help="fit Bradley-Terry ratings and write results")
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--study", default=None)
    p.add_argument("--out", default="results/leaderboard.json")
    p.add_argument("--bootstrap", type=int, default=1000, help="bootstrap replicates")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude-flagged", action="store_true",
                   help="drop raters flagged by the quality report")
    p.set_defaults(func=cmd_rate)

    p = sub.add_parser("verify", help="rehash stored media to detect corruption")
    p.add_argument("--run", help="run id (default: most recent)")
    p.add_argument("--runs", default=DEFAULT_RUNS)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("demo", help="run the whole pipeline offline with the mock provider")
    p.add_argument("--config", default=None)
    p.add_argument("--db", default="studies/demo.db")
    p.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
