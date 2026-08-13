# Media Generation Preference Arena

An end-to-end benchmarking pipeline for image and video generation models:
standardized prompt execution across providers, blind pairwise human preference
collection, and Bradley–Terry ratings with bootstrap confidence intervals.

The design goal is that a benchmark round can be re-run three weeks later and
you can prove the two rounds are comparable — same prompts, same seeds, same
config fingerprint, same analysis, with every provider failure recorded rather
than quietly dropped.

```
prompt set ──▶ generate ──▶ content-addressed store ──▶ blind pairwise study
                                                              │
                            leaderboard ◀── Bradley–Terry ◀── votes + QC
```

---

## Quickstart

Requires **Python 3.10+**. Takes about a minute. **No API key and no network
access are needed** — the demo uses a built-in offline provider.

```bash
git clone https://github.com/YOUR-USERNAME/media-gen-arena.git
cd media-gen-arena
pip install -e ".[all]"
arena demo
```

That runs the whole pipeline: generates images, builds a blind study, votes on
it with a synthetic rater panel, runs quality control, and fits ratings.

If `pip install -e ".[all]"` fails because you are on a system-managed Python,
use a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[all]"
arena demo
```

### What the demo prints

```
STEP 1 — generate
run_id 20260813T150759Z__demo-mock__6060fca998e1: 61 ok, 3 failed

STEP 2 — build blind comparison study
study 37ddfd5ad13e: 87 comparisons + 22 repeat checks

STEP 3 — collect votes from a synthetic rater panel
true qualities (hidden from the rating fit):
  mock-strong              +1.20
  mock-good                +0.45
  mock-mid                 +0.00
  mock-weak                -0.85
collected 1526 votes from 14 raters (12 honest, 1 lazy, 1 positional)

STEP 4 — quality control
position bias:     left wins 54.2% (p=0.0011)
repeat agreement:  59.7%
flagged raters:    ['lazy-01', 'pos-01']

STEP 5 — ratings

FLAGGED RATERS EXCLUDED
------------------------------------------------------------------------------
#   model                        elo            95% CI   votes  win rate
------------------------------------------------------------------------------
1   mock-strong               1676.8      [1652, 1708]     540     77.6%
2   mock-good                 1550.7      [1528, 1574]     540     57.2%
3   mock-mid                  1447.4      [1418, 1472]     540     39.4%
4   mock-weak                 1325.1      [1296, 1353]     468     22.0%
------------------------------------------------------------------------------

recovery check (excluding flagged raters):
model                        true   fitted   in 95% CI
mock-strong                 +1.00    +1.02         yes
mock-good                   +0.25    +0.29         yes
mock-mid                    -0.20    -0.30         yes
mock-weak                   -1.05    -1.01         yes

4/4 true strengths fell inside their 95% interval
```

The last block is the point. The mock models carry hidden quality values, the
synthetic panel votes according to them, and the rating code — which never sees
them — recovers them. A rating pipeline you cannot check against a known answer
is a pipeline you are trusting on faith.

The demo also plants two bad raters: one who clicks in 150ms and one who mostly
picks whichever side is on the left. Both get caught, and excluding them visibly
pulls the estimates toward the truth.

---

## Installing

| What you want | Command |
|---|---|
| Everything (recommended) | `pip install -e ".[all]"` |
| Offline demo and analysis only | `pip install -e .` |
| Add the voting web interface | `pip install -e ".[web]"` |
| Add real generation via Replicate | `pip install -e ".[replicate]"` |
| Add the test suite | `pip install -e ".[dev]"` |

The core package depends only on `numpy` and `pyyaml`. FastAPI and the Replicate
SDK are optional and imported lazily, so the analysis path runs anywhere.

---

## Running against real models

Generation costs money. Read this section before starting a run.

**1. Get a Replicate API token** at <https://replicate.com/account/api-tokens>.

```bash
cp .env.example .env
# edit .env and paste your token
set -a; source .env; set +a
```

**2. Start small.** Edit `configs/image_replicate.yaml` down to two models and a
handful of prompts for the first run, confirm the outputs look right, then scale
up. A 16-prompt, 2-seed, 3-model image run is 96 generations. The same shape in
video is 96 clips, which is slow and materially expensive.

**3. Run the pipeline.**

```bash
arena generate --config configs/image_replicate.yaml   # execute prompts
arena verify                                           # rehash stored media
arena study                                            # build blind pairs
arena serve                                            # collect votes at :8000
arena report                                           # data-quality checks
arena rate --exclude-flagged                            # fitted leaderboard
```

Each command defaults to the most recent run or study, so the sequence above
works as written. Every command prints what it did and where it wrote it.

**Interrupted runs resume.** Re-running `arena generate` with the same config
skips cells that already succeeded, so a rate-limit failure halfway through does
not cost you the whole run.

### Collecting votes from other people

`arena serve` binds to localhost by default. To let a panel vote, expose it and
give each person their own rater id — the id is what ties their repeat-item
consistency together:

```bash
arena serve --host 0.0.0.0 --port 8000
# then send each rater:  http://<your-host>:8000/vote?rater_id=alex
```

The interface shows the prompt and two outputs side by side. It never receives
model names, only opaque pair ids and media paths, so a rater cannot learn which
system produced which output even by reading the page source.

---

## How results are computed

### Bradley–Terry

Each model gets a latent strength `p_i`, with `P(i beats j) = p_i / (p_i + p_j)`.
Fitting is by the minorization-maximization iteration of Hunter (2004): monotone,
no step size, no gradient. Ratings are reported as log-strengths and on an
Elo-style scale where a 400-point gap means 10:1 odds.

`tests/test_ratings.py` checks the fit against the closed-form solution for the
two-model case, where the MLE is exactly `log(wins_a / wins_b)`.

### Ties

Half a win to each side — the standard arena convention, and exact under the MM
update, which accepts fractional wins.

### The prior

The unregularized MLE is finite only if the comparison graph is connected and no
model is undefeated or winless. A model that wins every comparison has infinite
strength, which is not a useful number to publish. A small symmetric prior
(`prior_weight`, default 1.0 virtual comparisons against an average opponent)
keeps every estimate finite and shrinks thinly-observed models toward the middle,
which is the honest place for them to sit. Set `prior_weight=0` for the raw MLE.

Disconnected comparison graphs are detected and reported: ratings across
disconnected groups are not comparable, and the leaderboard says so.

### Confidence intervals

Percentile bootstrap: resample comparisons with replacement, refit, take
quantiles. Verified two ways in the test suite — the bootstrap standard error
matches the Monte Carlo standard error, and the intervals achieve close to their
nominal 95% coverage across repeated simulated studies.

---

## Quality control

Preference studies fail in a small number of predictable ways. Each is checked
before results are published, and every check writes into the results JSON so
rounds can be diffed against each other.

**Position bias.** Exact two-sided binomial test on left-versus-right win rate
across the study. A significant result does not invalidate the round on its own;
it means the interface or the randomization needs a look first.

**Rater consistency.** A configurable fraction of pairs are shown to the same
rater a second time with the sides swapped. A rater responding to content should
reverse their answer; one responding to position will not.

The comparison is **panel-relative, not a fixed threshold** — and this matters
more than it sounds. How consistent a careful rater *can* be is capped by how
different the two outputs actually are. On a near-tie, even a perfect rater is a
coin flip:

| true quality gap | best achievable consistency |
|---|---|
| 0.5 | 52% |
| 1.0 | 59% |
| 2.0 | 74% |
| random clicker | 50% |
| position-follower | 0% |

A fixed 60% cutoff would therefore flag honest raters for the crime of drawing
hard pairs. Instead each rater is tested against the panel median with a
one-sided binomial test, plus a separate test against chance.

**Response speed.** Median latency per rater, flagged below a threshold that is
tunable per study — video needs a far higher bar than images.

**Coverage.** Per-model comparison counts, so a model with too little data to
rank is named rather than silently ranked anyway.

Flagged raters are reported but never dropped automatically. `arena rate`
includes everyone unless you pass `--exclude-flagged`, and the results JSON
records exactly who was excluded.

---

## Reproducibility

**Config fingerprinting.** Every run config is hashed into a 12-character
`config_id` recorded on every artifact and in the manifest. Two runs sharing a
`config_id` were produced by identical settings. Cosmetic fields — run name,
description, concurrency, output directory — are excluded from the hash, so
renaming a run does not invalidate a benchmark.

**Content addressing.** Media is stored as `media/<sha256>.<ext>`. Identical
outputs deduplicate, and `arena verify` rehashes every file to detect truncated
downloads or corruption.

**Failures are data.** A model that refuses 20% of prompts is a finding, not a
gap. Failed attempts are written to `artifacts.jsonl` with the provider's error,
and the manifest carries per-model success and failure counts.

**Seeds are declared, not drawn.** Seeds come from the config. Where a hosted
model ignores seeds, set `supports_seed: false` so the harness does not send one
and does not claim reproducibility it does not have.

---

## Commands

| Command | What it does |
|---|---|
| `arena generate --config <path>` | Run a prompt set across all models in a config |
| `arena study` | Build a blind comparison study from a run |
| `arena serve` | Serve the voting interface |
| `arena report` | Data-quality report for a study |
| `arena rate` | Fit ratings and write `results/leaderboard.json` |
| `arena verify` | Rehash stored media against their content hashes |
| `arena demo` | The whole pipeline offline, no API key |

`arena <command> --help` for options.

---

## Layout

```
arena/
  config.py         run configs: validation and fingerprinting
  prompts.py        prompt-set loading
  providers/        mock (offline) and Replicate backends
  generate.py       run executor: grid, retries, resume, manifest
  storage.py        content-addressed media + artifact records
  study.py          blind pair construction and the SQLite vote store
  ratings.py        Bradley–Terry MM fit + bootstrap intervals
  diagnostics.py    position bias, rater consistency, speed, coverage
  simulate.py       synthetic rater panel for validating the analysis
  web/              FastAPI blind voting interface
  cli.py            command line entry points
configs/            example run configs (mock, image, video)
prompts/            standard_v1.jsonl — 16 prompts across 12 categories
tests/              92 tests
```

---

## Tests

```bash
pytest
```

92 tests covering the rating math against closed-form and simulated ground truth,
interval calibration, config fingerprint stability, storage integrity and
corruption detection, pair construction, each quality-control check, and the full
generate-to-leaderboard pipeline.

```bash
ruff check arena tests
```

---

## Deliberate limitations

- **Ties are half-wins**, not a separate Davidson tie parameter. Simpler, matches
  common arena practice, and the tie rate is reported so the assumption is visible.
- **One artifact per model per prompt** enters the pairing, even when a config
  declares several seeds. Otherwise a single prompt floods the comparison queue.
  Multiple seeds are still generated and stored — they just are not all shown.
- **No adaptive pair selection.** Pairs are sampled uniformly rather than routed
  toward uncertain matchups. Adaptive sampling is more efficient and harder to
  reason about; uniform sampling is the right default for a public benchmark.
- **No rater-ability model.** Consistency is measured and used to flag, not to
  weight votes. Down-weighting raters by inferred ability would make the ratings
  depend on a second fitted model that is itself hard to validate.
- **SQLite**, which is right for a study run by one team and wrong for thousands
  of concurrent raters.

## License

MIT
