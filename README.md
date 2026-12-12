# HVAC Generalization Lab

Transferable HVAC control policies for the
[NeurIPS 2026 Smart Buildings competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/).
Lower competition scores are better.

## Paper

**[Beyond Static Cooling Equivalence: Comfort-Aware Airflow Allocation for
Building Control](https://openreview.net/forum?id=ZbhwlwqANr)**

Nhat Trinh Ngoc Minh · [ORCID](https://orcid.org/0009-0006-9477-9642)

Publicly available on OpenReview since 1 December 2026, associated with the
Smart Buildings Challenge (SB26). The study examines airflow allocation,
controller memory and morning comfort regressions on the Round One simulator.
See the OpenReview record for the manuscript and citation metadata.

This repository publishes source code, tests and execution tools. Research
notes, paper files, experiment plans/results and generated submission notebooks
are maintained locally and are excluded from new commits. Earlier Git history
has not been rewritten.

## Source layout

- `smart_buildings/`: supplied simulator and baseline policy sources.
- `hvaclab/policies/`: control policies and experimental extensions.
- `hvaclab/registry.py`: baseline and named policy variants.
- `hvaclab/runner.py`, `hvaclab/sweep.py`: rollout and scoring tools.
- `hvaclab/coverage.py`: checkpointed independent rollout workers.
- `hvaclab/submission/`: standalone policy/notebook assembly and action parity checks.
- `hvaclab/supervisor.py`: background supervision and checkpoint recovery.
- `hvaclab/pipeline_entry.py`, `hvaclab/pipeline_queue.py`: isolated candidate
  registration and sequential experiment scheduling.
- `reports/scripts/`: Python and PowerShell execution helpers (source only).
- `tests/`: controller, packaging, scheduler and supervisor checks.

## Environment and checks

### Round Two research tools

The source tree also includes research controllers, diagnostic scripts and
packaging helpers under `reports/scripts/`. Earlier variants are retained for
comparison; their presence does not mean they passed evaluation or were submitted.

- `elreyleon_guards.py`: adaptive discomfort pricing and deferred occupancy
  release around an independently obtained public controller.
- `elreyleon_adaptive_readiness.py`: experimental per-room morning feedback.
- `run_round2_two_track.py`: separate M1/R2 attribution, public-controller
  comparisons and a generated cold-climate cohort.
- `launch_round2_two_track.py`: Windows single-instance launcher with one worker
  and a 1.5 GiB available-memory gate.
- `lock_round2_two_track_inputs.py`: checks pinned simulator and scenario inputs
  before queued jobs start.
- `public_notebook_adapters_20261212.py`: an inference-only adapter for a pinned
  public notebook. The Avik adapter evaluates the competition-rerun branch with
  an empty residual actor state, not an interactively trained neural model.

These schedulers require local frozen protocols, notebook snapshots and matched
reference results. Those files are not included in this source-only release.
The adapters do not distribute the downloaded notebooks or grant their licenses.
Obtain upstream materials separately and retain their attribution and terms.
Do not edit a source or input file while an evaluation that pins its hash is active.

Lightweight controller tests using synthetic fixtures can be run separately:

```powershell
python -m unittest discover -s reports/scripts -p "test_round2_state_machine*.py" -q
```

Some other research tests need local experiment fixtures and are not standalone.

### Project environment

Use the project Python environment with the dependencies declared in
`environment.yml` and `pyproject.toml`. Run from the repository root:

```powershell
python -m unittest discover -s tests -q
python -m hvaclab.sweep --help
python -m hvaclab.submission.experimental --help
```

Simulator rollouts require locally available scenario configurations and data.
Research schedulers additionally require their local frozen plans and matched
reference results; these inputs are intentionally not distributed in the current
source-only tree. Do not treat the absence of local research files as a controller
failure. The source and unit tests can be reviewed independently of those runs.

## Submissions

Standalone notebooks are generated locally under `experiments/submission/`.
Verify action parity before uploading a notebook. A local score improvement
is exploratory evidence and does not establish an organizer score improvement.
The separate local test split is not used for the recent tuning studies.

Keep immutable completed measurement records locally. Preserve earlier paper
data when appending new findings. Never add credentials or private datasets.

## License

Apache-2.0; see `LICENSE` and `NOTICE`. Competition materials belong to their
respective owners. This repository is an independent entry.
