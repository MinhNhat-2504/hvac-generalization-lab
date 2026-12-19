# Released Too Soon: code and records

This folder holds the manuscript *Released Too Soon: Auditing Occupancy Inference When a Tuned HVAC Controller Meets New Buildings*
(Smart Buildings Challenge, Final Paper Awards), together with an index of the scripts and evaluation records behind it.
The exact list of released files is in [`code_release_manifest.json`](code_release_manifest.json).

## What is here

| Path | Content |
|---|---|
| `reports/paper_round2_release_audit/` | `main.tex`, generated macro files (`*_macros.tex`, `*_evidence.json`), `figures/` (PDF, PNG and the CSV behind each figure), `main.pdf` |
| `reports/scripts/` | The 45 scripts the paper depends on (listed in the manifest), including the modules they import |
| `experiments/round2/<evaluation>/` | Locked protocols and plans (with SHA-256 hashes of every input, written before the first rollout), per-episode receipts, and reviews |

Per-step CSV traces (about 400 MB), generated scenario folders (40 to 150 MB each), logs and runtime stubs are not included.
Each plan records the SHA-256 of every scenario `config.gin`, so regenerated scenarios can be checked against it.

## Third-party material (not included)

Our scripts load these public Kaggle notebooks at run time. Download them yourself; each plan records the SHA-256 of the copy we used.

- elreyleon, *alifeofavibecoder* (main audited controller): https://www.kaggle.com/code/elreyleon/alifeofavibecoder
- vietnguyen1004, *Smart Buildings: cpu_b + occupancy, explained* (second controller; builds on danielwuu, *cpu-b-conditional-hotwater-20261022*): https://www.kaggle.com/code/vietnguyen1004/smart-buildings-cpu-b-occupancy-explained
- penguin069, *Smart Buildings: Hot Loop Full Nov14* (reference): https://www.kaggle.com/code/penguin069/smart-buildings-hot-loop-full-nov14
- fhjzwh, *OptSplitV4* (third controller of the audit; Apache-2.0): https://www.kaggle.com/code/fhjzwh/smart-buildings-optsplitv4-public-exact-0-00916

The simulator is the organizers' starter kit (https://github.com/smart-buildings-2026/starter-kit) at commit `1fb7560`, with the energy-balanced hot-water tank (pull request 2).

## Environment

- Simulation workers run in Linux (we used WSL2, Ubuntu) with the starter kit's Python environment. Set `HVAC_WSL_PYTHON` to that interpreter if it is not at the default path in the scripts.
- Public notebooks run offline: workers start under `unshare -rn` (no network) with `python -I`.
- Every episode is 8,640 five-minute steps with reset seed 20261202.

## Paper item to script and record

| Paper item | Script(s) | Records (`experiments/round2/`) |
|---|---|---|
| Table 1, false release of elreyleon; Figure 2 values | `run_round2_release_audit.py`, `replay_round2_elreyleon_zones.py`, `paper_release_figures.py` | `release_audit_20261208` |
| Figure 1, Denver timeline | `replay_round2_denver_timeline.py`, `paper_denver_timeline_figure.py` | `release_audit_20261208/denver_timeline` |
| Table 2, value of zone release (ON vs OFF); second controller | `run_round2_release_ablation.py` | `release_ablation_20261209`, `public_rescan_20261208`, `elreyleon_transfer_20261208`, `elreyleon_p5_20261208` |
| Table 3, locked guards (dev); Figure 2 | `elreyleon_guards.py`, `run_round2_elreyleon_guards.py`, `paper_release_figures.py` | `elreyleon_guards_20261208`, `hot_loop_transfer_20261207`, `k4_p5_20261207` |
| Table 3, P6 confirmation | `run_round2_elreyleon_p6.py` | `elreyleon_p6_20261208` |
| R2 decision diagnosis | `diag_round2_r2_decisions.py` | `r2_decisions_20261209` |
| P7 cohort, R3 | `elreyleon_guards_r3.py`, `run_round2_elreyleon_r3.py` | `elreyleon_r3_20261209` |
| Independent geometry check | `run_final_guard_check.py`, `summarize_final_guard.py` | `final_guard_20261213` |
| Building bootstrap, factorial pilot, cold geometries | `bootstrap_round2_building.py`, `run_paper_full_factorial.py`, `run_paper_followup.py`, `build_round2_followup_evidence.py` | see `followup_evidence.json` |
| Later extensions (all rejected) | `run_round2_zone_price.py`, `run_round2_pressure_refine.py`, `run_round2_joint_dispatch.py` and their `build_*`/`analyze_*` scripts | see `*_evidence.json` |
| OptSplitV4 false-release audit | `run_split_release_audit.py` | `split_release_audit_20261220`, `split_benchmark_20261219` |

Most evaluation scripts share one interface: `lock` writes the plan, `run` executes the episodes (resuming from existing receipts), and `review` recomputes the summary from receipts.
A plan refuses to run if any hashed input has changed.

## Notes

- Local scores use energy-balanced accounting and can differ from the Kaggle leaderboard.
- Records keep machine-specific paths and account names as written at run time, so their hashes stay valid.
