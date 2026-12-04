# Reproducibility

Run all commands from the repository root. Developed on Windows 11 with Python 3.13.2.

## 1. Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
`requirements.txt` pins the versions recorded from the development environment and explains the optional CUDA build of torch. A clean installation was tested (section 7).

## 2. Check the code
```powershell
python -B -m unittest discover -s tests -t . -v      # 75 tests, about 1.5-2 min on our laptop
python reproduce.py --quick                          # every pipeline step with tiny budgets, about 5 min
```
Quick-mode numbers are meaningless as results. They only show that the steps run. Choose a new `--name` if the output folder already exists.

## 3. Full rerun
```powershell
python reproduce.py --name full1                     # repeat the same command to resume
```
It runs the tests, batch1, batch2, the screening report, benchmark, robustness, comparison tables and plots, and videos. Everything goes into `reproduction/full1/`; saved results are not touched. On our laptop (i5-13420H, up to 6 processes) batch1 took about 5 h and batch2 about 3.5 h. Allow several GB of free disk. **The full rerun has not been executed as one command.** The original runs were launched as separate batch steps.

Not repeated by `reproduce.py`:

| Item | Command or source |
|---|---|
| Original first PPO run and its fall analysis | `train_ppo.py`, `analyze_falls.py` |
| Sample-efficiency table | `sample_efficiency.py --name <name>` |
| Speed benchmarks | `benchmark_speed.py` |
| One-off diagnostics in `results/analysis/` | saved outputs only |
| Two-page report | section 5 below |

## 4. Re-evaluate saved results without training
```powershell
python run_experiments.py --batch batch1 --status
python run_experiments.py --batch batch2 --status
python screening_report.py --batch batch2
python benchmark_policies.py --batches batch1 batch2 --name my_bench
python robustness.py --groups batch1:td3 batch1:sac batch2:improved_ppo batch2:shape_none batch2:shape_noflight --name my_robust
```
Each analysis needs a new name; existing outputs are never overwritten. The benchmark and robustness tools refuse a model whose SHA-256 differs from the one recorded at its test evaluation. See the README for the comparison and video commands.

## 5. Rebuild the report
```powershell
python -B report/make_figures.py
python -B report/build_report.py --out report/rebuild.pdf
```
Figures are drawn from saved CSVs in `logs/` and `results/`. The PDF is printed by an installed Microsoft Edge or Google Chrome (no extra Python package) and the script fails unless it has exactly 2 pages. `make_figures.py` overwrites only `report/figures/`. **The table values and text in `report/report.html` were entered by hand** from the saved tables listed below; they are not regenerated.

| Report part | Saved source |
|---|---|
| Original-settings table | `results/summary/batch1/` (random baseline: `results/evaluation/random_seed10000_n20/`) |
| Improvements | `results/comparison/final_corrected_20261203/before_after.md` |
| PPO, DQN, gait and shaping values | `results/benchmark/final_corrected_20261203/summary.md`, `results/comparison/final_corrected_20261203/shaping_ablation.csv` |
| Q-values | `results/analysis/improved_dqn_q/`, `results/analysis/improved2_dqn_q/`, `results/analysis/weak_algorithm_audit/` |
| Critic and screening values | `results/screening/batch2.md`, `results/analysis/improved_critics/` |
| Leg passing | `results/analysis/leg_passing/leg_passing.json` |
| Robustness and figure 2 | `results/robustness/final/summary.csv` |
| Figure 1 | `logs/*/*/seed_*/eval_curve.csv` |
| Sample efficiency and run times | `results/comparison/final_corrected_20261203/sample_efficiency.md` |

## 6. What "reproducible" means here
- **Verified:** all 105 benchmarked evaluations (2,100 episodes) replayed exactly on the same machine.
- **Verified:** with default settings, the changed code reproduced batch1 training episodes exactly in short checks (from-scratch and tabular methods, PPO, A2C, DQN, Double DQN).
- **Not reproduced:** the original PPO seed-42 run and the batch1 seed-42 run matched for 402 training episodes, then diverged. The cause is not confirmed.
- **Not tested:** another machine or a full retraining. A clean virtual environment was tested (section 7). Do not expect identical training results elsewhere.
- Resumed Stable-Baselines3 runs are not bit-for-bit identical to uninterrupted ones. No batch1 run needed resuming.
- **Code that produced the results:** `results/experiments/batch1/code_snapshot/` (16 files) and `results/experiments/batch2/code_snapshot/` (18 files) hold copies of the Python source used when each batch was planned; the SHA-256 of every file matches `code_sha256` in the batch's `plan.json`. They contain only experiment code, no configuration or private data. Later jobs added to batch2 (for example the retrained DQN and the shaping runs) used the code of that time; those per-addition snapshots are kept only on the authors' machines, but their hashes are recorded under `additions` in `batch2/plan.json`. The current root files differ from the batch1 snapshot because of later changes (new variants, shaping, gait, the QA fixes), so compare against the snapshot, not the root files, when checking how a batch1 result was produced.

## 7. Final verification
**Clean install.** A new virtual environment (separate from the development one) was filled with `pip install -r requirements.txt` (CPU torch 2.11.0+cpu). `pip check` found no conflicts. In it, `python reproduce.py --quick` finished in about 4.5 minutes: 75 of 75 tests, batch1 12/12 and batch2 17/17 tiny jobs (0 failed, 0 skipped), benchmark with 0 replay mismatches, robustness, comparison and a video. Windows 11, Python 3.13.2 only; other systems untested.

**Copy of the submitted files.** The same quick reproduction (all 75 tests and all 8 pipeline steps, 0 failed and 0 skipped jobs) was run in a copy that contains only the submitted files, and all 105 saved model hashes, including normalization files, matched.

**Fresh-clone test (reported by the team lead).** An independent test cloned this repository, created a new environment and ran `python reproduce.py --quick`; it was reported successful. We did not observe that run ourselves.

**Not tested.** Full-scale retraining as one command (many hours), other operating systems, and other hardware. The quick mode only shows that every pipeline step runs with tiny budgets; its numbers are not results.

**Fixes made (each confirmed by reading the code, and covered by a test):**
| Area | Problem | Fix |
|---|---|---|
| `gait.py` simultaneous touchdowns | Two feet landing in the same step were ordered arbitrarily (left first), so a two-footed hop looked like perfect alternation | Such landings are left out of the alternation sequence; per-foot counts still include them |
| `gait.py` full-episode rule | `is_walking` did not check episode length; only a fall was excluded | Requires the full 1000-step episode (`min_episode_steps`) |
| `model_index.load_policy` | The model hash was checked but the normalization file hash (saved at evaluation) was not | Refuses a changed or unhashed normalization file |
| `benchmark_policies.py` | A failed or skipped job simply vanished from the tables | Stops and lists planned jobs without an evaluation unless `--allow-missing` |
| `reproduce.py` skipped jobs | Only "failed" was checked, so a skipped job passed; a missing `FINISHED.txt` crashed | Needs 0 failed and 0 skipped; a missing or unreadable message is an error |
| `reproduce.py` step markers | Plain `.done` text files: any content counted, and a quick marker could be reused by a full run | JSON markers written atomically; wrong mode is refused, unreadable markers rerun the step, old text markers still accepted |
| `train.py` recovery slot | `latest.json` was trusted without checking the slot files | File hashes are saved with each recovery point and checked on resume; a mismatch stops with a message and changes nothing. Older recovery points without hashes are accepted |

New tests: `tests/test_qa.py` and additions to `tests/test_analysis.py`.

**Effect on saved results (measured).** The full benchmark was replayed into `results/benchmark/final_corrected_20261203/` (105 models, 2,100 episodes, 0 replay mismatches). Rewards, falls, speed, flight, control cost and **every walking-like verdict are identical** (shaped PPO: 60 of 60 episodes still walking-like; no unshaped policy qualifies). Only the **alternation share** changed, because simultaneous landings no longer count. Examples: shaped PPO 95.4% to 96.7%, unshaped PPO 81.1% to 79.6%, REINFORCE with baseline 94.9% to 20.4%, A2C 90.3% to 96.2%. The superseded 1 December benchmark and plots (old alternation values) are kept only on the authors' machines and are not part of this repository. Text that quotes the walking policy's alternation now says 97% (README, findings, `report/Group08_Walker2D_Report_r2.pdf`, `media/PPT/Group08_Walker2D_Presentation_r2.pptx`). A cross-check of the headline numbers (PPO 1454 to 3862, TD3 4203 with 66% airborne, shaping 4242 to 2830, flight 61% to 1.5%, speed 3.62 to 1.83 m/s, walking 100%) against the benchmark CSV found no other difference.

**Checkpoint recovery limitations.**
- No run in this project was resumed: all 114 `training_summary.json` files list zero resumes, so no result depends on recovery.
- Recovery points are written every 25,000 steps (and at each checkpoint) into two alternating folders. Work after the last recovery point is lost and retrained. Only one older point is kept.
- REINFORCE, actor-critic and tabular methods resume exactly. Stable-Baselines3 runs resume from the saved model, optimizer and replay buffer, but start a new episode with a new random seed, so they differ from an uninterrupted run. Environment random state is not restored.
- Hashes catch damaged or edited slot files, not a slot that is complete but stale. If a slot fails the check, the older slot is kept but is not used automatically (manual step in the error message).
- `train_episodes.csv` and the curve file are cut back to the recovery step; the old copies are kept as `*.before_resume_N`.
- **Residual limits of the step markers and resume state:**
  - A `reproduce.py` marker proves that its step exited normally, nothing more. It does not hash the step's outputs, the code or the arguments, so deleting or editing outputs afterwards is not noticed, and changing `--slots` or `--workers` does not rerun a step.
  - Only the mode (`--quick` or full) is compared. Old plain-text markers have no mode, so a marker from an older quick folder can be accepted in a full run. Use a new `--name` for a new mode.
  - A crash between a finished step and its marker reruns the step. Analysis steps refuse an existing output name, so the rerun then needs a new `--name`.
  - `latest.json` has no checksum of itself. A truncated file fails to parse, which stops the resume with an error, but a valid-looking wrong file would be trusted. The slot files it names are hash-checked.
  - The runner's `status.json` and `FINISHED.txt` are plain files with no integrity check.
- The runner gives up on a job after 3 failed attempts and still exits normally, so check `FINISHED.txt` (`reproduce.py` does).

**Not tested:** a real interrupted and resumed run after the hash change (only unit tests and the existing resume tests, which pass); another machine; full retraining; how the report and slides render on other computers.
