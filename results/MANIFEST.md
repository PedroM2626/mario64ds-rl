# Results manifest

This directory holds the consolidated experiment artifacts referenced by the
README. The purpose of this file is to make the **provenance and the known gaps**
explicit, because some tables were assembled across several runs and the code
has changed since.

| File | What it is | Known caveat |
|---|---|---|
| `results_grid_100k.csv` | 18 configurations (PPO/Rainbow/QR-DQN x Nature/IMPALA x 3 seeds) at 100k steps | 108 rows = 36 unique trajectories: every per-track "episode" triple is the same deterministic rollout repeated 3x. No `flow_weight` column: the historical run predates the current defaults. |
| `results_grid_500k.csv` | PPO/Rainbow + Nature at 500k | Only `ds1` and `ds3` rows. The `ds2` 440/450 cell in the README is not backed by this CSV. |
| `results_curriculum_r1.csv`, `results_curriculum_r2.csv` | Curriculum phase summaries | Legacy column name `pista` (current code writes `track`). |
| `results_ds123_2m.csv` | Pre-curriculum 2M three-track experiment | Historical; single best checkpoint. |
| `device_divergence.json` | CPU vs CUDA action-sequence study | Does not record torch/CUDA versions or the model hash; current `src/eval.py` JSON output does. |
| `supervisor_parity.json` | Python vs Rust orchestration parity, budget kill, save integrity | Regenerate with `python tools/parity_supervisor.py --steps 40`. |
| `step_profile.json` | Per-stage milliseconds for one env step | Regenerate with `python tools/profile_step.py --steps 200`. |

## Regeneration

```bash
python scripts/run_grid_100k.py --flow-weight 1.0 --savestate-idxs 0,2
python -m src.eval --algo ppo --model models/curriculum_flow25_r3_best.zip \
    --n-episodes 3 --deterministic --seed 0 --device cpu --flow-weight 1.0
python tools/parity_supervisor.py --steps 40
python tools/profile_step.py --steps 200
```

The evaluation CSV now carries a `device` and `flow_weight` column and a sidecar
JSON with `n_unique`, Wilson confidence intervals and the model SHA256. Use the
JSON, not a mean over three identical deterministic rows, when quoting a result.

## Tick Tock Clock BTR stages (2026-11-09 snapshot)

| Files | Meaning | Provenance and limitations |
|---|---|---|
| `btr_ttc_wp_train.csv`, `btr_ttc_wp2_train.csv` through `btr_ttc_wp8_train.csv` | Periodic training statistics for eight stages in one weight-transfer lineage | `steps` sums decisions over 15 environments; `minutes` and steps are the last periodic sample, not exact final counts. `ds8_coins` is mean episode return over up to 30 recent completed episodes, not a coin counter. |
| `ttc_probe_btr_ttc_wp.json`, `ttc_probe_btr_ttc_wp2.json` through `ttc_probe_btr_ttc_wp8.json` | Ten CPU greedy episodes for each stage's final checkpoint | `noisy=False` disables noisy layers, but IQN still samples quantile fractions. Probe JSONs do not themselves record seed, horizon, device, model hash or runtime versions. The documented commands establish the CPU instrument and the 3,000 / 5,000-decision horizons. |
| `ttc_btr_stages.json` | Consolidated, derived stage metrics, per-episode route-crossing counts, source hashes, checkpoint hashes and the observed stage-6 runtime | Text-source SHA256 values normalize line endings to LF; checkpoint SHA256 values use raw binary bytes. Not a new experiment. Stage 1-6 checkpoint hashes were measured when documenting stage 6; the stage-7 hash was measured after its final probe and matched the recording metadata. The stage-eight hash was measured after its final probe. Hashes were not recorded by the historical probes. Earlier stages' complete runtimes were not preserved. The observed local runtime differs from `requirements.txt` and `pyproject.toml`. |
| `btr_ttc_route_train.csv`, `btr_ttc_route2_train.csv`, `btr_ttc_nocoin_train.csv` and corresponding probe JSONs | Earlier length-scaled route-reward experiments | Different reward recipes from the waypoint stages; returns cannot be compared directly. |

The route is `config/routes/ttc_human_v1.json`: 371 positions, 53,245.7634
arc-length units. Counts use `Route.passed(0, route_s)`; the initial point at
zero does not pay, so at most 370 new crossings are available. The denominator
371 in the README names the number of positions, while route percentages use
arc length. Rounded probe `route_s` values are used for historical counts;
near a waypoint boundary, stored decimal rounding could affect a count.

The final stage-1 probe JSON records **6 deaths and 4 horizon endings**; an
older conversational summary stated 5 and 5. The README follows the JSON.
No ten-episode probe establishes a causal explanation for the observed
obstacles, and increasing the episode horizon was not an isolated ablation.
Star outcomes are the environment's geometry/RAM success detector, not a
separate manual audit of collection animation.

Each continuation loads policy weights and resets optimizer, replay, target
initialization, update counter and replay-importance progress. It is not an
uninterrupted optimizer/replay continuation. Stage 7 finished near 19:00 America/Sao_Paulo on 2026-11-09; its full
probe and training CSV are included. The conditional stage-eight decision
is in `ttc_stage7_extension_decision.json`, and the final stage-seven video
metadata is in `ttc_wp7_19h_video.json`. Stage-eight training and the final ten-episode probe are complete and included. No training beyond 22:00 was launched. TTC model files, videos, verbose logs and local
time-budget wrappers are not part of these result commits.

Stage eight is a regression (waypoints 18-24). `btr_ttc_fix` restarts from
the stage-seven final weights with `--stall-steps 600` (episode truncated after
600 decisions without a new waypoint, 120 min, horizon 5000). Training stayed
stable (return 200-211, episodes ~1600 decisions instead of ~5000). Ten-episode
probe (`ttc_probe_btr_ttc_fix.json`): 210-214 waypoints, route 30,184-30,588
versus 204 / 29,359 for stage seven; no star. The probe does not use the stall
cutoff. Single run; the probe samples IQN quantile levels, so it is not an exact replay.

Blocks `btr_ttc_fix2`, `btr_ttc_fall`, `btr_ttc_fall2`, `btr_ttc_fall3` and
`btr_ttc_s1`-`btr_ttc_s3` add a fall truncation (`--fall-drop 1500`) and, from
`s1`, a learning rate of 5e-5 and checkpoint selection by five-episode probes
(`ttc_probe_btr_ttc_<run>_<checkpoint>.json`). They are documented, with their
lineage, step counts and minutes, in the README section on blocks after the
stall fix. They are not in `ttc_btr_stages.json`, and their model hashes were
not recorded. No block reached a star.

### Later Tick Tock Clock artifacts (`s4`–`s24`, specialists, distillation, continuous run)

| Files | Meaning | Provenance and caveats |
|---|---|---|
| `btr_ttc_s5_train.csv` .. `btr_ttc_s24_train.csv`, `ttc_probe_btr_ttc_s*.json`, `ttc_trace_btr_ttc_s9_*.json` | Post-`s3` checkpoint-selected blocks and `s9` deterministic/stochastic probes | `btr_ttc_s9/step_750000.pt` is the highest single-RL checkpoint (344–348 wp). Earlier savestate-start "stars" before 2026-11-15 used `STAR_COUNT_ADDR` (invalid on `ds8`) and are superseded by `success_signal: course_exit`. |
| `ttc_spec*_handoff_*.json`, `ttc_composite_spec*.json` | Two-network agent (`s9` + transfer specialist `spec2`–`spec5`, hand-over at wp 340) | `spec5` + fixed-tau `s9` reaches 39/40 stars (`ttc_composite_spec5_final_fixedmain_s*.json`); with random taus in both policies, `spec4` reaches 22/40 because `s9` falls before wp 340 in ~45% of episodes. |
| `ttc_merged*_probe_*.json`, `ttc_merged4_final_*.json` | Single 13-action network distilled from `s9` + `spec5` (rounds 1–4) | Round 4 (`models/btr_ttc_merged4/final.pt`, release `ttc-single-network-v2`) adds 35,003 searched final-jump decisions and reaches 38/40 stars with random taus plus star in the deterministic run. |
| `ttc_s9_noop_*.json`, `ttc_merged_noop_*.json`, `ttc_merged4_noop_0_39.json` | Temporal fragility (`scripts/eval_noop_starts.py`, `k` initial no-ops, fixed taus) | Measures sensitivity to starting phase `k >= 1` on `ds8` (clock mechanisms are time-dependent). |
| `btr_ttc_s9_cont_train.csv`, `ttc_probe_btr_ttc_s9_cont_*.json` | Uninterrupted continuous RL run from `s9/step_750000` (no checkpoint selection, stopped at 8,869,080 steps) | 0 stars in training or probes; peak 340 wp, collapsed after 4.38M steps (34–36 wp), recovered to ~204, fell to median 24 wp at stop. Full training state kept locally (`models/btr_ttc_s9_cont/state`, 2.7 GB). |
| `btr_ttc_plasticity_noop_train.csv`, `ttc_probe_btr_ttc_plasticity_noop_step_*.json`, `ttc_noop_btr_ttc_plasticity_noop_step_*.json`, `diag_ttc_plasticity_7500k_noisy_vs_greedy.json`, `ttc_trace_plasticity_18250k_det.json` | Continuous from-scratch `ds8` run (`ref13`, LayerNorm, `sigma_min`, Shrink-and-Perturb, 3D visitation curiosity, `--noop-max 39`; stopped at 18,820,965 steps / 2,901.8 min) | 0 stars; 0% dormant neurons across all 18.82M steps, no collapse; temporal sweep `noop(0..35)` reached 201.0 median wp at `step_17000010` and 209 wp at `k=10` on `step_18500010` (`--blank-initial-stack` enabled from Block 16 onward); ceiling plateaued at 203–210 wp in Blocks 19–24 (trace `ttc_trace_plasticity_18250k_det.json` shows a ~750-unit drop from `y=2087.5` to `y=1339.6` at wp 203). Full state kept locally (`models/btr_ttc_plasticity_noop/state`). |
| `btr_ttc_frontier_ep_train.csv`, `ttc_*_btr_ttc_frontier_ep_*.json`, `btr_ttc_surgical_train.csv`, `ttc_*_btr_ttc_surgical_*.json` | Two 3-block (360-min) Go-Explore frontier runs from `step_18250005.pt` (50% full `noop_max=39` + 50% self-generated wp 180–204 frontier savestates) | 0 stars in both; `dormant_frac = 0.000`, no forgetting of full-start ascent. `btr_ttc_frontier_ep` (`--explore-episodic --explore-bonus 0.15 --fall-drop 1500`) held `noop` median 189.5 wp / max 204 wp (3.25M probe: 204 median, 0 deaths); `btr_ttc_surgical` (`--explore-bonus 0 --fall-drop 650`) regressed ceiling to 176–182 wp. |
| `emulator_benchmark.json` | Controlled `frameskip=4` 3D Tick Tock Clock (`ds8` vs `ds8.melonds`) throughput (1w, 4w, 8w) and DeSmuME sub-screen-off parity (`tools/bench_emulators.py`) | Native `.melonds` savestates for `ds1`/`ds2`/`ds3`/`ds8`/`ds9` built via `tools/build_melonds_states.py`. DeSmuME sub-screen-off has bit-exact `obs_sha256` and `pos_3d` parity (+13% at 1w: 22.54 vs 19.88 steps/s). In the real 3D `ds8` scene, melonDS x64 JIT wins at 1w (25.00 vs 22.54 steps/s), while DeSmuME wins at 4w (117.74 vs 35.74) and 8w (152.98 vs 86.90). |

To re-derive the waypoint counts from a probe (with the project interpreter):

```python
import json
from src.route import Route
route = Route.load("config/routes/ttc_human_v1.json")
with open("results/ttc_probe_btr_ttc_wp6.json", encoding="utf-8") as source:
    rows = json.load(source)["rows"]
print([route.passed(0, row["route_s"]) for row in rows])
```
