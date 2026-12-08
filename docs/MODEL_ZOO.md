# Model zoo and large assets

The code is in Git; the large artifacts are not. A clean clone therefore does
**not** contain the flagship checkpoints that the README commands reference.
This page is the contract for those files: their role, size and SHA256, plus how
to verify them once they are downloaded.

## Verify

```bash
python tools/verify_assets.py             # report present/missing/hash mismatch
python tools/verify_assets.py --require   # fail if a required asset is missing
```

The manifest is [models/ASSETS.json](../models/ASSETS.json). Paths are relative
to the repository root. The SHA256 values were measured locally on 2026-10-23;
publish the same bytes as GitHub Release/LFS assets so consumers can check them.

## Current BTR flagship checkpoints (slides and Tick Tock Clock)

The current headline agents are BTR-style IQN networks (`src/btr.py`, ~14.9 MB each). Only the distilled TTC single network is published as a GitHub Release asset; the remaining BTR checkpoints are local-only (`models/` is ignored by Git) and are not required by `models/ASSETS.json`.

| Asset | Role | Size | SHA256 | Distribution |
|---|---|---:|---|---|
| `models/btr_goal20/step_1000005.pt` | Slide final agent (`ref10`, coin + 20 finish): 20/20 `ds1`, 20/20 `ds2`, 18/20 `ds3` | 14,848,928 | `f8f05d28...ae105dbc` | Local only |
| `models/btr_ref10/step_2500005.pt` | Stage-1 coin-only slide checkpoint feeding `btr_goal20`: 19/20, 20/20, 17/20 | 14,848,928 | `b9892612...dcb6d00f` | Local only |
| `models/btr_ttc_s9/step_750000.pt` | TTC (`ds8`) main policy (`ref10`, reaches wp 344–348; hand-over at wp 340) | 14,848,865 | `8e2e39ed...d10cbb54` | Local only |
| `models/btr_ttc_spec5/final.pt` | TTC (`ds8`) transfer specialist (`ref13`, wp 340 -> star; 39/40 composite with fixed-tau `s9`) | 14,863,527 | `598801bb...7dbd2daa` | Local only |
| `models/btr_ttc_merged4/final.pt` | TTC (`ds8`) single distilled network (`ref13`, round 4 + searched final jump): 38/40 stars | 14,862,695 | `c56f2c74...ca39f3f3` | Release [`ttc-single-network-v2`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/ttc-single-network-v2) (`btr_ttc_single_network_v2_final.pt`) |
| `models/btr_ttc_plasticity_noop/step_17000010.pt` | TTC (`ds8`) continuous RL with plasticity fixes + `--noop-max 39` (`ref13`, LayerNorm): 201.0 median wp across `k=0..35` (0 stars) | 14,881,649 | `d18f3dcd...52fb9400` | Local only |

## Historical headline assets (`models/ASSETS.json`)

| Asset | Role | Size | SHA256 |
|---|---|---:|---|
| `models/curriculum_flow25_r3_best.zip` | PPO + NatureCNN, flow x2.5 (historical benchmark) | 20,590,768 | `c763cbf3...f0a86df6` |
| `models/wm_safe_q7_wm.pt` | RSSM bundle for expert-free CEM-MPC | 8,421,900 | `7f9e5bc3...651eb7e7` |
| `models/wm_mario64ds_wm.pt` | RSSM bundle for distillation/DAgger | 4,753,520 | `68d73ecd...cb80205d` |
| `models/wm_mario64ds_mem.pt` | Memoryless distilled head (3/3 tracks) | 3,755,738 | `203d992b...20497f66` |

The full hashes are in `models/ASSETS.json`. Optional assets are the exact-state
bundle (`models/state_wm.pt`) and the base replay buffer (`data/wm_buffer.pkl`).

## Finish-line slide checkpoint (local, not in the manifest)

| Asset | Role | Size | SHA256 |
|---|---|---:|---|
| `models/curriculum_finish_r4_best.zip` | PPO + NatureCNN fine-tuned from r3 under the withdrawn clamp death rule; finishes `ds2`, falls on `ds1` (r3 remains the reference) | 20,590,973 | `755282a8...f33775ef` |

## Historical Tick Tock Clock QR-DQN checkpoints (local, not in the manifest)

These are earlier QR-DQN experiment checkpoints (superseded by the BTR checkpoints above), so `ASSETS.json` does
not require them. None of these historical QR-DQN checkpoints climbs the tower (see the README).

| Asset | Role | Size | SHA256 |
|---|---|---:|---|
| `models/qrdqn_impala_ds8_v4_best.zip` | QR-DQN + IMPALA, `compound12`, human route + curriculum + demos, best eval at 260k | 20,788,588 | `e742b71d...af161f48` |
| `models/qrdqn_impala_ds8_v4_final.zip` | same run at 300k | 20,788,561 | `fe919934...53296800` |

Run config: `models/qrdqn_impala_ds8_v4/run_config.json`. Older `ds8` runs
(`qrdqn_impala_ds8`, `_v2`, `_v3`) are described in
[REWARD_SYSTEM_AND_RAM.md](REWARD_SYSTEM_AND_RAM.md) §10.5-10.7.

## If you do not have the assets

1. Train them with the commands in the README (the PPO/curriculum path takes
   hours; the world-model path takes minutes once the data exists), or
2. download the release assets and run the verify command, or
3. collect a fresh buffer with `src.collect_data` and fit a new world model.

`data/` itself is intentionally ignored: ROMs and savestates are user-supplied
and the buffers are reproducible. See [data/README.md](../data/README.md).

## Videos and images

`videos/` is tracked but large (193 MB, no LFS at the moment). Prefer release
assets/LFS for new recordings rather than growing the Git history. See
[NOTICE.md](../NOTICE.md) for the asset/licence scope.
