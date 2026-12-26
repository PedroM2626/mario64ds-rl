# Mario 64 DS - Reinforcement Learning (Slide Tracks & Vertical Clock Ascent)

This project trains visual reinforcement-learning agents in Super Mario 64 DS through DeSmuME. One BTR-style agent finishes the three slide courses (`ds1`–`ds3`); on Tick Tock Clock (`ds8`), a two-network agent (39/40 with fixed main quantiles) and a single distilled network (38/40 with random quantiles) collect the star from the canonical start, while solving `ds8` with a single uninterrupted end-to-end RL run remains open. RAM supplies rewards and episode-end checks; the deployed BTR policies receive pixels, not coordinates or the route.

**Current results and commands:** [slide agent](#slide-agent), [Tick Tock Clock BTR stages](#tick-tock-clock-current-btr-experiments), [setup and execution](#setup), [artifact provenance](results/MANIFEST.md). Older PPO, QR-DQN and world-model experiments are retained below as historical results; survival to a time limit is not proof of reaching a finish or collecting a star.

**Tracks (savestates located in `data/`):**

- `ds1` — Cool, Cool Mountain slide (penguin slide)
- `ds2` — Princess Peach's Secret Slide (The Princess's Secret Slide)
- `ds3` — Tall, Tall Mountain secret slide (Monkey slide)
- `ds8` — Course 14 full ascent (Tick Tock Clock / Slow setting)
- `ds9` — Course 14 star jump test platform (Tick Tock Clock)

---

<a id="slide-agent"></a>

## 🏁 Final agent: one value-based agent that finishes ds1, ds2 and ds3

One network, trained on all three slides at once with coin and finish rewards, no human demonstrations
and no distance, optical-flow, step or death terms. Each clip below is one greedy episode that
ends in the slide's finish region (`scripts/record_btr.py`; ds1 and ds2 finished on the first
attempt and ds3 on the second, [`results/btr_goal20_gifs.json`](results/btr_goal20_gifs.json)).
Left: the game, with the decision, the coins gained, the distance to the finish and the position.
Right: what the agent receives at that decision (its four 84x84 grayscale frames, oldest first, the
newest framed in yellow) and its ten actions with the chosen one lit. The GIFs are shown at 8
frames per second and 460 px wide to stay under GitHub's 10 MB inline limit; the mp4 files are the
full-size recordings.

![The final agent finishing ds1, Cool, Cool Mountain: 522 decisions, 71 coins gained.](videos/btr/btr_ds1.gif)

![The final agent finishing ds2, The Princess's Secret Slide: 378 decisions, 44 coins gained.](videos/btr/btr_ds2.gif)

![The final agent finishing ds3, Tall, Tall Mountain slide: 604 decisions, 45 coins gained.](videos/btr/btr_ds3.gif)

Full-size mp4 files: [ds1](videos/btr/btr_ds1.mp4), [ds2](videos/btr/btr_ds2.mp4), [ds3](videos/btr/btr_ds3.mp4).
The checkpoints `models/btr_ref10/` and `models/btr_goal20/` (15 MB each) are not committed and are not listed in `models/ASSETS.json`.

**Tick Tock Clock (`ds8`) is finished by a different agent**, made of two networks (a main policy and a transfer specialist): it collects the star in 39 of 40 episodes from the normal start when the main policy uses fixed quantile levels, see [Tick Tock Clock: current BTR experiments](#tick-tock-clock-current-btr-experiments) for the clip, the result and its limits. A single 13-action network distilled from the two also finishes it (38 of 40 episodes with random quantile levels).

**Result** (checkpoint `models/btr_goal20/step_1000005.pt`; greedy policy with the noisy layers
off, from each slide's start savestate, [`scripts/eval_btr.py`](scripts/eval_btr.py),
[`results/btr_goal20_eval_1M_x20.json`](results/btr_goal20_eval_1M_x20.json)), 20 episodes per slide:

| Slide | Episodes that finish | Median decisions (finishing episodes) | Median coins gained (finishing episodes) |
|---|---|---|---|
| ds1 (Cool, Cool Mountain) | 20 of 20 | 523 | 71 |
| ds2 (The Princess's Secret Slide) | 20 of 20 | 375.5 | 44 |
| ds3 (Tall, Tall Mountain slide) | 18 of 20 | 601 | 45 |

With 20 episodes per cell the uncertainty on a rate is large (18 of 20 is consistent with true
rates from roughly 70% to 97%, a 95% Wilson interval), and the same checkpoint gives different
outcomes from run to run because BTR samples 16 random IQN quantile levels at every decision even when the noisy layers are off. These greedy episodes are therefore not exact replays. (An earlier version of this README also blamed the emulator; it is deterministic, see "Deterministic evaluation" under Tick Tock Clock.)

**Perturbed starts** (same checkpoint and procedure, `--start-random 15`:
[`results/btr_goal20_eval_1M_perturbed15_x20.json`](results/btr_goal20_eval_1M_perturbed15_x20.json)). Before the agent
takes over, each episode plays a random number of random actions, from 0 to 15 (9.35 on average), one decision each;
a perturbation that already ends the episode is drawn again. The decisions below count from the moment the agent takes over.

| Slide | Episodes that finish | Median decisions (finishing episodes) | Median coins gained (finishing episodes) |
|---|---|---|---|
| ds1 perturbed | 20 of 20 | 516 | 66 |
| ds2 perturbed | 20 of 20 | 376 | 44 |
| ds3 perturbed | 17 of 20 | 594 | 44 |

The agent therefore does not depend on one exact trajectory from the savestate: after up to 15 random
decisions it still finishes ds1 and ds2 every time and ds3 in 17 of 20 episodes. This tests small
displacements of the start only, not other start positions on the slide.

**What the agent is.** An own implementation of the Beyond-the-Rainbow-style recipe
([`src/btr.py`](src/btr.py), not the authors' code): IMPALA CNN on 84x84 grayscale frames
(4-frame stack), IQN quantile head, dueling noisy layers, 3-step returns, Munchausen term,
prioritised replay, soft target updates, discount 0.99. It acts with the ten buttons of the
reference setup (`ref10`: none, up, up-right, right, down-right, down, down-left, left, up-left,
jump). Training: [`scripts/train_btr.py`](scripts/train_btr.py), 5 environments per slide, 15
in parallel.

**Reward and episode rules.** +1 for every coin (the RAM coin counter, `0x02098998`) and **+20
once when the episode ends in the finish region**. The +20 is the one deviation from the
reference's coin-only reward; everything else pays 0 (no death penalty, no step cost, no
distance, flow, star or demonstration term). Episodes end on the finish region (a position test
against the measured end area of each slide, `TRACK_GOALS` in `src/ram_state.py`), on a fall
below the course's `kill_y`, on the game's own respawn (a displacement above 2,000 units in one
decision, which the game does after a fall, with the coin counter reset), on `ds3` only on a long
free fall (more than 140 units per decision for 15 decisions), and at 1,500 decisions. The
black-screen death rule is off: the `ds3` route runs through a dark shaft where 60-90% of the pixels
are already dark ([`docs/HUMAN_RECORDING.md`](docs/HUMAN_RECORDING.md)), which that rule read as a death.

**How it was trained.** In two stages, 3.5M environment steps and about 5.5 hours of wall clock
in total (228.3 min + 102.8 min from
[`results/btr_ref10_train.csv`](results/btr_ref10_train.csv) and
[`results/btr_goal20_train.csv`](results/btr_goal20_train.csv); the machine also ran evaluations
and recordings during that time). Stage 1 (`btr_ref10`) used the coin reward only, 2.5M steps.
Stage 2 (`btr_goal20`, `--goal-reward 20`) started from the weights of the stage-1 checkpoint at
2.5M steps (the optimiser state and the replay buffer were not carried over) and trained 1M steps
more. Nothing was trained with human demonstrations in either stage.

**The finish test is a region, not the last tile.** In an episode of the 2.5M coin-only
checkpoint that ended in the `ds3` region, the game was kept running for 150 more decisions
([`results/ds3_after_finish_probe.json`](results/ds3_after_finish_probe.json)): the agent was 1,402.5
from the target when the test fired, 252.5 ten decisions later, on the flat floor of the end room
($Y = -13{,}646$), and gained no coin in any of those 150 decisions (the counter stayed at 44). So
the region fires about 10 decisions before the end room. For `ds1` and `ds2` the regions were
measured in the end rooms.

**Checkpoints compared** (same procedure, 20 episodes per cell; results in `results/btr_*_eval_*_x20.json`):

| Checkpoint | ds1 | ds2 | ds3 |
|---|---|---|---|
| coin-only, 2.5M steps (`btr_ref10`) | 19 of 20 | 20 of 20 | 17 of 20 |
| coin-only, 4.5M steps (`btr_ref10`) | 18 of 20 | 20 of 20 | 6 of 20 |
| coin + finish reward, 500k steps (`btr_goal20`) | 18 of 20 | 20 of 20 | 11 of 20 |
| coin + finish reward, 750k steps (`btr_goal20`) | 19 of 20 | 20 of 20 | 17 of 20 |
| coin + finish reward, 1M steps (`btr_goal20`, the clips above) | 20 of 20 | 20 of 20 | 18 of 20 |

**What this does and does not show.**

- The coin-only agent also finishes `ds3` at some checkpoints (17 of 20 at 2.5M), so the finish
  reward is not shown to be necessary. It is also not shown to be what made the difference: with 20
  episodes per cell, 18 of 20 against 17 of 20 is within noise.
- The coin-only agent's `ds3` rate is not stable across checkpoints (17 of 20 at 2.5M, 6 of 20 at
  4.5M). With the finish reward the three checkpoints evaluated went 11, 17 and 18 of 20, which
  could be early training or noise; no later checkpoints were evaluated. A hypothesis that fits this, and that was **not tested**: on the route these agents take
  there are no coins between the jump onto the last ramp and the end room (the probe above is one
  episode), so for a coin-only agent landing on the ramp and falling pay the same, and the policy at
  that jump drifts. The finish reward was added to break that tie.
- Several things changed between the earlier PPO work in this file and this agent at the same time:
  the algorithm (value-based BTR-style instead of PPO), the reward (coins instead of optical flow
  and distance) and the episode rules (black-screen death off, game respawn and long free fall
  counted as death, finish region), plus the action set. The only ablation run (below) was too short
  to separate any of them, so this README does not say which of them mattered most.
- Apart from the perturbed-start run above, all evaluations start from the training savestates, and no
  other start positions were tested. The checkpoint was picked after looking at the 500k, 750k and 1M
  evaluations (three looks, one chosen).
- The clips are single episodes that finished, not averages.
- The statements about `ds3` further down in this file (the open problem, the dead-end route, the
  PPO, QR-DQN, behaviour-cloning and search experiments) describe those experiments at the time
  and are kept as the record of what did not work; `ds3` is finished by the agent above.

**Ablation attempt: algorithm and action set, 1 hour each.** Four runs from scratch, one at a time, each
trained for 60 minutes of wall-clock time, then evaluated greedily for 20 episodes per slide. The
`control`, `ppo` and `legacy6` runs share the final agent's environment, episode rules and reward (+1 per coin, +20 at the finish); `orig` is an additional coin-only rerun
(`scripts/run_ablation.sh`; results in `results/abl_*_eval_x20.json`, training logs in `results/abl_*_train.csv`).
The runs differ in the number of steps they reach in 60 minutes, not in a fixed step budget.

| Run | Algorithm, actions | Steps in 60 min (last logged) | ds1 | ds2 | ds3 | Median closest distance to the finish, ds1 / ds3 |
|---|---|---|---|---|---|---|
| control | BTR-style, 10 actions | 420,000 | 0 of 20 | 20 of 20 | 0 of 20 | 4063 / 12007 |
| ppo | PPO, 10 actions | 920,010 | 0 of 20 | 20 of 20 | 0 of 20 | 8594 / 14855 |
| legacy6 | BTR-style, 6 actions | 500,010 | 0 of 20 | 20 of 20 | 0 of 20 | 9388 / 12137 |
| orig | BTR-style, 10 actions, coin reward only (original recipe) | 580,005 | 0 of 20 | 20 of 20 | 0 of 20 | 5678 / 10809 |

What this shows and does not show:

- None of the four finished `ds1` or `ds3` in one hour, and all four finished `ds2`. This ablation
  **does not separate the algorithm from the action set**: all four have the same finish counts.
- It therefore does not support "the reward mattered most" either. The first three runs hold reward and episode rules constant. The additional `orig` run removes the finish bonus, but one short run per setting with the same finish counts does not identify a reward effect.
- **The runs differ in speed, so they are compared at equal numbers of steps** (mean return per training
  episode on ds1 / ds2 / ds3; `orig` is a rerun of the first coin-only run `btr_ref10`: coin reward only,
  `--steps` 30M, same seed argument, same environment code):

  | Steps | `btr_ref10` (first run) | `orig` (rerun) | control (+20 at the finish) |
  |---|---|---|---|
  | 420,000 | 19.3 / 38.2 / 23.6 | 14.0 / 34.5 / 13.7 | 13.8 / 54.9 / 12.7 |
  | 580,005 | 54.6 / 41.7 / 34.4 | 15.0 / 39.1 / 23.6 | not reached in 60 minutes |

  At 420,000 steps the runs are close. By 580,005 steps the first run has jumped on ds1 (from 19.3 to
  54.6 return) and the rerun has not (15.0). Whether the rerun would jump with more steps was not
  tested; training runs are not bit-for-bit reproducible from a seed (the cause was not isolated; the emulator itself replays identical actions identically), and
  one run per setting says little about the setting. A difference in machine load between the runs
  cannot be ruled out.
- The control reached a smaller closest distance on `ds1` than PPO and `legacy6` (a median of 4063 against 8594 and
  9388). With one seed per run and 20 episodes this is a hint, not a result.
- PPO's hyper-parameters are common Atari defaults and were not tuned, which counts against it.

Reproduce:

```bash
python scripts/train_btr.py --run btr_ref10 --steps 30000000 --envs-per-track 5    # stage 1, coin reward only
python scripts/train_btr.py --run btr_goal20 --goal-reward 20 --steps 6000000 --envs-per-track 5 \
    --resume models/btr_ref10/step_2500005.pt                                     # stage 2
python scripts/eval_btr.py --model models/btr_goal20/step_1000005.pt --tracks ds1,ds2,ds3 --episodes 20
python scripts/record_btr.py --model models/btr_goal20/step_1000005.pt --track ds3 --attempts 10 --out videos/btr/btr_ds3.mp4
```

(Both runs were stopped by hand: stage 1 after about 5.5M steps, of which only the 2.5M-step checkpoint
feeds the final agent, and stage 2 after about 1.06M of its 6M steps, keeping the 1M-step checkpoint. The
`--steps` value also sets the schedule of the prioritised-replay exponent, so a shorter `--steps` is not the same run.)

---

## Tick Tock Clock: current BTR experiments

**Status on 2026-11-15:** a two-network agent collects the star in 39 of 40 episodes from the normal start when its main policy uses fixed quantile levels (97.5%; the 95% Wilson interval is about 87-100%), and in 22 of 40 (55%) when both policies use random quantile levels. A **single network** (distilled from the two and then corrected with searched demonstrations of the last jump) collects it in 38 of 40 episodes (95%; 95% Wilson interval 83-99%) with random quantile levels and in the deterministic run (see [the single network](#single-network-distilled-from-the-two-2026-11-16)), see [the two-policy agent](#two-policy-agent-main-policy-and-transfer-specialist-2026-11-15). No single network trained by RL alone has a star: the best one, `btr_ttc_s9/step_750000`, stops at the hand-to-platform transfer. **Status on 2026-11-12 (single RL network):** no star success in the evaluated episodes; the best probed checkpoint (`btr_ttc_s9/step_750000`) reaches 344–348 of 370 payable waypoints (about 94% of the route by arc; earlier blocks stopped at 334–338), see [the blocks after the stall fix](#blocks-after-the-stall-fix-fall-truncation-and-checkpoint-selection-2026-11-10-to-2026-11-11). Stage 8 was a regression and is superseded (see [Stage 4 redone](#stage-4-was-redone-with-a-5000-decision-horizon) and [Plateau diagnosis and stall truncation](#plateau-diagnosis-and-stall-truncation)). The slide agent above and the TTC agent below are separate networks. The TTC policy is being trained to ascend from the full `ds8` start, rather than from progressively higher checkpoints.

![The two-network agent finishing ds8, Tick Tock Clock: the main policy `s9` until decision 1,629, then the transfer specialist, star at decision 1,904 (seed 81, episode 0 of the 40-episode evaluation; GIF at 2x speed).](videos/btr/btr_ds8_two_policy.gif)

The clip is one episode from the normal start (`scripts/record_ttc_composite.py`); the banner shows which network acts, the decision and the waypoints reached. Full-size recording: [`videos/ttc_two_policy_star_small.mp4`](videos/ttc_two_policy_star_small.mp4). The weights of both networks are in the GitHub release [`ttc-two-network-v1`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/ttc-two-network-v1) (see [Model assets](#-model-assets-a-clean-clone-does-not-contain-them)); the result, with its limits, is under [the two-policy agent](#two-policy-agent-main-policy-and-transfer-specialist-2026-11-15).

![The single distilled network finishing ds8, Tick Tock Clock: star at decision 1,900 (fixed quantile levels, GIF at 2x speed).](videos/btr/btr_ds8_single_network.gif)

One network, no hand-over rule: the same episode with the single distilled network ([`videos/ttc_single_network_star_small.mp4`](videos/ttc_single_network_star_small.mp4)); its weights (version 2) are in the release [`ttc-single-network-v2`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/ttc-single-network-v2).

**Target star:** the star the agent is trained to collect in Tick Tock Clock is **"Stomp on the Thwomp"** (stated by the user, who recorded the human route `config/routes/ttc_human_v1.json` that the waypoints come from). The environment does not check which star it is, so the route and the savestate are what select the objective. **Correction (2026-11-15): the success rule that was used for `ds8` until then was unreliable.** It was `distance to (2350, 7145, 2350) <= 80`, or the RAM word at `0x0209FB64` (`STAR_COUNT_ADDR`, read as the star count) above its value at reset with Mario within 500 units. That word is not a star count on `ds8`: it reads 86 at the normal start, 25 at the `s9` hand-over savestate and 15 at human savestate 2,610, and it cycles through values from 1 to about 180 during play. From a savestate, success could therefore be flagged just by entering the 500-unit sphere around the target. No policy before the specialist ever got near the target from the normal start (they stall around the hand, 3,000+ units away), so the full-start blocks are not affected. **One earlier block is: `s16`.** Its 16 start states (human savestates at decisions 2,510-2,660) include the ones at decisions 2,650 and 2,660, 142 and 274 units from the target; replaying them with no-op actions, the old rule fires after 16 and 6 decisions (the one at 2,640, 407 units away, did not fire in 40). So about one in eight of the episodes that started from a savestate (half of all of them) could end within a few decisions with a false +100, and the rise of the loss in `s16` (0.11 to 1.1-2.6) is compatible with that. This may be part of why `s16` collapsed; it was not isolated, and `s22` (start states at decisions 2,530-2,620, none within 500 units) collapsed without it, so it is not the whole explanation. (Checked with `scratch/check_s16.py`, a local script.) The star was checked on the human run: Mario jumps at (2262, 6886, 2347) at decision 2,650, touches the star at the top of the jump (y 7,137) and the course id changes 51 decisions after the last decision (while Mario is still there). `ds8` now uses `success_signal: course_exit` (`src/ram_state.py`, `Mario64DSEnv.step`): success = the course id differs from the one at reset with Mario within 500 units of the target; replaying the human run, it fires 51 decisions after the end and not before (`tests/test_ram_3d.py` has a test).

### Reward, observations and episode rules

The active recipe is in [`scripts/train_btr.py`](scripts/train_btr.py), `ref_env_kwargs("ds8")`:

| Component | Current TTC setting |
|---|---|
| Newly passed route waypoint | +1, paid only for an increase of the route high-water mark |
| Star success | +100 once; ends the episode |
| Coins, vertical height, optical flow | 0 |
| Step cost, death and timeout penalties | 0 |
| Actions | `ref10`: no input, eight directions, jump (DS button B) |
| Observation | Four 84x84 grayscale frames; older frames at reset are zero-filled |
| Training starts | Full `ds8` savestate, 15 parallel emulator processes |
| Demonstration replay / reverse curriculum | Neither is used by this BTR runner |
| Horizon | 3,000 decisions in stages 1–3; 5,000 in stages 4–8 and `btr_ttc_fix` (the first attempt at stage 4 used 3,000 and was discarded) |
| Stall truncation | Optional `--stall-steps N` (default 0 = off): episode truncated after N decisions without a new waypoint; used only in `btr_ttc_fix` (N = 600) |

Training defaults are learning rate `1e-4`, AdamW weight decay `0.01` and epsilon `1.5e-4`, discount `0.99`, 3-step returns, batch size `128`, replay capacity argument `400000` (integer division across workers), 20,000 warm-up decisions and one gradient update per 15-environment vector step after warm-up. The soft target coefficient is `0.005`; IQN uses 8 quantiles for each training head and 16 for action selection. Munchausen parameters are `(0.9, 0.03, -1.0)`. The requested seed defaults to zero for NumPy and environment initialization; the runner does not explicitly seed PyTorch, so that argument is not a complete reproducibility guarantee. The `--device` training default is CUDA (the agent falls back to CPU if CUDA is unavailable).

The reward uses the human route [`config/routes/ttc_human_v1.json`](config/routes/ttc_human_v1.json): **371 waypoint positions over 53,245.8 units**. This is human-provided reward geometry, so the TTC experiment is not free of human guidance, even though it does not imitate human actions or prefill the replay with demonstrations. The route source is a 2,674-decision human ascent; its recording, checkpoints and replay data stay local.

Route progress projects Mario's RAM position onto a bounded portion of the polyline, within a 250-unit corridor, at most 600 units ahead and 300 behind the current best arc length. Only increasing the high-water mark can pay. One action can pass several waypoints; going backwards does not pay again. Counts below are `Route.passed(0, route_s)`: the initial waypoint at arc zero is excluded, so there are at most **370 newly payable waypoint crossings**, not 371 rewards from the route. The displayed denominator 371 names the number of recorded route positions. Route percentage uses arc length, not waypoint count or vertical height.

Episodes end on the star-success detector, a fall below the course floor, a detected game respawn, or the horizon. Black-screen death is disabled. Star success uses the environment's RAM/geometry rule: within 80 units of the target, or an increased star counter while within 500 units. The probe's `end="star"` is success under this detector, not an independently audited gameplay event.

### Eight completed stages

Each row evaluates its own final checkpoint on CPU for 10 episodes with `noisy=False`. IQN still samples 16 random quantile levels for action selection at every decision, so **greedy here does not mean an exactly deterministic replay**; the emulator is not the source (see "Deterministic evaluation" below). A single training lineage and ten probe episodes cannot establish statistical superiority or isolate the cause of an improvement.

| Stage / run | Last logged steps | Last logged minutes | Horizon | Waypoints / 371 | Route arc range | Deaths | Horizon endings | Star successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 / `btr_ttc_wp` | 1,080,000 | 119.0 | 3,000 | 25–27 | 3,648.0–3,924.5 | 6/10 | 4/10 | 0/10 |
| 2 / `btr_ttc_wp2` | 980,010 | 117.6 | 3,000 | 58–63 | 8,559.6–9,240.3 | 1/10 | 9/10 | 0/10 |
| 3 / `btr_ttc_wp3` | 1,120,005 | 119.0 | 3,000 | 96–123 | 14,063.1–17,651.0 | 4/10 | 6/10 | 0/10 |
| 4 / `btr_ttc_wp4` | 1,000,005 | 186.6 | 5,000 | 108–134 | 15,544.2–19,260.5 | 7/10 | 3/10 | 0/10 |
| 5 / `btr_ttc_wp5` | 3,700,005 | 521.9 | 5,000 | 137–171 | 19,627.7–24,627.6 | 9/10 | 1/10 | 0/10 |
| 6 / `btr_ttc_wp6` | 2,020,005 | 203.5 | 5,000 | 170–185 | 24,556.6–26,649.0 | 3/10 | 7/10 | 0/10 |
| 7 / `btr_ttc_wp7` | 4,000,005 | 460.2 | 5,000 | 204–204 | 29,358.6–29,358.6 | 0/10 | 10/10 | 0/10 |
| 8 / `btr_ttc_wp8` | 1,500,000 | 156.8 | 5,000 | 18–24 | 2,704.7–3,545.1 | 5/10 | 5/10 | 0/10 |

| Stage | Mean route progress | Maximum route progress |
|---|---:|---:|
| 1 | 7.1% | 7.4% |
| 2 | 16.8% | 17.4% |
| 3 | 28.8% | 33.2% |
| 4 | 30.6% | 36.2% |
| 5 | 38.7% | 46.3% |
| 6 | 48.5% | 50.0% |
| 7 | 55.1% | 55.1% |
| 8 | 5.2% | 6.7% |

Percentages above use each probe episode's maximum **arc length**, divided by the full route length, then averaged or maximized across ten episodes. They are not the fraction of waypoint positions, final position, a recent training mean, or a completion rate. This distinction is necessary when comparing the stage results with the live reports.

Sources: each run's [`results/btr_ttc_wp*_train.csv`](results/) and [`results/ttc_probe_btr_ttc_wp*.json`](results/), consolidated with LF-normalized text-source hashes and raw binary checkpoint hashes in [`results/ttc_btr_stages.json`](results/ttc_btr_stages.json). Stage 1 uses the name `btr_ttc_wp` without a trailing 1. Step and minute columns are the **last periodic CSV sample**, not the exact final step count or complete process duration; recording every 20,000 aggregate decisions leaves an unlogged tail. The 15 workers' decisions are summed, not counted separately as emulator frames. Wall-clock time and steps differ between stages, so the stages are not equal-budget ablations.

Stage 1 was trained from scratch. Stages 2–8 load the preceding stage's `final.pt`. Loading transfers policy weights and copies them into the target network; **optimizer state, replay, update counter and the replay-importance schedule restart**. The checkpoint contains the network weights and action count, not an uninterrupted training session. The maximum `--steps 30000000` also defines the importance-sampling schedule; replacing it with a smaller step target changes that schedule even when training stops on wall time.

### Stage 4 was redone with a 5,000-decision horizon

Stage 4 was run twice. The first run (`btr_ttc_wp4`, from `models/btr_ttc_wp3/final.pt`, 15 environments, **3,000-decision horizon**, 143.6-minute budget) peaked at 20,259 route arc length in the noisy training window, but its greedy ten-episode probe regressed to **50–64 waypoints (13.7% of arc length)**, below stage 3's 96–123, with episodes ending at the horizon. A forensic comparison of the commands found no code or hyperparameter change between stages 3 and 4 other than the time budget (`--max-minutes`); the probe discrepancy was attributed to the 3,000-decision limit being too short once the policy hesitated, but no matched experiment isolated that. The run was discarded: its commit was removed, and its checkpoint directory was deleted (the untracked `.pt` files could not be recovered).

Stage 4 was then rerun from the unchanged stage-3 final weights with `--max-steps 5000` (and the probe also with 5,000), giving the stage-4 row above: **108–134 waypoints**. All later stages use 5,000. Stages 1–3 used 3,000, so the horizon is not constant across the table. The two stage-4 runs also differ in wall time (143.6 min vs 186.6 min) and random emulator trajectories, so the improvement cannot be attributed to the horizon alone. Only the redone stage 4 is in `results/btr_ttc_wp4_*`.

### Stage 6: final evaluation and training curve

Stage 6 reached **170–185 crossings** (median 183.5), with a route high-water mark of **24,556.6–26,649.0 units**, or 46.1%–50.0% of the route length. Height gain above the initial position ranged from +4,351.2 to +6,202.0. There were **3 deaths, 7 horizon endings and 0 star successes**. Stage 5 reached 137–171 crossings with 9 deaths; this comparison describes the sampled outcomes, not a significance test.

During stage 6, the peak logged recent mean return was 174.13, and the peak logged mean route progress was 25,143. The final periodic sample fell to 128.07 return and 18,484 route units. Learning was therefore **not monotonically improving**; intermediate training progress is not evidence that the final policy retained the same behavior. The runner started at 07:34:55 and training finished at 11:00:05 America/Sao_Paulo; the probe finished at 11:16:30. See [`results/ttc_probe_btr_ttc_wp6.json`](results/ttc_probe_btr_ttc_wp6.json) for every episode.

The training CSV's `ds8_coins` field is a historical name for **mean episode return over up to the last 30 completed episodes**, not coins collected. `ds8_route_s` is the mean route high-water mark over the same recent completed episodes, and `ds8_len` is mean episode length. These training statistics use exploration and are not a greedy success rate. Coins can still be picked up during TTC gameplay but contribute zero reward.

**Observed obstacle:** the user identified a pillar that Mario needs to climb in the stage-5 recording. Eight of the ten stage-5 probe episodes stopped at `route_s=19627.7` (137 crossings), and two reached approximately 24.5k. The probe does not record action/position traces or obstacle labels, so mapping that repeated plateau to the pillar, or concluding that unfamiliarity causes the stall, remains a hypothesis. More training is not a guarantee that this maneuver will be learned. The evaluation shows how far the checkpoint gets, not which obstacle caused each death.

### Stage 7: final evaluation and conditional continuation

Training finished at 18:59:31 America/Sao_Paulo on 2026-11-09, and the ten-episode probe finished at 19:21:40. The final checkpoint reached **204–204 waypoint crossings**, with mean route progress **55.1%** and maximum **55.1%**. There were **0/10 deaths, 10/10 horizon endings and 0/10 star successes**. Raw evidence: [`results/ttc_probe_btr_ttc_wp7.json`](results/ttc_probe_btr_ttc_wp7.json).

The peak logged recent training mean was 55.4%; it is not an individual-episode maximum. The final periodic sample recorded 202.13 return and 29,084 route units. Reaching the horizon after a fall or a long stationary period is not proof that more episode time would produce further ascent. No matched 5,000-versus-10,000-decision evaluation was performed.

The final-checkpoint video is local at `videos/ttc_wp7_19h_small.mp4`: one 5,000-decision attempt, 335.4 seconds including the hold. Its metadata and checkpoint hash are in [`results/ttc_wp7_19h_video.json`](results/ttc_wp7_19h_video.json). It is separate from the ten-episode probe and from the earlier 3M-step clip.

The authorized absence-of-proven-success condition triggered a continuation: stage 8 (`btr_ttc_wp8`) started at 19:21:45 from the stage-seven final weights, with unchanged rewards and a 5,000-decision horizon, targeting 22:00. Its final results are recorded in the stage-eight section below. The recorded decision is [`results/ttc_stage7_extension_decision.json`](results/ttc_stage7_extension_decision.json); training-star count remains unknown because the running trainer did not record it. Full-route progress was accepted as an alternative stopping proxy, not as a collected-star claim.

### Stage 8: final authorized continuation

The stage started at 19:21:45 and training ended at 21:59:34 America/Sao_Paulo on 2026-11-09. The ten-episode final probe completed at 22:12:38. Its route-progress mean was **5.2%**, with a maximum of **6.7%**, 18–24 crossings, **5/10 deaths, 5/10 horizon endings and 0/10 star successes**. Evidence: [`results/ttc_probe_btr_ttc_wp8.json`](results/ttc_probe_btr_ttc_wp8.json).

The mean is lower than stage 7's 55.1% on the sampled final-checkpoint probes. Stage 8's peak logged recent training mean reached 55.7%, while the last periodic sample was 21.2% (77.80 episode return). Training-window means are not individual episode maxima or greedy validation. These observations do not isolate a cause: the stage kept the same recipe and horizon, but started a fresh optimizer/replay from transferred weights. No matched 5,000-versus-10,000-decision experiment was run.

The stage-seven checkpoint remains separate at `models/btr_ttc_wp7/final.pt`; the stage-eight run did not overwrite it. No further training beyond 22:00 was authorized or launched. Training-star counts remain unavailable, so zero validation stars must not be described as proof of zero training stars. The 19:00 video documents stage 7, not this stage-eight checkpoint.

### Plateau diagnosis and stall truncation

Stage 7 stopped at exactly **204 waypoints (arc 29,358.6) in all ten probe episodes**, and stage 8, started from it with the same recipe, collapsed (18–24 waypoints). Analysis of the stage-7 video trace (`results/ttc_wp7_now_3M_video.json`), training CSVs and probes found:

- At the plateau Mario climbs a pillar to height about +2,300, passes waypoint 204, does not find the next movement, drifts and falls to the starting floor.
- After the fall, **4,054 of 4,999 decisions (81%) were no-input**: waypoint reward pays only for raising the route high-water mark, so redoing the climb pays zero and idling is as good as anything else. There is no step, fall or stall penalty.
- Consequently most training episodes (4,800–5,000 decisions) and most replay contents were stationary, zero-reward frames; the difficult region received about 1,000 decisions per episode.
- Stage 8 training was stable for about 650,000 steps, then episode return fell from about 206 to 50–78 and the loss rose from about 0.003 to 0.15–0.27. The replay-content explanation is a **hypothesis consistent with these data, not proven**; optimizer and replay were also reset at each stage.

**Fix tested:** `--stall-steps 600` (`Mario64DSEnv(stall_steps=...)`) truncates the episode after 600 decisions without a new waypoint. The longest gap between progress increments in the successful climb was 89 decisions. Rewards and algorithm are unchanged. Run `btr_ttc_fix` restarted from `models/btr_ttc_wp7/final.pt` (not stage 8), 120 minutes, 5,000-decision horizon, 1.08M logged steps. Training did not collapse (return stayed 200–211, episodes about 1,600 decisions instead of about 5,000). The ten-episode probe, run **without** the stall cutoff (`results/ttc_probe_btr_ttc_fix.json`), reached **210–214 waypoints** (arc 30,183.9–30,588.4; maximum height about 2,600), versus 204 for stage 7; 8 episodes reached the horizon, 2 died at decision 1,124, **0 stars**. The gain is 6–10 waypoints, so the plateau persists: the fix removed the idling and the stage-8 instability, but the agent still does not learn the maneuver after the pillar. One run per setting and a non-deterministic emulator mean this is weak evidence. Further exploration (for example starting from intermediate route states) remains untested.

### Blocks after the stall fix: fall truncation and checkpoint selection (2026-11-10 to 2026-11-11)

All blocks below load policy weights from a single parent (optimizer, replay and update counter restart), train on the full `ds8` start only (no intermediate start states), use the same reward (+1 per waypoint, +100 star, no coins), horizon 5,000 and `--stall-steps 600`. Step and minute columns are the last periodic CSV sample, not exact final values. Every block was capped at 120 minutes. Probes use 10 episodes for blocks `fix`-`fall3` and 5 episodes per checkpoint for `s1` onward; waypoint counts are `Route.passed(0, route_s)` out of 370.

**Fall truncation** (`--fall-drop 1500`, added at `fall`): the episode ends when Mario drops more than 1,500 units below the highest point reached in that episode (the human route's own largest drop is about 516). Before it, the greedy policy fell and stayed idle until the horizon, because the ratcheted route progress pays nothing for redoing the climb. It is the only version of this rule that was implemented. It does not change where episodes start: the environment resets to the same full-start savestate.

**Checkpoint selection** (from `s1`, `scratch/ttc_driver2.py`, a local driver that is not part of the training recipe): the trainer saves a checkpoint every 250k steps plus `final.pt`; after each block each one is probed for 5 episodes and the best (highest median waypoints, ties by the worst episode) is carried to the next block, only if it beats its starting checkpoint's own score. The learning rate was also lowered from `1e-4` to `5e-5` at `s1`; this was a guess to reduce instability, and its effect is **not isolated**: no control block with `1e-4` and the same selection was run. The five-episode selection probe can favour a lucky checkpoint, so these medians are not a validation.

| Block / run | Parent weights | Last logged steps | Minutes | Waypoints / 370 (probe) | Deaths | Stars |
|---|---|---:|---:|---|---|---|
| `btr_ttc_fix` | stage 7 final | 1,080,000 | 119.6 | 210–214 (10 ep.) | 2/10 | 0 |
| `btr_ttc_fix2` | `fix` final | 1,040,010 | 119.9 | 169–215 (10 ep.) | 4/10 | 0 |
| `btr_ttc_fall` | `fix2` final | 980,010 | 119.1 | 227–228 (10 ep.) | 2/10 | 0 |
| `btr_ttc_fall2` | `fall` final | 1,020,000 | 118.0 | 261–298 (10 ep.) | 1/10 | 0 |
| `btr_ttc_fall3` | `fall2` final | 1,080,000 | 118.0 | 168, 204 (x9) (10 ep.) | 1/10 | 0 |
| `btr_ttc_s1` | `fall2` final (`fall3` discarded) | 1,060,005 | 118.9 | best checkpoint: 297-302 | 1/5 | 0 |
| `btr_ttc_s2` | `s1` step 1,000,005 | 1,140,000 | 118.1 | best checkpoint (250k): 330–337 | 0/5 | 0 |
| `btr_ttc_s3` | `s2` step 250,005 | 1,140,000 | 119.6 | final: 334–336 | 0/5 | 0 |
| `btr_ttc_s5` | `s3` final | 1,060,005 | 119.1 | best checkpoint (750k): 336–338; final 299–336 | 1/5 | 0 |
| `btr_ttc_s6` | `s5` step 750,000 | ~300,000 (aborted) | ~33 | no probe | – | – |
| `btr_ttc_s7` (`--fall-drop 800`) | `s5` step 750,000 | 1,100,010 | 118.5 | all checkpoints 158–171 (collapsed) | 10/25 over five checkpoints | 0 |
| `btr_ttc_s8` (`--fall-drop 1500` again) | `s5` step 750,000 | 960,000 | 118.8 | 250k: 301–341 (median 339); 750k: 336–339; final: 333–339; 500k: 188–204 | 2/5 (250k) | 0 |
| `btr_ttc_s9` | `s8` step 250,005 | 1,140,000 | 119.4 | 750k: 344, 344, 348, 348, 348; 250k: 308–336; 500k: 297–337; 1M: 227–296; final: 293–336 | 0/5 (750k) | 0 |
| `btr_ttc_s10` | `s9` step 750,000 | 1,140,000 | 119.7 | 1M: 340 (5/5); 500k: 336–340; 750k: 335–340; 250k: 91–102; final: 161–163 | 1/5 (750k) | 0 |
| `btr_ttc_s11` | `s9` step 750,000 | 1,140,000 | 119.0 | 500k: 299, 336, 337, 339, 350; final: 336–337; 250k: 296–303; 750k: 171 (5/5); 1M: 169–174 | 1/5 (500k) | 0 |
| `btr_ttc_s12` | `s9` step 750,000 | 1,140,000 | 119.2 | final: 297–338 (median 302); 750k: 297–308; 1M: 299–332; 500k: 174–265; 250k: 176 (5/5) | 0/5 | 0 |
| `btr_ttc_s13` | `s9` step 750,000 | 1,060,005 | 119.2 | 1M: 300–301; 750k: 297–301; 500k: 297–300; 250k: 261–302; final: 176–186 | 1/5 (1M) | 0 |
| `btr_ttc_s14` | `s9` step 750,000 | 1,000,005 | 118.9 | final: 340 (5/5); 1M: 339 (5/5); 750k: 297–336; 500k: 296–339; 250k: 272–296 | 2/5 (final) | 0 |
| `btr_ttc_s15` (4 h, `--max-minutes 240`) | `s9` step 750,000 | 1,760,010 | 238.4 | 250k: 294–300; 500k: 297–301; 750k: 296–299; 1M: 298 (5/5); 1.25M: 170, 170, 170, 300, 301; 1.5M: 297 (5/5); 1.75M: 297 (5/5); final: 152, 154, 163, 301, 338 | 0–4 per checkpoint | 0 |
| `btr_ttc_s16` (end-of-route starts, see below) | `s9` step 750,000 | 380,010 | 116.9 | 250k: 158–168 (median 164); final: 158–180 (median 161) | 1/5 (250k), 0/5 (final) | 0 |
| `btr_ttc_s17` (`ref13` actions, see below) | `s9` step 750,000 (extended to 13 actions) | 920,010 | 118.7 | 250k: 234–251; 500k: 266–297; 750k: 265–301; final: 170–323 (median 300) | 2/5 (500k), 1/5 (750k) | 0 |
| `btr_ttc_s18` (`ref13` + bursts, see below) | `s9` step 750,000 (extended to 13 actions) | 1,120,005 | 119.3 | 250k: 174-178; 500k: 81-84; 750k: 174; 1M: 176 (5/5); final: 174-176 | 0/5 each | 0 |
| `btr_ttc_s22` (`ref13` + transfer starts, see below) | `s9` step 750,000 (extended to 13 actions) | 1,120,005 | 119.9 | 250k: 79-137; 500k: 159-168; 750k: 158-168; 1M: 157-169; final: 160-176 (median 174) | 2/5 (1M), 4/5 (500k), 2/5 (final) | 0 |
| `btr_ttc_s23_aborted` (`ref13` + `route_potential`, stopped by hand, see below) | `s9` step 750,000 (extended to 13 actions) | 560,010 | 59.0 | 250k: 55 (3 episodes) | 0/3 | 0 |
| `btr_ttc_s24` (`ref13` + `route_progress`, see below) | `s9` step 750,000 (extended to 13 actions) | 800,010 | 116.8 | 250k: 92-110; 500k: 158-170; 750k: 169-170; final: 169-170 (median 170) | 1/5 (250k), 1/5 (500k), 4/5 (750k), 2/5 (final) | 0 |

Per-checkpoint probes of `fall3`, `s1`, `s2` and `s3` are in `results/ttc_probe_btr_ttc_<run>_*.json`. Within a block checkpoints vary widely: in `fall3` the 500k checkpoint reached 59–64 waypoints, the 750k one 267–297 and the final one 204; in `s3` the 750k checkpoint reached 98–170 while the final reached 334–336. The cause of this instability is **not identified**, so the final checkpoint of a block cannot be assumed to be its best.

Naming: the runs were named `btr_ttc_fall{n}` until `fall3` regressed, and `btr_ttc_s{n}` afterwards, because a second driver restarted its counter. The weight lineage is `stage 7 -> fix -> fix2 -> fall -> fall2 -> s1 -> s2 -> s3`; `models/btr_ttc_fall3` and the partial `btr_ttc_fall4` (killed right after it started) are not on it. A later block `btr_ttc_s4` was interrupted after about 47 minutes when the training process disappeared (cause unknown); it is also not on the lineage, and training continued from `s3/final` as `btr_ttc_s5`. `btr_ttc_s6` was stopped by hand at about 33 minutes so that a block could be restarted with a tighter fall cutoff; it is not on the lineage (`models/btr_ttc_s6_aborted`). That block, `btr_ttc_s7`, used `--fall-drop 800` (from `s5` step 750,000): every one of its checkpoints probed at 158–171 waypoints, far below the 336 it started from, and its training episodes fell to about 630 decisions (arc about 22,700, against about 43,000 in `s5`). The cause was not isolated (the single change was the cutoff, but this is one run); the cutoff went back to 1,500 and `btr_ttc_s8` restarts from the same `s5` step 750,000 checkpoint. After `s9` the weights carried forward stayed `btr_ttc_s9/step_750000` through `s10` to `s14`: no later checkpoint beat its five-episode score (median 348, minimum 344). `s10` to `s14` all started from it; `s14` was the most stable block (final and 1M checkpoints identical across five episodes at 340 and 339) but still below 344–348. A single 4 h block, `btr_ttc_s15` (`--max-minutes 240`, same recipe, from the same checkpoint), was then started to test whether restarting the optimizer and replay every 2 h matters. Result: no checkpoint of the 4 h block exceeded 301 waypoints except one episode at 338 (final); the eight saved checkpoints sit at 297–301 or collapse to ~170, so a single continuous 4 h run did not do better than the 2 h blocks (one run, one start point). Within these blocks the checkpoints again differ widely (for example 91–102 at 250k and 340 at 1M in `s10`; 171 at 750k and 337 at 500k in `s11`), and the cause is still not identified. Models, videos and these local drivers are not committed.

**Status (single-network blocks only; the two-network agent below does collect the star):** no star has been observed in any probe episode of these blocks. Best carried checkpoint so far: `btr_ttc_s9/step_750000` (344–348 of 370 waypoints in five probe episodes; the highest single episode is 350, in `s11`). The best five-episode probes reach 334–338 of 370 waypoints (about 90% of the route length by arc) and appear to stop there. Over `s2`, `s3` and `s5` no probe episode exceeded 338; in `s8` three episodes did (339, 339 and 341 at the 250k checkpoint, 339 at 750k and at final), so the maximum moved by up to 3 waypoints. In `s9` the 750k checkpoint reached 344, 344, 348, 348 and 348 (the first time every episode of a checkpoint passed 340), while the other four checkpoints of the same block stayed at 227–337. The `s8` medians (333–339) did not move beyond the earlier plateau, and the 250k checkpoint with the highest median also had two episodes at 301.

### Where the plateau is (trace and videos, 2026-11-11)

`scripts/trace_ttc.py` logged position per decision for three episodes of `btr_ttc_s3/final` (`results/ttc_trace_btr_ttc_s3_final.json`, 334–336 waypoints): the best route progress came at decisions 1,580, 1,610 and 1,656 (waypoints 330, 338 and 336), at heights 5,573–5,857 and 171–206 units from the nearest waypoint (the corridor is 250). Afterwards Mario left the route and fell to heights -2,430, -4,710 (the start floor) and 2,564, then stood still until the 800-decision idle cutoff of the trace. The human route stays near height 5,910 over waypoints 338–345. The agent reaches this point about 1,000 decisions faster than the 2,674-decision human run.

Watching the recordings of `s5/step_750000`, the user reports that Mario reaches the height of the clock hand and falls, and in one episode reaches the hand and falls because he keeps moving on it. The working hypothesis is therefore that the stall is the section where Mario has to stand on the moving hand. The object was not identified from RAM, and a few recorded episodes do not establish it. The recordings and the probe run without the training cutoffs, so the long idling after a fall seen there does not happen in training (stall 600 and fall cutoff 1,500 end the episode).

### Re-evaluation of `btr_ttc_s9/step_750000` (2026-11-12)

After `s10`, `s11` and `s12` failed to beat it, the carried checkpoint was probed again with fresh episodes (horizon 5,000, no training cutoffs; `results/ttc_reeval_s9_750k_*.json`): ten stochastic episodes gave 182, 336, 344, 344, 344, 348, 348, 348, 348, 348 waypoints (median 346; one episode ended by death, nine at the horizon), and one `--deterministic` episode gave 348. So the 344–348 of the selection probe holds up for nine of ten episodes; one episode stayed at 182, which the original five did not show. The five 348-waypoint episodes share the same maximum height (6,154.5), and the 344 ones share 6,113.0, so the agent is repeatedly stopping at the same two places, not at random ones. Their location and cause were not examined; the earlier hypothesis (the moving clock-hand section) is not tested by this data.

**User observation on the deterministic video of `btr_ttc_s9/step_750000` (2026-11-12):** the agent manages to stay on the clock hand and falls when it leaves it for the next platform. This replaces the earlier hypothesis that it cannot stay on the hand (from the `s5` recordings); the stall is the transfer from the hand to the next platform. This comes from watching one deterministic episode, not from RAM data or a trace of that checkpoint.

### Trace of `btr_ttc_s9/step_750000` and a block with end-of-route start states (2026-11-12)

**Trace** (`results/ttc_trace_btr_ttc_s9_750000_det.json`, one `--deterministic` episode, 2,083 decisions until the 400-decision idle cutoff): the best route progress is 50,226.5 arc length, at decision 1,683, position (1009.5, 5910.0, 947.9). Mario rides the hand at height 5,910 for the preceding decisions (decision 1,676: x 1150.5, z 772.3, same height) and moves along it to x about 811 (decision 1,692-1,696), then jumps (height 6,125), does not land on the next platform and falls to about 4,800, where he stands still. The human run in the same area goes from height 5,910 (decision 2,580, position 979.7, 5910.0, 737.8) to a platform at 6,081.7 (decision 2,590, 1181.1, 956.6). In this one episode the agent was therefore still on the hand but left it at a different place and in a different direction than the human did; this is one trace, not a statistic.

**Experiment: start states at the end of the route.** The user asked to try intermediate starts near the hand. `scripts/dense_human_states.py` replays the human run and saves a savestate every 10 decisions (the first version of that script replayed only the decision actions, not the recorded per-frame inputs, and produced wrong positions; it now uses `decision_inputs` and aborts when the replay diverges from the recording). `scripts/select_route_states.py` keeps the states whose position is inside the route corridor: 16 states, decisions 2,510 to 2,660, route arc length 48,574 to 53,246 (height 5,910 on the hand up to the final platform). `train_btr.py --start-states data/curriculum/ttc_end_valid --full-start-prob 0.5` starts half of the training episodes from the normal `ds8` start and half from one of these states (uniform); an episode that starts from a state is only paid for the route beyond that state, and all other settings of the recipe stay the same. The savestates are local (`data/curriculum/` is not tracked); the commands to regenerate them are the two scripts above with the human attempt `20261103-181832/attempt-000005`. Evaluation (probes, traces, videos) never uses these starts.

Result of the block `btr_ttc_s16` (from `s9` step 750,000, lr 5e-5, 120 minutes, 5,000-decision horizon, stall 600, fall cutoff 1,500): the training CSV shows the loss rising from 0.11 to 1.1-2.6 and the mean route arc length of the training episodes (which now includes the end starts) falling from 49,487 to 33,000-42,000; the block was slower (about 380,000 steps in 117 minutes, against about 1.0-1.2 million in the other 2-hour blocks), most likely because the episodes are shorter and every reset reloads a savestate (not measured). Probes from the normal start: `step_250005` reached 161, 161, 164, 165 and 168 waypoints (one death) and `final` 158, 161, 161, 165 and 180 waypoints, far below the 344-348 of the checkpoint it started from. No star. Per the user's instruction the next blocks were not run because the agent got worse. This is a single block with fewer steps than the others, so it shows that this variant (50% end starts, from `s9`) did not help in one block, not that end starts cannot help in general; no cause for the regression to 161-180 was identified.

### Does the action set limit the hand-to-platform jump? (2026-11-13, evaluation only)

The agent plays with `ref10` (None, eight directions, jump = the B button alone), taken from the coin-agent video this project follows. The human run was recorded with `compound12`, which has held combinations; at the transfer the human pressed up+left+B (decision 2,580, two decisions) and then held up+B for 12 decisions (2,582-2,593), a flight that rises from height 5,910 to 6,178 and lands on the next platform at 5,900 (position 1275, 1096). The comment in `src/env.py` records that up+B travels 148.8 units against 62.2 for "up, then B" (40 frames, measured on `ds8`).

Test (`scripts/search_ttc_jump.py`, results in `results/ttc_jump_search_*.json`): from the human savestate on the hand just before the transfer (decision 2,580, and also 2,570), 600 random action sequences of 28 decisions (each random action held 1-8 decisions), the same budget and generator for both action sets. A trial counts as success when the route arc length reached is at least 51,000 (the human is at 50,683 at decision 2,590 and 51,370 at 2,600) and Mario is still above height 5,800 at the end.

| Start | Action set | Success (>= 51,000) | >= 51,300 | >= 51,500 |
|---|---|---:|---:|---:|
| decision 2,580 | `ref10` | 2 / 600 | 0 | 0 |
| decision 2,580 | `compound12` | 149 / 600 | 89 | 55 |
| decision 2,570 | `ref10` | 1 / 600 | 0 | 0 |
| decision 2,570 | `compound12` | 37 / 600 | 13 | 2 |

Random sequences with the combined buttons find the transfer about 75 times (decision 2,580) and 37 times (decision 2,570) more often. The two `ref10` successes at 2,580 only just pass the threshold (51,206 and 51,209) and no `ref10` trial passes 51,300. This does **not** prove the transfer is impossible with `ref10`, and a random search is not a trained policy; the success criterion is mine, evaluated after 28 decisions. It is evidence that the missing combined jump is a likely cause of the stall at the hand, independent of the amount of training. It has not been tested by training.

**Implemented, not trained (2026-11-13): action set `ref13`.** `ref13` is `ref10` plus up+jump, up-left+jump and up-right+jump (held direction+jump combinations like the `legacy54`/`motor16` profiles of the Mario Galaxy project; note that its current agent uses `motor8-longjump-v1`, which has eight outputs and no composite action in the network: the environment wrapper remembers the last direction and applies it together with jump, `smg-rl/src/smg_rl/actions.py`. `ref13` is the explicit variant, not that carry mechanism). Its first ten indices are `ref10`'s, so `scripts/extend_btr.py` can extend a `ref10` network to it: each new action starts as a copy of the output row of up, up-left or up-right, with its bias lowered by 0.05, so a noise-free greedy policy keeps its actions (the dueling mean shifts every old action equally). Check: `btr_ttc_s9/step_750000` extended to 13 actions and run with `--deterministic` reproduces the 2,083-decision trace of the original network action for action (2,083 of 2,083 identical, best route arc length 50,226.5 in both, none of the new actions used; `results/ttc_trace_btr_ttc_s9_750000_ref13_det.json`). `train_btr.py --action-set ref13 --resume <ref10 checkpoint>` extends on load; `probe_ttc.py`, `trace_ttc.py` and `record_btr.py` pick the action set from the checkpoint. No run with `ref13` has been trained yet, so whether it removes the stall is **untested**.

**Result of the `ref13` block `btr_ttc_s17` (2026-11-14):** standard recipe (lr 5e-5, 120 minutes, 5,000-decision horizon, stall 600, fall cutoff 1,500, no start states), from `s9` step 750,000 extended to `ref13`. Probes from the normal start: 250k 234-251, 500k 266-297, 750k 265-301, final 170-323 waypoints (medians 236, 296, 300, 300), against 344-348 of the checkpoint it started from; no star. In the training log the share of decisions using one of the three new actions stayed at 0.00-0.14% (about 0 from 140k steps on), so **the agent did not learn to use the combined jumps in this block** and the block does not test whether they would remove the stall; it only shows that this one block, with the new actions at a slightly lower initial value, did not discover them. Its results resemble the other blocks that started from `s9` (297-301 at most checkpoints, as in `s12`, `s13` and `s15`).

**Forced-jump test on the current policy (2026-11-14, evaluation only).** `scripts/ttc_jump_override_test.py`: `btr_ttc_s9/step_750000` (extended to `ref13`, deterministic) plays from the full start; savestates are taken at decisions 1,640-1,700 (every 4, 16 states, around the end of the hand, where it reaches route arc length 50,226). From each state the first K decisions (2, 4, 8 or 12) are forced to one action and the policy then plays 400 more decisions; success = best route arc length >= 51,000 with Mario still above height 5,800 (`results/ttc_jump_override_s9_ref13.json`, 272 trials).

| Forced for K decisions | Trials | Success >= 51,000 | Best arc length |
|---|---:|---:|---:|
| `ref10` jump (B alone), K = 2/4/8/12 | 64 | 0 | 50,226.5 |
| up+jump | 64 | 4 (1 at K=4, 1 at K=8, 2 at K=12) | 52,648.5 |
| up-left+jump | 64 | 0 | 50,785.3 |
| up-right+jump | 64 | 0 | 52,002.0 |
| none (policy only) | 16 | 0 | 50,716.3 |

No star. So handing a constant forced combined jump to the current policy at the end of the hand does not produce the transfer in most states: up+jump gets 4 of 64 over the threshold and none beyond 52,650. This test is crude (one action held for K decisions, taken at fixed intervals, not aimed at the hand's position), unlike the human's sequence (up-left+jump for two decisions, then up+jump for twelve) and unlike the random search from the human state (149/600). It shows that the combined jump alone is not enough with this policy's takeoff positions; it does not show that the combined jump is unnecessary.

**Random search from the agent's own hand states (2026-11-14, evaluation only).** Same search as above (28 random decisions, each action held 1-8 decisions; success = arc length >= 51,000 and height > 5,800) but started from the 16 savestates of the deterministic `s9/750k` policy at decisions 1,640-1,700 (`results/ttc_jump_search_agent_states.json`; 250 trials per state with `ref13`, 100 with `ref10`). Totals: `ref13` 66 / 4,000 (1.65%), `ref10` 13 / 1,600 (0.8%); none reached 52,000 arc length (best 51,763 with `ref13`, 51,505 with `ref10`). The successes sit in states 1,668-1,692 only (the states before are too early and 1,696-1,700 are already after the agent's own takeoff and fall). Compared with the human takeoff state (decision 2,580: 149 / 600 = 25% with `compound12`), the agent's own states are far worse launch points, and the combined jumps only double a small rate. So in this test the missing combined jump is not the only obstacle: where and when Mario is on the hand when he tries to leave it also matters. This is a random search over 28-decision sequences from a handful of states, not a statement about what a trained policy could do.

**Longer random search from the agent's arrival at the hand (2026-11-14, evaluation only).** Same search with a 70-decision horizon and `ref13` from 11 savestates of the `s9/750k` policy at decisions 1,560-1,640 (every 8; 300 trials per state, 3,300 in total; `results/ttc_jump_search_agent_arrival.json`). Seven trials reached 51,000 arc length with Mario above height 5,800 (one at decision 1,624, five at 1,632, one at 1,640), none reached 52,000 and the best was 51,496. From the states at decisions 1,560-1,616 no trial passed 51,000 (best 50,790). So no random 70-decision sequence found a transfer from where this policy arrives at the hand, against 25% from the human takeoff state with the same kind of search. Uniformly random sequences are a weak search; this is evidence against an easy way out from those states, not proof that none exists. One untested idea for the difference: the agent reaches the hand at about decision 1,600 and the human at about 2,500, so the moving parts of the clock may be in a different phase; the experiment that would test it (the same search after different waiting times) has not been run.

**Waiting test and `ref13` from the human states (2026-11-14, evaluation only).** (1) Waiting: from the `s9/750k` savestate at decision 1,632 Mario waits W decisions with the no-op action (he rides the hand without falling; its position repeats every about 300 decisions: W = 0 and 600, and W = 20 and 320, give almost the same position) and then 250 random `ref13` sequences of 28 decisions are tried (`results/ttc_jump_wait_and_human_ref13.json`). Successes (arc length >= 51,000 and height > 5,800): W = 40: 12 / 250 (Mario at x 1212, z 670), W = 60: 8 / 250 (x 832, z 1105), and 0 / 250 for W = 0, 20, 80, 120, 160, 200, 240, 320, 400 and 600; the best arc length was 51,680. The successes are at the end of the hand, where the policy already reaches, and the same positions one period later (W = 320 for W = 20) do not help, so this test does not support the idea that the agent arrives at a wrong phase of the clock; waiting did not find a better launch than the policy already has. (2) `ref13` from the human takeoff states with the same 28-decision search: decision 2,580: 90 / 600 (15%; `ref10` 2 / 600, `compound12` 149 / 600), decision 2,570: 10 / 600 (`ref10` 1, `compound12` 37). So with a good launch state the three added actions recover about 60% (2,580) and 27% (2,570) of what `compound12` finds, and many times what `ref10` finds. Not tested, and consistent with these numbers: the human state is a better launch because Mario is already running toward the platform (the human held up for seven decisions before pressing the jump), while the policy's states on the hand have no run-up in that direction.

**Result of the `ref13` block with forced bursts, `btr_ttc_s18` (2026-11-14).** Same recipe as `s17` (from `s9` step 750,000 extended to `ref13`, lr 5e-5, 120 minutes, horizon 5,000, stall 600, fall cutoff 1,500, no start states) plus bursts of the new actions in the training environments: `--burst-prob 0.02 --burst-envs 5 --burst-min 4 --burst-max 12` (in 5 of the 15 environments, with probability 0.02 per decision a random one of up+jump, up-left+jump or up-right+jump is forced for 4-12 decisions; the replay stores the executed action). The new actions were executed in 20-43% of the decisions and the policy itself chose them in 12-40% (`policy_new_action_frac` in `results/btr_ttc_s18_train.csv`), against under 0.15% in `s17`, so the agent did learn to use them. The training mean route arc length stayed at 8,000-17,000 all block (30,000-43,000 in `s17`). Probes from the normal start: 250k 174-178, 500k 81-84, 750k 174 (5/5), 1M 176 (5/5), final 174-176 waypoints, against 344-348 of the starting checkpoint: a large regression, and the probe episodes end at the horizon with 0 deaths (the agent stops at the same early place). No star. Conclusion for this setup: the bursts made the agent adopt the new actions but it lost the policy it started from; they did not help the transfer. The cause of the collapse is not identified (candidates: the bursts act on one third of the environments, the new actions are used too often, or the extended head with a lower bias is a poor initial point), and none of these was tested separately.

**Result of `btr_ttc_s22` (2026-11-15): `ref13` with start states at the transfer, collapsed again.** Recipe: from `s9` step 750,000 extended to `ref13`, lr 5e-5, 120 minutes, horizon 5,000, stall 600 and fall cutoff 1,500 for episodes from the normal start; 50% of the episodes from one of ten human savestates at decisions 2,530-2,620 (`data/curriculum/ttc_transfer`: the hand end to the landing, none near the star), a stall limit of 150 decisions for those episodes (`--start-stall-steps 150`, added because in `s16` the end-start episodes could idle for 600 decisions), and bursts of the new actions (probability 0.05, held 4-12 decisions) only in those episodes (`--burst-on-start-states`). The policy chose the new actions in 5-25% of the decisions (forced share 2-5%). The training loss stayed at 3-6.6 (mean 3.6; 0.2-0.4 in the standard blocks) and probes from the normal start gave 250k 79-137, 500k 159-168, 750k 158-168, 1M 157-169 and final 160-176 waypoints against 344-348 at the start; no star. The three blocks that changed the training data a lot (`s16`, `s18`, `s22`) all ended at 157-180 waypoints, the same early plateau, while `s17` (new actions without bursts or start states) and the standard blocks (`s10`-`s20`) did not; so in this setup the changes that made the agent use the transfer data also broke the policy it started from. The cause is not identified; the high loss and the return to an early plateau suggest the value function was disturbed (the shorter episodes from the transfer states, the forced actions in the replay, or both), but none of these was isolated. The standard blocks `s19` and `s20` ended at 336-339, and `s21` was stopped by hand after 46 minutes (`models/btr_ttc_s21_aborted`, `results/btr_ttc_s21_aborted_train.csv`) when the switch to this block was decided.

**`btr_ttc_s23` (2026-11-15): `route_potential` reward, stopped by hand after 59 minutes.** The user suggested a continuous route reward (pay when approaching the next waypoint, not only when reaching it) as a fallback if `s22` failed. `Mario64DSEnv` got the mode `route_potential` (`train_btr.py --route-mode route_potential`): the reward of a decision is the change of the arc length of Mario's projection on the route in waypoint units (positive moving forward, negative moving back, a loop sums to zero; `route_best_s` still keeps the ratcheted maximum for the stall rule), and the star keeps +100. The block started from `s9` step 750,000 extended to `ref13`, same recipe as the standard blocks (lr 5e-5, horizon 5,000, stall 600, fall cutoff 1,500), without start states or bursts. The training mean route arc length dropped from 24,800 (first log) to 2,000-4,800 within 60,000-260,000 steps and recovered only to about 8,000 at 560,000 steps (45,000-48,000 in the standard blocks), the loss stayed at 0.4-1.0 and the new actions were never used (0.0%). The 250,000-step checkpoint was probed on three episodes from the normal start (`results/ttc_probe_btr_ttc_s23_aborted_step_250005.json`): 55 waypoints in each, against 344-348 at the start; the block was stopped there instead of finishing the 120 minutes (`models/btr_ttc_s23_aborted`, `results/btr_ttc_s23_aborted_train.csv`). A plausible reason, not tested: the negative reward for moving back makes the policy that had learned the waypoint recipe avoid the movements that go back along the route (such as waiting on the hand), but this was not isolated; `s24` below tested it.

**Result of `btr_ttc_s24` (2026-11-15): `route_progress` reward (continuous, no penalty for moving back), also collapsed.** The user asked to test the continuous reward without punishment, as the waypoint reward has none. `Mario64DSEnv` got the mode `route_progress` (`train_btr.py --route-mode route_progress`, test in `tests/test_human_route.py`): the same ratchet as the waypoint reward, paid continuously, so a decision that reaches a new best arc length on the route is paid `(s - route_best_s) / waypoint spacing` (waypoint units); moving back or covering ground already covered pays 0, and the star keeps +100. Recipe identical to `s23` otherwise: from `s9` step 750,000 extended to `ref13`, lr 5e-5, 120 minutes, horizon 5,000, stall 600, fall cutoff 1,500, no start states and no bursts. The training mean route arc length went from 8,100 (first log) down to 2,900-4,000 at 100,000-140,000 steps, rose to about 24,000 from 480,000 steps and stayed at 24,000-24,600 until the end (800,010 steps logged; 45,000-48,000 in the standard blocks); the loss was 0.21-1.69 (mean 0.82) and the new actions were chosen in at most 1.1% of the decisions. Probes from the normal start (5 episodes each, `results/ttc_probe_btr_ttc_s24_*.json`): 250k 92-110 waypoints, 500k 158-170, 750k 169-170 (4/5 died), final 169-170 (2/5 died), against 344-348 at the start; no star, so the driver kept `s9` step 750,000 and stopped by the no-worse rule. Without the penalty the policy did not fall as low as in `s23` (55 at 250k), but it ended on the same early plateau as `s16`, `s18` and `s22` (157-180 waypoints), so the negative reward for moving back is not the (only) cause of the collapse. What the four collapsed blocks share is that each changed the reward or the training data a lot relative to the `s9` recipe, and the policy lost what it had learned past about 170 waypoints and did not recover it in about 1M steps; the cause is **not identified**.

**Collapse diagnostics, 80,000 steps each (2026-11-15).** To test the reward and the learning rate without spending 2 hours per try, three short runs started from `s9` step 750,000 extended to `ref13` (same recipe as the blocks: 15 envs, horizon 5,000, stall 600, fall cutoff 1,500, no start states, no bursts), each stopped at 80,000 steps; the final checkpoint was probed on 3 episodes from the normal start (`results/btr_diag_*_train.csv`, `results/ttc_probe_btr_diag_*_final.json`; the driver `scratch/ttc_diag1.py` is local). One seed per run and 3 episodes per probe, so small differences are noise.

| Run | Reward, lr | Waypoints / 370 (3 episodes) | Training mean route arc at 20k / 40k / 60k / 80k steps |
|---|---|---|---|
| `btr_diag_wp` | waypoint (standard), 5e-5 | 204, 262, 263 (1 died) | no finished episode / 44,007 / 35,202 / 27,051 |
| `btr_diag_rp5` | `route_progress`, 5e-5 | 176, 178, 178 | 25,938 / 23,712 / 20,745 / 20,765 |
| `btr_diag_rp1` | `route_progress`, 1e-5 | 176, 176, 176 | no finished episode / 37,035 / 16,667 / 18,411 |

The parent scores 344-348 on the same probe. Readings: (1) the learning rate is not the cause of the `route_progress` plateau, since 1e-5 and 5e-5 end at the same 176-178 waypoints after 80,000 steps, and `s24` stayed at 169-170 for the following 720,000 steps; (2) the control with the standard reward also loses about 85 waypoints in its first 80,000 steps (262 median), consistent with `s17` (`ref13`, standard reward: 265-323 at the end of the block), so every block starts with a dip and the question is whether it recovers within the block; (3) the `route_progress` runs are stuck at waypoints 170-178, which lie at about x -1050 to -1290, y -452 to 297, z 1510-1640 of the route (the waypoints of the route rise in y from -452 to 297 between waypoints 170 and 178), and all collapsed blocks (`s16`, `s18`, `s22`, `s24`; `s23` stopped earlier) ended at 157-180 waypoints. Why the policy fails there was not traced, and why the dense reward leads to this plateau is **not identified**.

### Two-policy agent: main policy and transfer specialist (2026-11-15)

**Design.** `btr_ttc_s9/step_750000` plays from the normal `ds8` start until its route progress first reaches waypoint 340. In every episode where it gets there this happens at decision 1,629, with Mario on the hand at (1299, 5910, -500). From then on a second network, the *transfer specialist* (BTR, 13 actions of `ref13`, trained only from that point on), chooses the actions; its frame stack restarts from three zero frames plus the current one, as in its training episodes. Both act greedily with random quantile levels, as in the probes. This replaced further attempts to fine-tune `s9`, because every change of reward or data (`s16`, `s18`, `s22`, `s23`, `s24` and the diagnostics above) broke what `s9` already did, while a separate network has nothing to forget.

**What `s9` is like before the hand.** It reaches the hand almost always through the same states: 35 rollouts gave only 2-3 distinct positions at each of three offsets after waypoint 340 (105 savestates), and a random action of the main policy's set held 1-3 decisions with probability 0.002 or 0.005 per decision before the hand derailed it (only 1 of 72 noisy rollouts reached waypoint 340; the others ended at 3-337). Hence the specialist's start states cannot be diversified with noise and are the real hand-over states.

**Specialist training** (`scripts/train_btr.py`, `ref13`, 15 envs, lr 5e-5, +1 per waypoint, +100 for the star, forced bursts of the three new actions with probability 0.05 in the episodes that start from a savestate, `--full-start-prob 0`, the start states being listed in `--start-states`). Start states: 19 savestates on the hand from `s9`'s own path (decisions 1,629-1,719 after crossing, falling states removed; `scripts/make_ttc_handoff_states.py`), 10 human savestates at decisions 2,530-2,620, 27 human savestates at decisions 2,400-2,660 (every 10), and in the last run 19 human savestates every 5 decisions at 2,580-2,670 plus the `s9` states three times (113 files in all). Three runs, each continuing the previous one: `spec1` (45 min, from `s9` extended to `ref13`), `spec2` (60 min, from `spec1/final`), `spec3` (120 min, from `spec2` step 250,005). **`spec1` was trained, and its stars were counted, with the invalid star flag described under "Target star" above** (it reported 10 of 29 and 26 of 30 stars, all false), so only its non-star numbers mean anything: in a 10-episode composite test the specialist took over in 7, six of those landed on the platform after the hand and five reached waypoint 366 or more (three of them 370), none a star. `spec2` and `spec3` used the corrected success rule.

**Results with the corrected rule** (episodes from the exact hand-over savestate: 30 per checkpoint, 900-decision horizon, 5 seeds; "landed" = arc length >= 51,000 with height > 5,800, the platform after the hand):

| Checkpoint | Stars | Landed | Died |
|---|---|---|---|
| `spec2` step 250,005 | 5/30 | 30/30 | 25/30 |
| `spec2` final | 0/30 | 30/30 | 23/30 |
| `spec3` step 250,005 | 5/30 | 30/30 | 16/30 |
| `spec3` step 500,010 | 10/30 | 30/30 | 13/30 |
| `spec3` final | 11/30 | 30/30 | 15/30 |

(Per-checkpoint files `results/ttc_btr_ttc_spec3_handoff_*.json`; the `spec2` ones are `results/ttc_spec2_handoff_*.json`.) Everyone lands on the platform after the hand, which none of the single networks did; most of the failures come later (the three episodes inspected: one idled about 120 decisions on the landing platform and then died, one jumped past the star's platform and fell into the abyss, one picked up the star).

**Whole stage, from the normal start** (`scripts/eval_ttc_composite.py --main models/btr_ttc_s9/step_750000.pt --spec models/btr_ttc_spec3/final.pt --handoff-wp 340`; 20 episodes, seeds 41-45 with 4 episodes each, horizon 3,000 decisions; `results/ttc_composite_spec3_final_s*.json`): **6 stars in 20 episodes (30%)**, at decisions 2,043, 2,049, 2,065, 2,336, 2,348 and 2,940. The specialist took over in 12 of 20 episodes (always at decision 1,629), all 12 landed on the platform after the hand and 6 of those 12 collected the star; the other six ended at 360-361 waypoints (four died, two reached the horizon). In the 8 episodes without hand-over, `s9` itself stopped at waypoint 180 (3 episodes) or 336-337 (5) and never reached 340 within 3,000 decisions, so about 40% of the failures are in `s9`, before the specialist acts. The estimate is rough: one run of each network, 20 episodes, and the specialist was trained on states of `s9`'s nearly deterministic path, so it is not shown to work from other states. It is an agent made of two networks and a switching rule I chose (waypoint 340), not the single end-to-end policy the earlier blocks tried to produce.

**Check of the star.** The episode of seed 44 (episode 0, 2,049 decisions, hand-over at 1,629) was recorded with `scripts/record_ttc_composite.py` and reproduces the evaluation run exactly ([`videos/ttc_composite_star_small.mp4`](videos/ttc_composite_star_small.mp4)): the frame at decision 2,010 shows Mario in the star pose with the star above him, under the specialist, and the screen fades to black afterwards, as when the human run leaves the course. In the other agent episodes replayed from savestates the HUD also showed 71 stars at the pickup (the human run goes from 70 to 71).

**Hand-over when the main policy stalls (no training, 2026-11-16).** The same 20 episodes with a second hand-over rule (`--stall-handoff 150 --stall-min-wp 330`: the specialist also takes over when `s9` has reached waypoint 330 and gained none for 150 decisions) did not help: the rule fired in 6 episodes (at waypoints 335-337, decisions 1,746-1,871), none of them advanced (two died, four stayed at the same waypoint until the horizon) and the total was 5 of 20 (the difference from 6 comes from different random draws in the later episodes). The reason: the states where `s9` stalls short of the hand are not on the hand; the five most common of the 32 I saved are at height 3,770, about 2,000 below the hand, so Mario has already fallen from the approach to a lower platform and the specialist had never seen such states.

**Specialist `spec4` (2026-11-16).** 120 minutes from `spec3` final, same recipe, with 299 start states: the 113 of `spec3`, 154 states from the specialist's own rollouts (`scripts/make_ttc_spec_states.py`: 40 episodes from the hand-over savestate, a savestate every 20 decisions from decision 40; of the failed episodes it keeps the last 5 states before death, or 80 random states of those that ran to the horizon, and 19 states of episodes that ended in the star) and 32 states where `s9` stalls short of the hand (`make_ttc_handoff_states.py --stall-handoff`). Evaluation from the exact hand-over savestate (30 episodes per checkpoint, 900 decisions) and from the 32 stall states (one episode each):

| `spec4` checkpoint | Stars from the hand-over state | Died | Stars from the stall states |
|---|---|---|---|
| step 250,005 | 12/30 | 15 | 0/32 (median 294 waypoints) |
| step 500,010 | 8/30 | 1 | 0/32 (median 294) |
| step 750,000 | 29/30 | 0 | 0/32 (median 294) |
| final | 22/30 | 5 | 0/32 (median 294) |

In the 29 stars of the 750k checkpoint Mario ends near (2250, 6900, 2300) (the human run ends at (2262, 6886, 2347)), the course id is the one seen when the human run leaves the course, there is no death and most take about 290 decisions. The 750k checkpoint was picked out of four on this same test, so 29/30 is optimistic; the composite below uses new random draws. None of the checkpoints recovers from the stall states.

**Whole stage with `spec4` step 750,000** (`--main models/btr_ttc_s9/step_750000.pt --spec models/btr_ttc_spec4/step_750000.pt --handoff-wp 340`; 40 episodes, seeds 61-68 with 5 episodes each, horizon 3,000 decisions; `results/ttc_composite_spec4_750k_s*.json`): **22 stars in 40 episodes (55%)**, at decisions 1,908-2,471. The specialist took over in 22 episodes (always at decision 1,629) and collected the star in all 22. In the other 18 `s9` never reached waypoint 340: it stopped at 180-183 in 5 episodes and at 335-339 in 13 (the fall to the lower platform described above). So the remaining failures, 45% of the episodes, are in `s9` before the hand, and the specialist is not the limit any more. An episode with a star (seed 61, episode 0, 1,923 decisions) is in [`videos/ttc_composite_spec4_star_small.mp4`](videos/ttc_composite_spec4_star_small.mp4) and reproduces the evaluation run; the frame at decision 1,880 shows the star pose under the specialist. As before, this is one training run per network, and the specialist was trained on states of `s9`'s nearly deterministic path.

**Specialist `spec5` and the approach to the hand (2026-11-16).** 120 minutes from `spec4` step 750,000 with 504 start states: the 299 of `spec4` plus 205 states of `s9`'s own approach (rollouts from the first crossing of waypoint 325, decisions about 1,558-1,672, `make_ttc_handoff_states.py --handoff-wp 325`, falling states removed). The aim was to hand over earlier, before `s9` falls from the approach. From the exact hand-over state of waypoint 340 (30 episodes each): step 250,005 20/30 stars, 500,010 21/30, 750,000 30/30, 1,000,005 30/30, final 30/30. From the 48 crossing states of waypoint 325 (one episode each, the arrival states of `s9`'s own rollouts, 7 distinct positions): **0/48 for all five checkpoints**; for the final one 41 of the 48 episodes stay at waypoint 331 and most end in the abyss. So the specialist did not learn the approach (it was never trained there after `spec1`, and it forgot what `s9` knew) and the hand-over stays at waypoint 340.

**Fixed quantile levels for the main policy (2026-11-16).** By default both policies act with random quantile levels, as the probes do, and then `s9` follows slightly different paths and reaches waypoint 340 in only 22 of 40 episodes. With `--main-fixed-taus` only `s9` uses fixed quantile levels (a deterministic function of the observation), so its path to the hand is the same every time, as in `results/ttc_trace_btr_ttc_s9_750000_det.json` (waypoint 340 at decision 1,629), and the specialist keeps random levels. Composite with `spec5` final:

```bash
python scripts/eval_ttc_composite.py --main models/btr_ttc_s9/step_750000.pt --spec models/btr_ttc_spec5/final.pt     --handoff-wp 340 --main-fixed-taus --episodes 5 --seed 81 --max-steps 3000 --out results/ttc_composite_spec5_final_fixedmain_s81.json
```

40 episodes (seeds 81-88 with 5 episodes each, horizon 3,000 decisions; `results/ttc_composite_spec5_final_fixedmain_s*.json`): **39 stars in 40 episodes (97.5%; 95% Wilson interval about 87-100%)**. The hand-over happened at decision 1,629 in all 40, the stars came at decisions 1,897-1,993, and the one failure reached waypoint 370 and did not collect the star before the horizon. One episode with both policies fully deterministic (`--deterministic`) also ends in the star, at decision 1,900 (`results/ttc_composite_spec5_final_fulldet.json`). An episode (seed 81, episode 0, 1,904 decisions) is in [`videos/ttc_two_policy_star_small.mp4`](videos/ttc_two_policy_star_small.mp4) and reproduces the evaluation row; the frame at decision 1,865 shows the star pose under the specialist.

What the 97.5% is, and is not: the stage always starts from the same savestate and the emulator is deterministic, so a main policy with fixed quantile levels walks the same path every time and the number measures mainly the specialist from that one hand-over state (30/30 in the separate test); it is a property of this configuration (the same two networks with random levels in both policies reach 55%, with `spec4`, because `s9` falls before the hand in 45% of the episodes). It is one training run per network, the specialist was trained on states of that path, and the agent is two networks with a hand-over rule I chose (waypoint 340), not a single end-to-end policy. The weights are local and not in the repository (`models/btr_ttc_s9/step_750000.pt` and `models/btr_ttc_spec5/final.pt`, about 15 MB each).

### Single network distilled from the two (2026-11-16)

**Aim and method.** To merge the main policy and the specialist into one network, I distilled them (supervised, no reinforcement learning). `scripts/collect_distill_data.py` rolls out the two-network agent from the normal start and records, for every decision, the newest frame, which network was the teacher (the main policy before waypoint 340, the specialist after it) and that teacher's quantile values at 16 fixed quantile levels for all 13 actions (the 10-action main policy extended with the rows of the new actions, as in training). The frame stack is continuous: it is not restarted at the hand-over, because one network cannot know where the switch was. `scripts/train_distill.py` trains a 13-action network that starts as the main policy, with the loss MSE(student quantiles, teacher quantiles) + cross-entropy of softmax(mean quantile / T) against the teacher's greedy action (T half the median gap between the two best actions), AdamW, batch 128, on the CPU only (at idle priority, `scripts/lowprio.py`, because the GPU and most of the CPU were used by another job). Every 6th collected episode is held out for validation.

**Round 1** (85,254 decisions from 48 episodes, 12 of them with the main policy at fixed quantile levels and 36 with random ones; 76,081 decisions of the main policy and 9,173 of the specialist; 12 epochs, 53 minutes): agreement with the teacher's greedy action at the end 99.7% (training) and 96.7% (validation) on the main policy's states, 94.9% and 91.7% on the specialist's. **DAgger rounds** (`--student`): the student plays 42 episodes and every state it visits is labelled by the teacher of its phase (the phase is the route progress, as in the two-network agent), then it is trained again from the previous student with the new data added (6 epochs each).

| Student | Training decisions | Stars, 40 episodes, random quantile levels | Fixed quantile levels (1 episode) |
|---|---|---|---|
| round 1, epoch 5 | 85,254 | 12/20 | star, 1,927 decisions |
| **round 1, epoch 12** | 85,254 | 22/40 (55%): 16 stopped at waypoint 336, 2 reached 370 | star, 1,900 |
| round 2 (DAgger, all new states) | 166,135 | 4/40 (10%): 33 stopped at 336, 3 died | star, 1,900 |
| round 3 (DAgger without the episodes where the specialist never acted) | 137,399 | 26/40 (65%), 95% Wilson interval about 50-78%: 2 stopped at 336, 12 reached 370 | star, 1,899 |
| **round 4 (round 3 + searched demonstrations of the last jump)** | 137,399 + 35,003 searched | **38/40 (95%)**, 95% Wilson interval about 83-99%: 1 died at waypoint 364, 1 reached 370 | star, 1,900 |

Episodes start from the normal start, horizon 3,000 decisions, `scripts/probe_ttc.py` (`--deterministic` for the fixed levels); files `results/ttc_merged*_probe_*.json`. For comparison, the two networks with random levels in both reach 22/40 (55%, `spec4`), so the difference to round 3 is not significant.

**Why round 2 got worse (a hypothesis, not isolated).** In the 42 student episodes 15-18 stalled for up to 300 decisions in places such as waypoint 336, and all those states were labelled by the main policy `s9`, which off its own almost fixed path behaves badly (see the next paragraph). The student learned to reproduce the stall: 33 of 40 episodes stopped at 336 after round 2 against 16 after round 1, even though the agreement with the teachers on the validation set went up (97.9% and 95.0%), which only says the teacher was consistent. Round 3 removes the episodes in which the specialist never acted (`--filter-parts`) and the stalls at 336 fall to 2 of 40; the failures that remain are at the last jump (12 episodes reach the end of the route without the star).

**Round 4: a search for the last jump (2026-11-16).** After round 3, 12 of the 14 failures were at the end of the route: the student stands on the last platform at about (2340-2380, 6885, 2550-2580), 220 units past the spot where the human run picks the star up (2262, 6886, 2347), and jumps there without reaching it. The main policy cannot be the teacher there, and the specialist is not reliable off its own states (agreement 85-92%). So the teacher became a search from the student's own stuck states, run on the CPU at idle priority because of a shared machine (two processes; the emulator does about 31 decisions per second there and a savestate save+load takes 0.5 s, which rules out a tree search):
1. `scripts/collect_stuck_states.py`: the round-3 student plays 36 episodes with random quantile levels; when it has reached waypoint 360 and gained none for 100 decisions it saves a savestate and the real frame stack, and another 50 decisions later: 13 episodes got stuck, 26 savestates.
2. `scripts/search_final_jump.py`: from each savestate the specialist `spec5` tries 12 times, the attempts differing in the exploration added to its own choices (with probability eps per decision a random action of the 13, held 1-4 decisions; eps 0 to 0.2). An attempt counts only if the episode ends in the star. **180 of 312 attempts (58%) reached it and every state had at least 5 successes of 12**; by eps: 0: 4/52, 0.03: 21/52, 0.06: 34/52, 0.1: 40/52, 0.15: 39/52, 0.2: 42/52. The specialist alone, without added exploration, almost never solves these states; the exploration is what finds the jump. The 180 successful attempts are 35,003 labelled decisions (frames and executed actions).
3. Training (`scripts/train_distill.py --search-dir`): from the round-3 weights, 6 epochs (67 minutes, CPU), the same 137,399 distillation decisions as in round 3 plus, at every step, 64 searched decisions with a cross-entropy loss only (the executed action is the label; weight 1). Agreement with the held-out searched labels (held out by stuck-state episode) is only 63% because several actions work from the same state; agreement with the specialist on its validation set 91.4% and with the main policy 97.5%.

Evaluation of the last epoch (not picked among epochs): **38 stars in 40 episodes (95%, 95% Wilson interval about 83-99%)** with random quantile levels, star decisions 1,900-1,975 (median 1,909); the other two: one died at waypoint 364, one reached waypoint 370 and did not collect the star (`results/ttc_merged4_final_*.json`); with fixed quantile levels the episode ends in the star at decision 1,900. Against round 3 (26 of 40) the difference is clear: 12 failures at the last jump became 1. Limits as before: one run, the stuck states come from this line of networks' own rollouts, the evaluation starts from the same fixed start, and the start-timing test below confirms the same `k = 0` fragility on round 4.

**Limit: the agent works only from the exact start of the stage.** With k no-op decisions before the episode (`scripts/eval_noop_starts.py`, fixed quantile levels, k = 0..39, 40 episodes) the round-1 student reaches the star only for k = 0 (1 of 40; the others end at 1-17 waypoints, 34 of them dying); the round-4 student (`models/btr_ttc_merged4/final.pt`, `results/ttc_merged4_noop_0_39.json`, measured 2026-12-05) behaves the same — star only at k = 0 (1 of 40, 1,900 decisions), while all 39 episodes with k = 1..39 end at 1-7 waypoints (38 deaths, 1 horizon at k = 35); the main policy `s9` alone is the same (k = 0: 348 waypoints; k = 1, 2, 3, 4, 5, 6 and 8: dead within 2-7 waypoints; `results/ttc_s9_noop_*.json`). So the fragility comes from the original agent, not from the distillation: the clock mechanisms of the stage are time dependent and the policy follows an almost fixed trajectory. This was not tested for the two-network agent, where I would expect the same.

**Reproduce.** Weights (version 2) in the release [`ttc-single-network-v2`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/ttc-single-network-v2) (`btr_ttc_single_network_v2_final.pt` to `models/btr_ttc_single/final.pt`):

```bash
python scripts/probe_ttc.py --model models/btr_ttc_single/final.pt --episodes 1 --max-steps 3000 --deterministic   # star at decision 1,900
python scripts/record_ttc_composite.py --single models/btr_ttc_single/final.pt --single-fixed-taus --seed 0 --episode 0 --max-steps 3000 --out videos/ttc_single_network_star.mp4
```

One training line per round and one run of each; the 40-episode numbers are rough. The single network was distilled from rollouts of the networks above and is evaluated from the same fixed start.

### One continuous training from `s9`, without checkpoint selection (started 2026-12-03)

**Question (from the user).** Can a single training run finish the stage? The blocks after `s9` did not test this: `s10`-`s20` each restarted from the same `s9` step 750,000 with an empty replay and a new optimiser, and the checkpoint selection meant that no lineage that got worse was ever continued.

**Setup.** One run, `btr_ttc_s9_cont`, from the weights of `btr_ttc_s9/step_750000` with the standard recipe (15 envs, `ref10`, +1 per waypoint, +100 star, horizon 5,000, stall 600, fall cutoff 1,500, lr 5e-5, 30,000,000-step budget). No selection: it never goes back to an earlier checkpoint. The replay buffer and optimiser could not be taken from the `s9` block (they were not saved), so the run starts once with an empty replay, like every block did, and then never again: the trainer now keeps its complete state (`--state-dir`, networks, optimiser, replay, counters; `src/btr.py: save_training_state`, test in `tests/test_btr.py`), written every 250,000 steps, so a stop goes on with the same training (the environments start new episodes). Every 120 training minutes (a "block") all new checkpoints are probed (5 episodes from the normal start, horizon 5,000) while the training goes on; training episodes that end in the star are counted in the CSV (`stars`). The success rule is the corrected one (course exit). If the Mario Galaxy training of the same machine starts, the run saves its state and waits (local driver `scratch/ttc_cont_driver.py`).

**Limit (decided by the user on 2026-12-04, at 6.9M steps).** After block 6 the run was stable at about waypoint 177. At that point the training episodes all ended in almost the same place (standard deviation of the route arc 24 units between 6M and 6.9M steps, mean loss 0.009), the replay (the last 400,000 steps) held no experience beyond that point, and the noisy layers changed the greedy action in only 0.4-1.3% of states (measured on frames of earlier composite rollouts, in this run and in the parent alike). The run goes on to 10,000,000 steps and stops there if the mean route arc of the last 500,000 steps is still 27,000 or less (local script `scratch/ttc_cont_limit.py`).

**Outcome (stopped by the user on 2026-12-04 at 8,869,080 steps, before the 10M limit, after about 17.8 hours of training).** No episode ended in the star, in training or in the probes. The best the continuous run reached was waypoint 340 (blocks 3 and 4), below the 344-348 of its parent. It collapsed after about 4.38M steps (down to 34-36 waypoints at 4.75M), came back slowly to 203-210 at 8.25-8.5M, and was falling again when stopped (median 24 on the weights at the stop). So, in this one run with this recipe, training on without selection did not finish the stage and lost what the parent knew. This is one run and one seed: it does not show that no longer run or other recipe could do it. The complete training state is kept locally (`models/btr_ttc_s9_cont/state`, 2.7 GB, not in the repository), so this same run can be resumed.

**Results by block** (probes from the normal start, 5 episodes per checkpoint, random quantile levels; the parent `s9` step 750,000 scored 344-348; files `results/ttc_probe_btr_ttc_s9_cont_*.json` and `results/btr_ttc_s9_cont_train.csv`):

| Block (training minutes, up to step) | Waypoints by checkpoint (5 episodes; deaths) | Mean route arc of training episodes | Star episodes (training / probes) |
|---|---|---|---|
| 1 (0-120, 920,010) | 250k: 252, 254, 254, 297, 299 (2 died); 500k: 293-297 (0); 750k: 199, 298, 298, 335, 335 (1) | 36,857 (21,267-45,020) | 0 / 0 |
| 2 (120-240, 1,880,010) | 1M: 298, 335, 336, 337, 339 (2 died); 1.25M: 339 in all 5 (3); 1.5M: 164, 299, 299, 299, 303 (3); 1.75M: 339 in all 5 (2) | 44,007 (36,106-47,750) | 0 / 0 |
| 3 (240-360, 2,940,000) | 2M: 336-337 (0 died); 2.25M: 158, 340, 340, 340, 340 (0); 2.5M: 332-340 (3); 2.75M: 339-340 (2) | 47,148 (42,800-48,817) | 0 / 0 |
| 4 (360-480, 4,000,005) | 3M: 338-340 (2 died); 3.25M: 299 x4, 337 (1); 3.5M: 300 x4, 340 (0); 3.75M: 299 in all 5 (4); 4M: 260 in all 5 (5) | 44,836 (39,719-47,725) | 0 / 0 |
| 5 (480-600, 5,000,010) | 4.25M: 169, 169, 299, 335, 339 (2 died); 4.5M: 63 in all 5 (0); 4.75M: 34-36 (2); 5M: 171-176 (1) | 24,811 (7,978-46,376); collapse from about 4.38M, partial recovery after | 0 / 0 |
| 6 (600-720, 6,000,000) | 5.25M: 174-179 (1 died); 5.5M: 176-178 (0); 5.75M: 176-178 (0); 6M: 176-178 (2) | 24,567 (13,054-25,605), flat at about 25,600 | 0 / 0 |
| 7 (720-840, 7,020,000) | 6.25M: 176-178 (2 died); 6.5M: 179-180 (3); 6.75M: 176-178 (0); 7M: 181-182 (2) | 25,622 (25,532-26,134) | 0 / 0 |
| 8 (840-960, 8,000,010) | 7.25M: 182 in all 5 (0 died); 7.5M: 185 in all 5 (0); 7.75M: 182-183 (0); 8M: 182 x4, 199 (0) | 26,329 (22,528-27,561) | 0 / 0 |
| 9, partial (960-1,067, stopped at 8,869,080) | 8.25M: 203-209 (4 died); 8.5M: 203-210 (0); 8.75M: 189 x4, 204 (0); 8.87M (at the stop): 24, 24, 24, 25, 210 (1) | 26,103 (15,134-28,484) | 0 / 0 |

### BTR plasticity, exploration, and temporal-randomization experiment (`btr_ttc_plasticity_noop`, 2026-12-06 to 2026-12-08)

The continuous run `btr_ttc_s9_cont` exposed two failure modes of the baseline BTR implementation (`src/btr.py`) and one property of the `ds8` training setup:
1. **Exploration collapse**: `NoisyLinear` noise parameters decayed until noisy layers altered the greedy action in only 0.4–1.3% of states at 6.9M steps, homogenizing the 400k-step replay buffer.
2. **Plasticity loss / Q-instability**: the baseline `IQNNet` lacked normalization (`LayerNorm`) and periodic soft resets (*Shrink-and-Perturb*), both central to preventing collapse in long-horizon off-policy RL (Ash & Adams 2020; D'Oro et al. 2023; Lyle et al. 2023; Clark et al. 2024).
3. **Temporal fragility (`k = 0`)**: training exclusively from the exact `ds8` savestate allows a policy to rely on a single clock-phase trajectory that fails if delayed by even one no-op decision.

To address these mechanisms directly (all opt-in and backwards-compatible with existing checkpoints; unit-tested in `tests/test_btr.py`):
- **LayerNorm (`--layernorm`)**: adds `nn.LayerNorm` after the `ImpalaCNN` feature projection and inside both dueling IQN heads (`src/btr.py: IQNNet`); evaluators (`scripts/probe_ttc.py`, `scripts/eval_btr.py`, `scripts/eval_noop_starts.py`) auto-detect `use_layernorm` via `checkpoint_layernorm()`.
- **NoisyLinear sigma floor (`--sigma-min`) + epsilon floor (`--eps-floor`)**: enforces $|w_\sigma| \ge \sigma_{\min}/\sqrt{d_{\text{in}}}$ after each optimizer step (`NoisyLinear.clamp_sigma`) and optional uniform random action floor during training.
- **Shrink-and-Perturb periodic resets (`--reset-every`, `--reset-shrink`, `--reset-perturb`, `--reset-head-only`)**: periodically blends online and target weights toward fresh initialization ($w \leftarrow \alpha w + \beta w_{\text{init}}$) and clears AdamW moment buffers on reset layers (`BTRAgent.shrink_perturb`).
- **3D voxel visitation curiosity (`--explore-bonus`, `--explore-cell`)**: wires `Mario64DSEnv`'s existing count-based bonus $\beta / \sqrt{N(\text{voxel}(x,y,z))}$ (with free-fall guard) into `scripts/train_btr.py`.
- **Temporal phase randomization (`--noop-max`)**: on each `Mario64DSEnv.reset()`, advances $k \sim \text{Uniform}\{0, \dots, \text{noop\_max}\}$ no-op decisions before reading the initial observation and route anchor (`src/env.py`).
- **Online plasticity/exploration diagnostics (`--log-diagnostics`)**: logs `mean_sigma`, `dormant_frac` (Sokar et al. 2023 fraction of encoder features with mean $|\text{act}| \le 0.01 \times \text{layer mean}$), and `weight_norm` to the training CSV.

**Empirical run (`btr_ttc_plasticity_noop`, from scratch, no checkpoint selection, stopped by the user at 17,920,005 steps / 2,767.6 training minutes ≈ 46.1 h).** Trained in one continuous state (`models/btr_ttc_plasticity_noop/state`, local, resumable via `scratch/ttc_plasticity_driver.py`) with `ds8`, `ref13`, 15 envs, horizon 5,000, `--stall-steps 600`, `--fall-drop 1500`, `--layernorm`, `--eps-floor 0.01`, `--explore-bonus 0.05 --explore-cell 250`, and `--noop-max 39`, in two hyperparameter phases:
- **Phase 1 (Blocks 1–15, 0–1,800 min, up to 11,040,000 steps):** `--lr 1e-4`, `--sigma-min 0.1`, full-network `--reset-every 100000 --reset-shrink 0.8 --reset-perturb 0.2`.
- **Phase 2 (Blocks 16–22 + partial Block 23, 1,800–2,767.6 min, 11.04M–17.92M steps, resumed from exact state):** `--lr 5e-5`, `--sigma-min 0.05`, `--reset-every 200000 --reset-head-only` (preserving the CNN encoder); `eval_noop_starts.py` switched to `--blank-initial-stack` to match the `[0, 0, 0, frame_k]` initial stack produced by `Mario64DSEnv(noop_max=39)`.

| Milestone / Block (min, up to step) | Best 5-ep probe (`k = 0`, median / max wp) | Temporal sweep `noop(0..35)` (8 phases, median / values) | Mean train `route_s` (max) | `dormant_frac` |
|---|---|---|---|---|
| Block 1 (0–120, 620k) | `500k`: 17 / 17 | `500k`: **17.0** `[20, 17, 21, 17, 17, 17, 21, 17]` | 1,749 (3,441) | 0.000 |
| Block 3 (240–360, 1.88M) | `1.75M`: 59 / 64 | `1.75M`: **59.5** `[61, 61, 61, 25, 4, 60, 59, 32]` | 6,888 (8,727) | 0.000 |
| Block 6 (600–720, 3.92M) | `3.75M`: 101 / 112 | `3.75M`: **107.5** `[106, 61, 121, 109, 98, 113, 109, 65]` | 10,930 (12,974) | 0.000 |
| Block 8 (840–960, 5.64M) | `5.25M`: 144 / 169 | `5.5M`: 29.0 (transient dip, max 163) | 13,009 (16,062) | 0.000 |
| Block 12 (1320–1440, 8.50M) | `7.75M`: 176 / 182 | `8.5M`: **163.5** `[5, 177, 157, 176, 7, 176, 170, 97]` | 15,170 (18,045) | 0.000 |
| Block 15 (1680–1800, 11.04M; end Phase 1) | `10.5M`: 180 / 188 | `11M`: **175.0** `[182, 4, 2, 96, 178, 178, 172, 178]` | 15,356 (19,226) | 0.000 |
| Block 16 (1800–1920, 11.76M; start Phase 2) | `11.5M`: 161 / 180 | `11.75M`: **177.0** `[61, 177, 64, 199, 186, 177, 177, 177]` | 16,057 (20,982) | 0.000 |
| Block 19 (2160–2280, 14.32M) | `14.25M`: **183 / 204** | `14.25M`: **184.5** `[203, 178, 204, 192, 63, 177, 188, 181]` | 17,011 (**22,354**) | 0.000 |
| Block 20 (2280–2400, 15.30M) | `15M`: 181 / 200 (`14.75M` max 204) | `15.25M`: **182.0** `[177, 177, 182, 182, 177, 182, 203, 195]` | 16,749 (21,685) | 0.000 |
| Block 22 (2520–2640, 17.14M) | `16.25M`/`16.5M`: 182 / 203 | `17M`: **201.0** `[203, 202, 169, 170, 183, 203, 204, 200]` | **17,688** (21,941) | 0.000 |
| Block 23, partial (stopped at 17.92M / 2,767.6 min) | `17.5M`: 182 / 204 | not run (stopped on request) | peak return **161.56** | 0.000 |

*(Full CSV in `results/btr_ttc_plasticity_noop_train.csv`; per-checkpoint probes in `results/ttc_probe_btr_ttc_plasticity_noop_step_*.json` and noop sweeps in `results/ttc_noop_btr_ttc_plasticity_noop_step_*.json`.)*

**Resumed on 2026-12-08 at 17:30** (user request): the same training goes on from the saved state (step 17,939,025, replay full), with the same recipe; the table above ends at the stop and later blocks are reported below it as they close. The pause rule of the local driver now also covers the `orbit-rl-lab` training that shares the machine.

| Block (training minutes, up to step) | Probes: median waypoints (best episode) | No-op delays k=0..35 (median; per k) | Mean training route arc | Stars |
|---|---|---|---|---|
| 23 (2640-2760, 17,860,005) | 17.25M: 203 (208); 17.5M: 182 (203); 17.75M: 181 (203) | 181.5; 59, 108, 203, 64, 187, 183, 181, 182 | 17,286 | 0 |
| 24 (2760-2,902, stopped at 18,820,965) | 18M: 183 (204); 18.25M: 201 (210); 18.5M: 180 (183); 18.75M: 202 (204) | 184.5 (on 18.5M); 204, 64, 209, 204, 61, 187, 182, 139 | 17,671 | 0 |

**Stopped again on 2026-12-08 at 19:43** (user request) at step 18,820,965, after about 48 hours of training: no episode ever ended in the star. The best episode reached waypoint 210 of 370; the mean training route arc had almost stopped rising (about 17,300 between 15M and 17M steps, 17,500 between 17M and 19M). The state is kept locally (`models/btr_ttc_plasticity_noop/state`) and the run can be resumed.

**What this experiment established (and its limits):**
- **Plasticity collapse eliminated:** unlike `btr_ttc_s9_cont` (which collapsed at 4.38M steps and ended at 24 wp by 8.87M), this run ran **18.82M steps (~48 h, 1,253,334 updates)** with `dormant_frac = 0.000` on every logged row, bounded `weight_norm` (70.31 at stop), active `mean_sigma` (0.00769), and rising block-mean `route_s` through Block 22 (`17,688`; Block 24 `17,671`). Switching from full-network to `--reset-head-only` resets in Phase 2 eliminated the sharp post-reset drops at 800k and 1,000k updates.
- **Temporal fragility (`k = 0`) broken:** whereas `s9` and `merged4` die at **1–7 wp** for every `k >= 1`, `step_17000010.pt` reached a median of **201.0 wp** across all 8 clock phases (`k = 0, 5, ..., 35`), with every phase between **169 and 204 wp** (5 of 8 >= 200 wp), and `step_18500010.pt` reached **209 wp** at `k = 10`. A controlled diagnostic on `step_6750000.pt` also showed that apparent drops in Blocks 9–11 were an initial-stack mismatch artifact (`[0,0,0,frame_k]` median **148.0 wp** vs `[frame_{k-3}..frame_k]` median **47.0 wp**), while `noisy=False` vs `noisy=True` on `step_7500000.pt` (`results/diag_ttc_plasticity_7500k_noisy_vs_greedy.json`) gave `1.0` vs `3.5` median wp.
- **Remaining limit and diagnosis of the ~204–210 wp barrier:** **0 stars** in training or probes. Across Blocks 19–24 (~4.8M steps), the ceiling plateaued at **203–210 wp** (~57% of the route — the same mid-tower barrier where historical `wp7` and `s9_cont`'s recovery also stalled). A deterministic trace of `step_18250005.pt` (`results/ttc_trace_plasticity_18250k_det.json`, 1,180 decisions) shows Mario reaching **wp 203** (`y = 2,087.5` at decision 880), missing the ledge jump, and dropping ~750 units to `y = 1,339.6` (too small to trigger `--fall-drop 1500`), where he stalls until truncation. Solving the full 370-waypoint ascent with a single uninterrupted RL run remains open; one run and one seed.

#### Follow-up frontier curriculum runs (`btr_ttc_frontier_ep` and `btr_ttc_surgical`, 2026-12-19 to 2026-12-20)

To test whether self-generated Go-Explore frontier starts (no human demonstrations) break the ~204–210 wp barrier without catastrophic forgetting, `scripts/collect_frontier_states.py` collected 55 non-falling savestates at wp 180–204 from `step_18250005.pt` rollouts across 5 clock phases (`k = 5, 30, 32, 37, 38`, local `data/ttc_frontier_wp180_215`). Two 3-block runs (360 training minutes each, 50% canonical full starts with `--noop-max 39` + 50% frontier starts with `--start-stall-steps 250`, resumed from `step_18250005.pt` with `LayerNorm`, `lr=5e-5`, `--sigma-min 0.05`, `--reset-head-only` every 200k updates) were tested:
1. **`btr_ttc_frontier_ep`** (`--explore-episodic --explore-bonus 0.15 --explore-cell 200 --fall-drop 1500`, 3 blocks, up to 3,260,010 steps; `results/btr_ttc_frontier_ep_train.csv` and `results/ttc_*_btr_ttc_frontier_ep_*.json`).
2. **`btr_ttc_surgical`** (`--explore-bonus 0.0 --fall-drop 650`, 3 blocks, 1,800,000 steps; `results/btr_ttc_surgical_train.csv` and `results/ttc_*_btr_ttc_surgical_*.json`).

| Run (3 blocks, 0–360 min) | Best 5-ep probe (`k = 0`, median / max wp) | Best `noop(0..35)` (`--blank-initial-stack`, median / max wp) | Block-3 mean train `route_s` (max) | `dormant_frac` | Stars |
|---|---|---|---|---|---|
| `btr_ttc_frontier_ep` (`explore=0.15` episodic, `fall_drop=1500`) | `3.25M`: **204** / **205** `[174, 182, 204, 204, 205]` (0 died) | `2.75M`: **189.5** / **204** `[203, 203, 167, 75, 204, 64, 204, 176]` | 22,033 (26,304) | 0.000 | 0 |
| `btr_ttc_surgical` (`explore=0.0`, `fall_drop=650`) | `1.75M` / `final (1.805M)`: **176** / 176 | `1M`: **176.0** / 177 (`final`: 175.0 / **182** at `k=35`) | 21,572 (24,880) | 0.000 | 0 |

**Outcome:** neither frontier run crossed the **204–210 wp** barrier (0 stars in both; `btr_ttc_frontier_ep` final probes at `3.0M` and `3.25M` scored 168 and **204** median wp with 0 deaths at `3.25M`, and `btr_ttc_surgical` at stop `1,805,460` scored 176 median wp / 175.0 `noop` median). Unlike earlier `s9` fine-tunes, `LayerNorm` + 50/50 mixing prevented catastrophic forgetting of the full-start ascent (`dormant_frac = 0.000` throughout both runs). Tightening `--fall-drop` to `650` and removing the curiosity bonus (`btr_ttc_surgical`) regressed the ceiling from 204–205 wp to 176–182 wp (mirroring the earlier `--fall-drop 800` regression in `btr_ttc_s7`). Both training states remain saved locally.

### Optional melonDS DS (`x64` JIT) emulator backend (2026-12-26)

`py-desmume 0.0.9` is compiled with `CPU mode: Interpreter`. `src/melonds_backend.py` (ported from `mario-ds`) wraps the official `melondsds_libretro.dll` (melonDS DS 1.4.0, FreeBIOS, zero-copy 4 MiB ARM9 RAM, native `BGRX` framebuffer, in-memory `retro_unserialize` resets, raw 8 KiB `.sav` loading) behind the same `DeSmuME` duck-type interface (`--backend melonds` in `scripts/train_btr.py` and `Mario64DSEnv`). On `desmume`, `Mario64DSEnv` also mutes audio (`volume_set(0)`), disables the unused sub-screen layers (`disable_subscreen=True`), and converts `BGR2GRAY` directly from the zero-copy framebuffer.

**Generating native `.melonds` savestates (`tools/build_melonds_states.py`):**
DeSmuME `.ds1`–`.ds9` savestates are not binary-compatible with melonDS. `tools/build_melonds_states.py` builds native `<rom>.ds{1,2,3,8,9}.melonds` savestates directly inside `melonDS DS` from the local ROM and 70-star battery save (auto-extracting the raw 8 KiB `.sav` from `data/Desmume/Battery/*.dsv`), using SM64DS's own native level loader and restoring the original ARM9 opcodes before saving. All five tracks (`ds1` cid=11, `ds2` cid=5, `ds3` cid=3, `ds8` cid=14 at exact `[1470.0, -4710.0, 128.0]`, `ds9` cid=14 at exact `[2342.5, 6885.7, 2351.1]`) pass `Mario64DSEnv(backend="melonds")` reset, RAM verification, and stepping.

**Controlled 3D benchmark on `ds8` vs `ds8.melonds` (`tools/bench_emulators.py`, `frameskip=4`, `results/emulator_benchmark.json`):**
- **DeSmuME sub-screen-off parity:** **EXACT** bit-for-bit `obs_sha256` and `pos_3d` parity against `disable_subscreen=False` over 31 decisions on `ds8` (until death).
- **Throughput in the real 3D Tick Tock Clock scene (1w = 200 steps; 4w/8w = 120 steps/worker in `SubprocVecEnv`):**

| Configuration | Workers | Steps/s | Game FPS | Speedup vs DeSmuME (same workers) |
|---|---:|---:|---:|---:|
| `desmume_baseline_1w` (`ds8`, sub-screen on) | 1 | 19.88 | 79.53 | 1.00× |
| `desmume_opt_1w` (`ds8`, sub-screen off) | 1 | 22.54 | 90.17 | **1.13×** |
| `melonds_1w` (`ds8.melonds`, x64 JIT) | 1 | 25.00 | 99.99 | **1.26×** (1.11× vs opt) |
| **`desmume_opt_4w`** (`ds8`) | 4 | **117.74** | **470.96** | 1.00× |
| `melonds_4w` (`ds8.melonds`, x64 JIT) | 4 | 35.74 | 142.97 | 0.30× |
| **`desmume_opt_8w`** (`ds8`) | 8 | **152.98** | **611.90** | 1.00× |
| `melonds_8w` (`ds8.melonds`, x64 JIT) | 8 | 86.90 | 347.59 | 0.57× |

**Empirical conclusion (3D vs 2D):**
Unlike 2D `mario-ds` (where CPU emulation dominates and melonDS x64 JIT wins at all worker counts), SM64DS is dominated by 3D software rasterization. On `ds8` (Tick Tock Clock), `melonDS DS` is faster at 1 worker (`25.00` vs `22.54` / `19.88` steps/s), but DeSmuME with `disable_subscreen=True` scales better at 4–8 parallel workers (`152.98` vs `86.90` steps/s) because DeSmuME's `SoftRasterizer` is faster under multi-process 3D load and avoids melonDS's 19.2 MB `retro_unserialize` reset overhead. Keep `--backend desmume` (with `disable_subscreen=True`, now enabled by default) as the primary training and canonical evaluation backend; use `--backend melonds` for single-worker workloads or cross-emulator verification.

```powershell
# Phase 2 command (resumes from saved state):
.venv\Scripts\python.exe scripts/train_btr.py --run btr_ttc_plasticity_noop --tracks ds8 --action-set ref13 `
    --envs-per-track 15 --steps 30000000 --max-steps 5000 --stall-steps 600 --fall-drop 1500 --lr 5e-5 `
    --layernorm --sigma-min 0.05 --eps-floor 0.01 --reset-every 200000 --reset-shrink 0.8 --reset-perturb 0.2 `
    --reset-head-only --explore-bonus 0.05 --explore-cell 250 --noop-max 39 `
    --state-dir models/btr_ttc_plasticity_noop/state --state-every 250000
```

### Deterministic evaluation (2026-11-11)

Earlier versions of this README said the emulator is not deterministic. That was an assumption and it is wrong for the part that was tested: replaying 500 fixed random actions from the `ds8` savestate three times in the same process gave identical positions at every decision (`scratch/det_test.py`, local; only that 500-decision case was checked). The variation between greedy episodes comes from the policy: `BTRAgent.act` draws 16 random IQN quantile levels at every decision, even with `noisy=False`.

`BTRAgent.act(..., fixed_taus=True)` replaces them by the midpoints (i+0.5)/16, and `probe_ttc.py`, `record_btr.py` and `trace_ttc.py` take `--deterministic` for it. Training is unchanged. Check made: two separate processes, each running `btr_ttc_s5/step_750000` for 2 episodes of 2,200 decisions with `--deterministic`, produced four identical episodes (336 waypoints, max height 5,814.6, final height 3,810.5). The deterministic video `videos/ttc_s5_det.mp4` (local) is that episode. Under the default stochastic evaluation the same checkpoint gave 336, 336, 336, 336, 338 in the five-episode probe. Deterministic evaluation is one trajectory, not a distribution: a deterministic score can be better or worse than the stochastic median, and it does not replace several stochastic episodes when judging a checkpoint.


### Reproduce training, evaluation and video

Use the repository `.venv` interpreter on this machine. The recorded runtime and hashes in the consolidated JSON describe the environment used when stage 6 was evaluated; `requirements.txt` is a different dependency snapshot and must not be described as the exact environment of these runs. In particular, the observed runtime is Python 3.11.9, PyTorch 2.5.1+cu121, CUDA 12.1, NumPy 2.4.6, OpenCV 5.0.0.93, Gymnasium 1.2.3, Stable-Baselines3 2.8.0 and py-desmume 0.0.9, with an RTX 4070 Laptop GPU for training. These are provenance observations, not changes to the training recipe. Earlier stages did not save their own full runtime manifests.

```powershell
# From scratch: use a NEW run name to avoid overwriting existing checkpoints.
.venv\Scripts\python.exe scripts/train_btr.py --run ttc_reproduction --tracks ds8 --envs-per-track 15 --steps 30000000 --max-steps 5000 --max-minutes 120

# Stall-truncation continuation from the best stage (stage 7), as in btr_ttc_fix.
.venv\Scripts\python.exe scripts/train_btr.py --run btr_ttc_fix --tracks ds8 --envs-per-track 15 --steps 30000000 --max-steps 5000 --stall-steps 600 --max-minutes 120 --resume models/btr_ttc_wp7/final.pt

# Continue from stage 6 using the same loading mechanism; optimizer and replay restart.
.venv\Scripts\python.exe scripts/train_btr.py --run ttc_continuation --tracks ds8 --envs-per-track 15 --steps 30000000 --max-steps 5000 --max-minutes 120 --resume models/btr_ttc_wp6/final.pt

# Match the training horizon; the probe runs its policy on CPU.
.venv\Scripts\python.exe scripts/probe_ttc.py --model models/btr_ttc_wp6/final.pt --episodes 10 --max-steps 5000 --out results/ttc_probe_reproduction.json

# One complete attempt, including the agent's four input frames and chosen action.
.venv\Scripts\python.exe scripts/record_btr.py --model models/btr_ttc_wp6/final.pt --track ds8 --max-steps 5000 --attempts 1 --out videos/ttc_wp6.mp4

# Same, deterministic (fixed quantile levels): the episode repeats exactly.
.venv\Scripts\python.exe scripts/record_btr.py --model models/btr_ttc_wp6/final.pt --track ds8 --max-steps 5000 --attempts 1 --deterministic --out videos/ttc_wp6_det.mp4

# Per-decision position trace (see results/ttc_trace_btr_ttc_s3_final.json).
.venv\Scripts\python.exe scripts/trace_ttc.py --model models/btr_ttc_s3/final.pt --episodes 3 --out results/ttc_trace_btr_ttc_s3_final.json

# Optional compact playback copy (requires FFmpeg).
ffmpeg -i videos/ttc_wp6.mp4 -c:v libx264 -preset fast -crf 25 -pix_fmt yuv420p -movflags +faststart -an videos/ttc_wp6_small.mp4
```

The already recorded stage-5 clip is local at `videos/ttc_wp5_small.mp4`: one 5,000-decision attempt, 335.4 seconds including the final hold, about 20.5 MB. It survived to the horizon; it is not the ten-episode probe or a video of stage 6. Models, human recordings and these TTC videos are not uploaded by the result commits, and a clean clone cannot play a local-only video or load these checkpoints. Summary hashes identify local model bytes but do not distribute them.

### Continuation through 19:00 on 2026-11-09

After the stage-6 evaluation and this documentation update, stage 7 (`btr_ttc_wp7`) resumed from `models/btr_ttc_wp6/final.pt` with the same recipe, one continuous invocation and a wall-time budget ending near 19:00 America/Sao_Paulo. Reports are requested for 13:00, 15:00, 17:00 and 19:00. Reports describe the current training window; they are not fresh ten-episode evaluations unless an evaluation file exists. A final ten-episode probe runs after training stops, so its results may become available after 19:00. Stage 7 is now complete and included in the completed-stage tables above.

The user subsequently authorized a conditional continuation through **22:00**: after the 19:00 checkpoint video and ten-episode validation, start stage 8 from stage 7 only if no star success or full-route progress is recorded. Full-route progress is an alternative stopping criterion, not proof of collecting the star; route projection and star success use different checks. The stage-7 trainer did not record a per-episode star log, so absence of a recorded training success cannot certify zero training stars. The user explicitly accepted using absence of proven success, with the route proxy, for this decision. The local decision record is `results/ttc_stage7_extension_decision.json`, and the single-attempt checkpoint video is `videos/ttc_wp7_19h_small.mp4`. The extension ran, with a 21:00 progress report and the closing report after the final probe following 22:00. Recording and validation take time after 19:00; stage 8 starts only after the condition can be checked. Its optimizer and replay restart in the same way as the previous stage transfers.

Scripts and status files for the local time-budget runner are operational artifacts under ignored `scratch/` and `logs/`; the public Python commands above describe how to reproduce the training mechanism.

Earlier unsuccessful TTC attempts used length-scaled route rewards, initially with coins and then without them. Their evidence remains in `results/btr_ttc_route*_train.csv`, `results/btr_ttc_nocoin_train.csv` and the corresponding probe JSONs. Those rewards differ from the waypoint recipe, so their returns should not be compared directly. The QR-DQN route/curriculum/demonstration experiment is preserved in the historical section near the execution guide.

---

## 🎥 Historical dashboard of the PPO agent (optical-flow reward)

This section and the next one describe the earlier PPO agent `curriculum_flow25_r3_best`, not the
final agent above. One deterministic 1350-decision episode per track, recorded by
`scripts/record_dashboard.py` under the [`rust/`](rust/README.md) supervisor
(`--supervisor rust --parallel 3`). Every figure below is what the clip itself
displayed, and `tools/check_readme_numbers.py` re-derives each cell from
`videos/dashboard/dashboard_*.json` — including the $\times 2.5$ column, which is
recomputed from the logged weight-free flow sum rather than copied.

| Track | Steps survived | R at flow $\times 1.0$ (single recorded episode) | R re-priced at $\times 2.5$ | Fast-fall clamps (not falls) | Near-stationary decisions | Clip |
|---|---|---|---|---|---|---|
| `ds1` (Cool, Cool Mountain) | 1350 / 1350 | +131.77 | +369.94 | 2 | 695 | [dashboard_ds1.mp4](videos/dashboard/dashboard_ds1.mp4) — 90.0 s, 60 fps, policy on cpu |
| `ds2` (Peach Slide) | 1350 / 1350 | +329.92 | +865.29 | 1 | 226 | [dashboard_ds2.mp4](videos/dashboard/dashboard_ds2.mp4) — 90.0 s, 60 fps, policy on cpu |
| `ds3` (Monkey Slide) | 1350 / 1350 | +185.40 | +504.01 | 3 | 298 | [dashboard_ds3.mp4](videos/dashboard/dashboard_ds3.mp4) — 90.0 s, 60 fps, policy on cpu |

**Where the video is.** All three full clips live in
[`videos/dashboard/`](videos/dashboard) next to the JSON each run wrote about
itself (`dashboard_<track>.json`) and its per-decision trace
(`dashboard_<track>_trace.json`). The inline GIFs at the top of this file are of the final agent;
the GIF that used to show this PPO agent was replaced by them. GitHub strips `<video>`
from README markdown and serves repository `.mp4` as a download rather than a stream, which
is why the clips are inline GIFs; the links above open the real 90-second, 60 fps files.

**What "1350 / 1350" does and does not mean in the historical baseline.** In the original visual-only baseline environment, there was no finish-line detector: an episode ended either on the black-screen death or on the horizon, so surviving all 1350 decisions was the repo's original completion criterion, not a verified traversal. (The modern environment architecture now implements full 3D finish-line and star completion detection via RAM coordinates; see §"3D Proximity & RAM State Architecture"). The per-decision traces (`videos/dashboard/dashboard_*_trace.json`) make the difference visible — on `ds1` the agent is nearly stationary (speed below 0.5 track units in magnitude) for **695** of the 1350 decisions and gets zero forward flow for 585 of them, yet still scores +131.77, because the flow reward pays for sliding and the step cost is only 0.02. Most of those stationary decisions come after the finish: Mario drops into the end room at decision 605 and stands there until the horizon (see *Measured against the RAM finish line* below). The "fast-fall clamps" column counts entries of the RAM word `0x0217F760` into its $-75$ clamp, which happens on any long drop: on `ds1` the second one is the drop through the exit hole into the end room. They are not falls into the void; none of these runs falls below its course's `kill_y`.

### ⚠️ One checkpoint, two outcomes: `ds3` depends on the arithmetic

The same `curriculum_flow25_r3_best.zip`, same savestate, same deterministic
policy, with the torch device as the only variable
([`results/device_divergence.json`](results/device_divergence.json), measured
2026-10-12):

| Track | policy on cpu | policy on cuda | first divergent decision |
|---|---|---|---|
| `ds1` | 1350 steps, +131.77 | 1350 steps, +131.77 | none (identical action sequences) |
| `ds2` | 1350 steps, +329.92 | 1350 steps, +329.92 | none (identical action sequences) |
| `ds3` | **1350 steps, +185.40** | **218 steps, -3.06 (died)** | 33 |

On `ds3` the two arms part company at decision **33**, where the gap between the
top two action probabilities was **0.000325** — and the GPU trajectory ends in
the abyss at decision 218. So the published `ds3` benchmark is real and
reproducible, but only on the CPU instrument (which is what `src/eval.py` and
these recordings use); the checkpoint's competence on that track rests on a
three-in-ten-thousand margin, not on a robust racing line. `tools/probe_device_divergence.py`
re-runs all six arms.

The recordings, the traces and the supervisor's own parity report
([`results/supervisor_parity.json`](results/supervisor_parity.json): Python
22.2 s, Rust sequential 21.8 s, Rust `--parallel 3` 9.0 s → **2.42×**, 3/3 tracks
identical on 11 compared fields, over-budget worker killed at 12 s, ROM and
battery hashes unchanged) are all regenerable with:

```bash
python scripts/record_dashboard.py --supervisor rust --parallel 3
python tools/parity_supervisor.py --steps 40
python tools/probe_device_divergence.py
python tools/check_readme_numbers.py        # gate: prose must equal the artifacts
```

---

## 🎯 Objective
The objective is to **complete each stage**: reach the slide finish regions and collect the Tick Tock Clock star. The current slide agent uses 1,500 decisions, coin and finish rewards, and no progression reward. The current TTC agent uses 5,000 decisions, newly passed waypoints and a star reward. With frameskip 4 at 60 emulated frames per second, these horizons represent 100 s and about 333 s of game time; wall-clock throughput varies. The historical PPO slide agent used 1,350 decisions, and QR-DQN TTC v4 used 3,000. These configurations should not be mixed when comparing returns or survival.

---

## 🏆 Earlier benchmark (PPO, optical-flow reward): `ds1` and `ds2` finished, `ds3` not

> Historical. This is the state of the PPO agent before the final agent at the top of this file;
> the statements about `ds3` here and below were true of the methods they describe, and `ds3` was
> later finished by a different agent.

**`curriculum_flow25_r3_best.zip`** (PPO + NatureCNN, optical flow weight $\times 2.5$) — the first agent checkpoint in the project's history to survive the full 1350-decision horizon on all 3 slide tracks, corroborated by independent deterministic evaluation (9/9 full 90-second episodes). "Completed Steps" below means surviving the horizon; the finish-line check that follows shows that it reaches the end of `ds1` and `ds2` but not of `ds3`:

| Track | Reward (video, flow $\times 2.5$) | Completed Steps | Demonstration Video |
|---|---|---|---|
| `ds1` (Cool, Cool Mountain) | +369.94 | **1350 / 1350** | `videos/phase_ds1.mp4` |
| `ds2` (Peach Slide) | +865.29 | **1350 / 1350** | `videos/phase_ds2.mp4` |
| `ds3` (Monkey Slide) | +504.01 | **1350 / 1350** | `videos/phase_ds3.mp4` |

**Instrument.** Those numbers were produced with the policy evaluated on the
**CPU** — `src/eval.py` loads the checkpoint with SB3's default device handling,
and on this machine that detail decides `ds3`: the same weights on the GPU die at
decision 218 (see *One checkpoint, two outcomes* at the top). The three
deterministic evaluation episodes per track come out identical, so the published
mean is one trajectory replayed three times, and the dashboard recordings at the
top of this file reproduce each of these cells to the cent.

> **Measured against the RAM finish line (2026-11-04).** [`scripts/eval_finish_line.py`](scripts/eval_finish_line.py)
> replays the checkpoint deterministically on CPU (horizon 2000). The finish is
> the end area measured from each finish savestate (`TRACK_GOALS` `finish_region`
> in `src/ram_state.py`: the `ds1` end room, the `ds2` area past the checkered
> line, where the in-game timer stops); a death is a fall below the course's
> `kill_y`:
>
> | Track | Outcome | Falls below `kill_y` |
> |---|---|---|
> | `ds1` (Cool, Cool Mountain) | **finish** at decision 605 | 0 |
> | `ds2` (Peach Slide) | **finish** at decision 739 | 0 |
> | `ds3` (Monkey Slide) | not finished: stuck on a flat section at $Y = 7{,}179$ from decision ~140, closest 23,979.7 of 36,403.6 | 0 |
>
> **Two corrections to the 2026-11-03 version of this table**, which said `ds1`
> was not finished and that the policy died at decisions 66, 836 and 38 once
> falls ended the episode. (1) The finish was a 250-unit radius around one
> point; the `ds1` end room extends 1,046.6 units from it, and Mario stood in it
> 417.5 units away. (2) "RAM death" used the `0x0217F760` clamp, which fires on
> every long drop, including the drop through the `ds1` exit hole into the end
> room (decision 599) and drops on the slides themselves; in Tick Tock Clock the
> real fall off the start platform crosses `kill_y` on the same frame the clamp
> fires, so the position rule loses nothing. The environment now uses the
> position rule (`death_rule="position"`; `"struct"` reproduces the old one).
> Results: `results/finish_line_curriculum_flow25_r3_best.json`; dashboards under
> these rules: [`videos/dashboard_finish/`](videos/dashboard_finish).

To re-record the demonstration videos:
```bash
python scripts/record_phases.py --model models/curriculum_flow25_r3_best.zip
python scripts/record_dashboard.py --supervisor rust --parallel 3   # annotated 60 Hz
```

### 🏁 What the corrected finish line changed, and the `ds3` experiments that followed

| Controller | `ds1` | `ds2` | `ds3` |
|---|---|---|---|
| PPO `curriculum_flow25_r3_best` | finish at decision 605 | finish at decision 739 | horizon, closest 23,979.7 |
| world-model head `wm_mario64ds_mem` | finish at decision 657 | finish at decision 729 | horizon, closest 23,979.7 |
| PPO `curriculum_finish_r4_best` | falls at 374, closest 4,681.2 | finish at decision 627 | ended at 115 by the black-screen rule, closest 28,978.2 |

`curriculum_finish_r4` was fine-tuned from r3 (700k steps, horizon 2000,
progress reward and $+200$ at the finish) **under the old clamp rule**, so it
was punished for legitimate drops, and on the old 250-unit finish. Measured
with the corrected rules it finishes `ds2` faster but really falls on `ds1`
where r3 does not, so r3 remains the reference checkpoint. The historical
environment (black-screen death only) gives the same outcomes, except that it
detects r4's `ds1` fall 12 decisions later (386); see
[`results/finish_line_*.json`](results).

**`ds3` was the open problem for these methods**, and it was not about falling: every controller
reaches the same broad, nearly flat sandy section ($Y = 7{,}179$, from decision
~140) and wanders there, 20,000 units above the finish, without finding the way
on; braking before it ends there too. An automatic search without a human
([`scripts/explore_slide.py`](scripts/explore_slide.py): 48 policy rollouts with
random perturbations per stage, branched from savestates, keeping the furthest
point survived for 40 more decisions) left that section and brought the
distance from 26,368.5 to 14,592.8 in 4 stages, but along a dead end: the
surface ends at a skull sign at $Y pprox 193$ and all 48 branches of the next
3 stages fell into the void. Greedy distance to a finish 20,000 units below is
not a reliable guide on this course.

Training more, with an exploration bonus instead of the distance reward, did
not find another way either (`ds3_explore_r5`, 2026-11-04): 600k steps from r3
on `ds3` only, flow 0, no distance reward, $+500$ at the finish, a count-based
bonus $1/\sqrt{N}$ per 400-unit cell (none in free fall, which otherwise paid
falls through the void as exploration), checkpoints every ~100k. No checkpoint
finished; greedy on CPU they reached at best 15,237.1 from the finish, at ~599k
steps, along the same dead-end route, before dying at decision 399, and the
final model stays on the flat section (closest 23,999.8)
([`results/ds3_explore_r5_checkpoints.json`](results/ds3_explore_r5_checkpoints.json)).
**Following the coins.** The course's coins trace its path, and the coin
counter is now read from RAM (`0x02098998`, the only word matching the HUD over
a `ds3` run; `ram_coin_reward` in the env, `--coin-reward` in `train_curriculum`).
The same search scored by coins collected instead of distance
([`results/ds3_searches.json`](results/ds3_searches.json)) went from 15 coins to
at most 21, and the frames show why it stops: at that point a red arrow points
right, to a wooden plank path carrying coins, while Mario stays on the sand
beside it and drifts towards the skull. From there every rollout died (96 of 96
per stage, also with random actions held up to 30 decisions and with combined
direction+jump actions). The coins mark the way; neither the policy nor random
perturbations of it get onto that path.

**Systematic move sweeps** ([`scripts/sweep_moves.py`](scripts/sweep_moves.py),
[`results/ds3_sweeps.json`](results/ds3_sweeps.json)) then tried every held
action and every turn-then-jump/run pair from savestates just before each such
spot, followed by the policy. At the arrow, 2 of 1,728 openings survive, both
"up+right for 16 decisions, then B": that is the way onto the plank path. From
there the coin search and two more sweeps followed the coins to 36 and to
4,517.3 units from the finish, where a narrow path ends above a shaft; no
attempt survives it (0 of 2,160, 0 of 1,728 and 0 of 2,160), nor any of 90 long
jumps (R+B while running, which the action sets lack). The falls there are real:
Mario drops below $Y = -18{,}000$ and the game respawns him with the coin count
reset. For these methods `ds3` was therefore still not finished, and the remaining obstacle was
this one gap.

**Is the gap just a matter of training?** Frames show the sandy path ending at
a brick tower with a dark doorway; Mario arrives airborne at full speed, passes
beside the doorway and falls along the tower; braking for up to 16 decisions
does not stop him on the slope. Training PPO from r3 only from 8 savestates
just before it (decisions 690-720 of the found route; 200k steps, about 5,373
episodes, coin reward and $+500$ at the finish,
[`results/ds3_gap_training.json`](results/ds3_gap_training.json)) did not
learn it: training episodes kept averaging 32.9-40.6 decisions with return
$-99.0$ to $-97.6$, and r3 and every checkpoint fall from all 8 savestates
(0/8). Together with the sweeps, that is more than 11,000 attempts from right
before the gap without one success. This is *inconclusive* about longer
training, not evidence against it: 200k steps is small for a problem where the
sweep found the passing opening in 2 of 1,728 tries.

**Can the agent reach the gap on its own, from coins alone?** Not yet
(`ds3_coins_r7`, [`results/ds3_coins_r7.json`](results/ds3_coins_r7.json)).
r3 was expanded to the 12 compound actions (all weights kept; legacy logits
identical to $1.9 	imes 10^{-6}$) and trained 1M steps from the `ds3` start
only, with $+1$ per coin read from RAM, $+500$ for reaching the gap
(radius 600 around 6,432 / -11,263 / -11,499), no distance reward. No
checkpoint reached it: the greedy final model collects $+12$ coins and gets to
14,794.7 from the gap goal before falling (the skull route), the checkpoint
chosen by evaluation stays on the flat section (23,041.6), and none of 11
sampled episodes of the final model came closer than 13,968.1; the plank path
after the red arrow was never entered. The searches reached it with scripted
moves, so what the agent lacks is exploration of that one manoeuvre. 1M steps is
a small budget (comparable work uses tens to hundreds of millions), so this
does not show that longer training would fail.

**Longer, with the route as start states (`ds3_route_r8`, PPO, 3M steps,
[`results/ds3_route_r8.json`](results/ds3_route_r8.json)).** Continued from
the coin-only model, with 75% of the episodes reset to one of 49 savestates along
the found route (decisions 0-720), same rewards. Twelve checkpoints (every 250k
steps) and the final model were evaluated greedy from the four savestates just
before the red arrow (decisions 300-345) and from the start. The arrow was
passed in 1 of 52 arrow-state evaluations: the 500k-step checkpoint, from the
decision-345 savestate, reached the gap goal (550 from its centre, +10 coins);
the same savestate failed at every later checkpoint and the other three never
passed. From the real start no checkpoint passed the arrow; the closest was
14,951.9 from the goal (final model), along the skull route that the policy
converged to instead of the planks.

**The same with QR-DQN + IMPALA (`qrdqn_ds3_route`, 1M steps,
[`results/qrdqn_ds3_route.json`](results/qrdqn_ds3_route.json)).** Same
savestates and rewards, plus the found route as a replay demonstration (717
decisions, 10 copies at the start and one more every 10k steps, about 7% of the
buffer) and exploration that holds a random action for up to 16 decisions.
Evaluated every 100k steps: no checkpoint reached the gap goal from any of the
four arrow savestates (0 of 40). The best was the 100k checkpoint from the
decision-345 savestate: +12 coins and 7,537.1 from the goal before dying at
decision 426, the closest of any non-passing run, but it was not repeated from
200k to 1M steps. From the start the arrow was not passed either; the closest
was 15,658.4 (800k), by the skull route. Neither algorithm has learned the
manoeuvre, although the demonstration contains it.

**Cloning the demonstration (`scripts/clone_demo.py`,
[`results/ds3_bc_demo.json`](results/ds3_bc_demo.json)).** Cross-entropy on the
demonstrated action (1,481 samples: the continuous replay plus the next 16
decisions from each of the 49 route savestates), PPO network of the 12-action
policy, 60 epochs (train accuracy 0.999). The clone passes the red arrow and the
planks: from the real start it follows the route for 671 decisions, collects 21
coins and gets to 5,137.6 from the gap goal, the first agent to pass the arrow
from the start; from each of the four arrow savestates it ends at the same place
(decision 671 of the route). It still dies there, 46 decisions short of the goal
(0 of 4 reach it; 12 of 49 route savestates do, those after decision 671), and
it is not robust: with 3-8 random actions before it takes over, 0 of 20 runs
reach the goal. It reproduces one trajectory; it has not learned the course.

**Is an image-based "coin centred on screen" reward usable on `ds3`?**
`scripts/probe_coin_detector.py`
([`results/ds3_coin_detector.json`](results/ds3_coin_detector.json), overlay in
[`results/ds3_coin_detector.png`](results/ds3_coin_detector.png)) replays the found
route (2,868 frames, 28 collection events by the RAM coin counter) and compares four
colour detectors with it. Every variant sees a blob before each collection (28 of
28), so recall is not the problem. The signal is: the original yellow mask is
positive in every frame because of the HUD coin icon, with the HUD masked it is still
positive in 94.6% of frames (sand and wooden planks sit next to yellow in hue), and
the strictest variant (round blobs only) fires in 25.2% of frames but typically only
at the last frames before a collection (median lead 0 frames, 75th percentile 6),
which is no better than the collection reward itself. The coins of the plank path at
the red arrow are small and olive-coloured on the sand and are mostly missed by it.
A colour detector is therefore not a reliable long-range "coin ahead" signal here.

**Template matching instead of colour**
(`scripts/probe_coin_template.py`, [`results/ds3_coin_template.json`](results/ds3_coin_template.json),
[`results/ds3_coin_template_game.json`](results/ds3_coin_template_game.json)) on the same
2,868 frames. With the coin picture of `images/coins.png` at eight scales, the score
threshold trades recall for noise: at 0.6 it is positive in 97.6% of frames, at 0.7 in 60.7%
with a median lead of 6 frames, at 0.8 it finds 2 of 28 collections. With templates cropped from the game itself
(training on 14 collection events, scoring the other 14) all 14 are found at 0.6, 0.7 and 0.8,
but the detector is positive in 100.0%, 96.4% and 56.2% of frames, and at 0.8 the median lead
is 4 frames. The image detectors find the coins but do not say which one to go for, so no
image-based coin signal was usable on `ds3`.

**PPO fine-tune of the clone** (`scripts/run_ds3_finetune.sh`,
[`results/ds3_finetune.json`](results/ds3_finetune.json)): value-head warm-up for 100k steps
with the policy frozen, then 700k steps at learning rate 1e-5, `target_kl` 0.02, clip 0.1, no
entropy bonus, resets on route and arrow savestates. After the warm-up the agent is the clone (dies at decision 671,
0 of 4 arrow states reach the goal). Once the policy updates it gets worse: at 800k steps it
dies after 210 decisions from the real start with 5 coins, 0 of 4 arrow states reach the goal
and 2 of 4 hard-spot states do. PPO did not improve the clone.

**Dive search for the finish** (`scripts/dive_search.py`, `scripts/dive_refine.py`,
[`results/dive_b.json`](results/dive_b.json), [`results/dive_refine_285.json`](results/dive_refine_285.json)):
the earlier searches kept only branches that survive, so they could not find a dive that
passes the finish and then falls. This one shoots random rollouts (an action held 1 to 20
decisions, 250 decisions) from each of the 49 route savestates, 150 each (7,350 in
all), with no survival requirement, and records the closest approach to the finish. None enters the finish
region (0 of 7,350). The closest approach from the plank path (decisions 600-720) is
4,264.8; from the decisions around the red arrow (285-345) it is 2,833.7, along a dive off the
track. Refining that dive (480 rollouts per stage) stops at 3,412.1: Mario is put back at
the start of the slide once he falls below $Y \approx -11{,}000$ there, above the finish height ($Y = -13{,}646$),
so the finish cannot be reached by diving from that side. No finish was found by search.

A human run of `ds3` was later recorded (`record-ds3.bat`, [`docs/HUMAN_RECORDING.md`](docs/HUMAN_RECORDING.md); the
recorder also accepts the slide finish as a completed run) and turned into the route
[`config/routes/ds3_human_v1.json`](config/routes/ds3_human_v1.json) (690 waypoints, 103,168.5 units long, a height
change of $-26{,}234.0$), with
`python scripts/prepare_human_route.py <attempt> --out config/routes/ds3_human_v1.json --checkpoint-dir data/curriculum/ds3_human_v1`.

```bash
python scripts/eval_finish_line.py --controller ppo --model models/curriculum_flow25_r3_best.zip --max-steps 2000
python scripts/eval_finish_line.py --controller mem --model models/wm_mario64ds_mem.pt --max-steps 2000
python scripts/record_dashboard.py --model models/curriculum_flow25_r3_best.zip --tracks ds1,ds2,ds3 \
    --max-steps 2000 --use-ram-death --dist-reward --out-dir videos/dashboard_finish
```

### 📦 Model assets (a clean clone does not contain them)

The checkpoints are large and are **not committed**; the commands above expect
them under `models/`. The versioned contract for the historical assets it enumerates (role, size,
SHA256) is [models/ASSETS.json](models/ASSETS.json), documented in
[docs/MODEL_ZOO.md](docs/MODEL_ZOO.md). It does not enumerate the BTR slide or TTC checkpoints, and does not establish that those weights are publicly downloadable. The exception is the two-network TTC agent: its two weight files are assets of the GitHub release [`ttc-two-network-v1`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/ttc-two-network-v1) with SHA256 sums (`btr_ttc_s9_step_750000.pt` goes to `models/btr_ttc_s9/step_750000.pt` and `btr_ttc_spec5_final.pt` to `models/btr_ttc_spec5/final.pt`); the downloaded files were checked against the sums and reproduce the fully deterministic episode of the evaluation. The single network distilled from them is the asset of the release [`ttc-single-network-v2`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/ttc-single-network-v2) (`btr_ttc_single_network_v2_final.pt`, 15 MB, to `models/btr_ttc_single/final.pt`; the earlier version, before the last-jump correction, is in `ttc-single-network-v1`), checked against its SHA256 and reproducing its deterministic episode. Train missing models with the appropriate commands, or obtain matching bytes from their owner, then verify the assets covered by the manifest:

```bash
python tools/verify_assets.py             # report present / missing / hash mismatch
python tools/verify_assets.py --require   # fail when a required asset is absent
```

The same applies to the world-model bundles and the base replay buffer. The
experiment artifacts and their known provenance gaps are listed in
[results/MANIFEST.md](results/MANIFEST.md).

---

## 🧭 Historical PPO analysis and hypotheses

The earlier PPO development addressed the following failure modes. Its criterion was survival to the horizon, not verified completion of all three slides. These sequential changes were not a factorial ablation and do not establish a complete causal explanation for either the PPO or BTR results.

**1. The coin tracking reward was structurally defective (legacy BGR bug).**
The internal display buffer exported by `py-desmume` is structured as **BGR(X)**, rather than RGBX as initially assumed. Applying OpenCV's `COLOR_RGB2HSV` conversion directly to BGR data caused a phase rotation of the hue channel ($H \to 120 - H$). Consequently, the yellow color mask ($H \in [15, 40]$) filtered for **cyan** features ($H \approx 90 \to 30$), entirely missing actual gold coins ($H \approx 25 \to 95$). **All historical convergence was carried solely by optical flow** (see §"Color Representation Bug" below).

**2. Naive coin reward correction triggered severe reward hacking.**
Once the BGR ordering was corrected, the yellow HSV mask began registering high-confidence false positives on the **checkered floor** (bottom image slice) and the **flower-textured side walls** (which pulled the agent toward the outer left edge). The agent maximized return by centering noise features instead of navigating. Fix: **image-based coin reward disabled by default** (`coin_reward_enabled=False`). This differs from the RAM coin reward used by the later BTR slide agent.

**3. Low optical flow weighting ($\times 0.5$) failed to counteract terminal death penalties.**
Without the accidental heuristic baseline of the legacy coin detector, **fresh policy initializations degraded rapidly** (mean episode reward shifted from $-73.9$ to $-89.3$, terminal death occurred within $\sim 55\text{--}119$ steps, with 0 timeouts). In stochastic rollouts where policy exploratory entropy leads to falls, dense forward momentum reward must dominate the $-100.0$ abyss penalty. Fix: **`flow_weight=2.5`** (shifting policies from collapsing at step $\sim 90$ to full survival on `ds1` at 1350/1350).

**4. Camping behavior and horizon truncation.**
Given survival-only incentives, policies converged to safe non-sliding plateaus on `ds3` (idling indefinitely without forward progression). Furthermore, a 30s horizon (450 steps) truncated episodes prior to track completion. Fixes: Fixed temporal cost **`step_penalty=0.02` per step** (idling incurs $\sim -27.0$ across 1350 steps, incentivizing rapid progression) and extending the horizon to **`max_steps=1350` (90s)**.

**5. Multi-track interference resolved via alternating curriculum.**
Simultaneous multi-task training across all three tracks at high learning rates ($\eta = 3 \times 10^{-4}$) induced catastrophic interference within the shared convolutional feature representations (Experiment A lost `ds1`; Experiments C/D failed to converge even after 2M steps). The solution combined:
- **Decaying learning rates** ($5 \times 10^{-5} \to 2.5 \times 10^{-5}$) to constrain parameter displacement and preserve consolidated skills;
- **Balanced checkpoint selection** using multi-track deterministic evaluation (single-track specialists yield poor average returns across tracks);
- **Curriculum with alternating track sampling emphasis**:

| Round | Track Mixture | `ds1` | `ds2` | `ds3` | Timestamp |
|---|---|---|---|---|---|
| Base | `ds1`, `ds3` (flow $\times 2.5$, 1M) | **✓ 1350** | ✗ 228 | ✗ 81 | 2026-09-17 |
| r1 | Uniform mix (`ds1`, `ds2`, `ds3`) | ✓ 1350 | **✓ 1350** | ✗ 359 | 2026-09-17/18 |
| r2 | `ds3`-heavy (`ds1`, `ds2`, `ds3`, `ds3`) | ✗ 455 | ✓ 1350 | **✓ 1350** | 2026-09-18 |
| **r3** | **`ds1`-heavy** (`ds1`, `ds2`, `ds3`, `ds1`) | **✓ 1350** | **✓ 1350** | **✓ 1350** | **2026-09-18** |

Round `r3` reached the survival horizon on all three tracks. The later position-based finish check found that this checkpoint finishes `ds1` and `ds2` but stalls on `ds3`; see the corrected finish-line table above.

---

## 🧠 System Architecture

- **Emulation Layer**: `py-desmume` (Python wrapper interfacing with the DeSmuME C++ core).
- **Environment Interface**: Custom `gymnasium.Env` (`src/env.py`).
- **State Representation**: Grayscale frames resized to $84 \times 84$, stacked via `FrameStack` ($k=4$) to supply temporal velocity and acceleration dynamics to the neural networks.
- **Reinforcement Learning Algorithms**:
  - **BTR-style value learning** (`src/btr.py`, `scripts/train_btr.py`): the current slide and TTC agents; IQN, IMPALA, dueling noisy layers, Munchausen targets and prioritised replay.
  - **Rainbow DQN** (Tianshou framework, `src/train.py`) utilizing **IMPALA CNN** (`src/impala_cnn.py`) or **NatureCNN** (`--features nature`).
  - **PPO** (Stable-Baselines3, `src/train_ppo.py`) with standard **NatureCNN** or custom **IMPALA** (`src/sb3_impala.py`).
  - **QR-DQN** (sb3-contrib, `src/train_qrdqn.py`) supporting both NatureCNN and IMPALA feature extractors.
- **Experiment Tracking**: the BTR runner writes CSVs under `results/` and checkpoints under `models/<run>/`; other training pipelines also support `MLflow` (SQLite backend `mlflow.db`) and `TensorBoard` (`tensorboard_logs/<run-id>`).
- **Evaluation Engine**: BTR uses `scripts/eval_btr.py` for slides and `scripts/probe_ttc.py` for TTC. `src/eval.py` evaluates the SB3 baselines; its metadata and confidence intervals are not automatically present in BTR probe JSONs.
- **Video Rendering**: `scripts/record_phases.py` (real-time RGB MP4 per track) and `scripts/record_dashboard.py` (annotated 60 Hz dashboard: gameplay, CNN input, flow window, $\pi(a|s)$, critic value, RAM struct, reward instrument; plus a per-decision trace JSON).
- **Process Supervision**: `rust/sm64_sup.exe` (std-only Rust; one process per track because two DeSmuME cores in one process crash, with live streaming, per-run budget, kill on overrun and result collection — see [`rust/README.md`](rust/README.md)).
- **Evidence Tooling**: `tools/parity_supervisor.py` (Rust vs Python orchestration arms), `tools/probe_device_divergence.py` (cuda/cpu action-sequence study), `tools/profile_step.py` (step timing), `tools/check_readme_numbers.py` (checks the documented benchmark blocks; it does not verify every prose claim).
- **3D Proximity & RAM State Architecture**: Exact spatial coordinates ($X$: `0x0217F714`, $Y$: `0x0217F718`, $Z$: `0x0217F71C`), death detection by position (Y below each course's `kill_y`; the `0x0217F760` fast-fall clamp is kept only as `death_rule="struct"`), course ID extraction (`0x02285238`), and star collection detected when Mario is within $80$ units of the star, or when the star counter (`0x0209FB64`) rises while he is within $500$ units (the counter alone fluctuates; see §10.6 of the reward doc). Detailed documentation in [`docs/REWARD_SYSTEM_AND_RAM.md`](docs/REWARD_SYSTEM_AND_RAM.md).
- **Human Demonstrations**: `scripts/record_human.py` / `record-ttc.bat` (interactive 60 Hz recorder, any button combination, per-frame masks, checkpoint savestates) and `scripts/prepare_human_route.py` (frame-exact replay check, loop-erased route, curriculum checkpoints); consumed by `src/route.py` (route progress reward) and `src/demos.py` (replay-buffer prefill). See [`docs/HUMAN_RECORDING.md`](docs/HUMAN_RECORDING.md).
- **Benchmark Grid Orchestration**: `scripts/run_grid_100k.py` (executes controlled 18-configuration algorithmic grids).
- **Curriculum Pipeline**: `src/train_curriculum.py` (multi-phase fine-tuning with learning rate decay and balanced multi-track validation).
- **Consolidated Empirical Data**: `results/` (stores consolidated experimental CSV tables for 100k grid, 500k scale, 2M steps, and curriculum rounds).

---

## 🚀 Engineering Challenges & Solutions

The items below describe the development history and generic environment options. The current BTR recipe explicitly disables optical flow, step/death penalties and black-screen death; its rewards are specified separately for slides and TTC above.

### 1. Emulator Memory Access Violations
- **Issue**: Parallel vectorized rollout environments (such as PPO multi-env setups) caused segmentation faults (`Access Violation`) when instantiating multiple DeSmuME C++ instances within a single Python process.
- **Solution**: Implemented process isolation via `SubprocVecEnv` (both in SB3 and Tianshou). Each emulator instance operates inside its own OS-level process, communicating observations and actions via inter-process pipes.

### 2. Prioritized Experience Replay Memory Exhaustion (OOM)
- **Issue**: Standard 100k-capacity `PrioritizedVectorReplayBuffer` allocations with multi-frame image stacks ($4 \times 84 \times 84$ `uint8`) exceeded 26 GiB of RAM due to deepcopy semantics within Tianshou.
- **Historical Tianshou solution**: bounded replay to `20,000` transitions and streamlined frame processing. The current BTR runner uses a separate frame-based buffer (`PrioritizedStepBuffer`), with `--capacity 400000` aggregate slots divided among the 15 workers; these are different memory layouts and configurations.

### 3. Optical Flow Computation Overhead
- **Issue**: Computing Farneback optical flow (`cv2.calcOpticalFlowFarneback`) at full resolution severely degraded environment throughput.
- **Solution**: Downscaled observation slices specifically for optical flow calculation to $32 \times 32$. This maintained high simulator FPS while preserving robust directional motion estimation.

### 4. Sparse Reward Collapse & Local Optima ("The Wall Strategy")
- **Issue**: When removing optical flow rewards, policies relied exclusively on sparse coin rewards. The agent quickly discovered a local optimum: steering hard left to drop off the track immediately, collecting a small coin cluster near the barrier and terminating with a $-28.0$ return rather than risking $-50.0$ further downhill.
- **Solution**: Reintroduced dense optical flow incentives ($y$-component forward motion), reinforcing forward progress over abrupt lateral suicide.

### 5. The Suicide Paradox
- **Issue**: An earlier reward specification penalized timeouts ($-100.0$) more heavily than falling into the abyss ($-50.0$). The agent learned to deliberately jump off cliffs upon reaching the lower track sections to terminate early and avoid the larger timeout penalty.
- **Solution**: Aligned reward incentives: timeout penalty set to $0.0$ (reflecting survival), while falling off the track incurs a severe $-100.0$ penalty ($R_{\text{death}} < R_{\text{timeout}}$).

### 6. Visualizer Tensor Mismatch
- **Issue**: `play.py` originally provided observations with incompatible 5D tensor shapes, causing policies to receive out-of-distribution inputs and execute degenerate single-action trajectories.
- **Solution**: Refactored the visualization pipeline to use official vectorized wrapper pipelines (`DummyVecEnv` + `VecFrameStack` + `VecTransposeImage`), ensuring identical input tensor shapes between training and evaluation.

### 7. Goal Completion vs. Survival Fallacy (3D Progress Reward Shaping)
- **Issue**: Survival-only optimization ($R_{\text{timeout}} = 0$, $R_{\text{death}} = -100$) incentivized safe idling/camping and could not verify whether an agent surviving 1350 steps reached the course terminus or merely idled. In addition, symmetric potential differences ($D_t - D_{t+1}$) created in-place jumping exploit loops under discounted Q-learning ($\gamma < 1$).
- **Solution**: Implemented monotonic high-water mark progression reward shaping ($r_{\text{dist}} = w_{\text{dist}} \max(0, D_{\min} - D_t)$) based on Mario's exact 3D coordinates in RAM (`0x0217F714`-`0x0217F71C`), terminating upon crossing goal thresholds with a completion bonus ($+200.0$ for slide finishes, $+500.0$ for Tick Tock Clock star collection gated by $D \le 500.0$). Full mathematical derivations and RAM maps in [`docs/REWARD_SYSTEM_AND_RAM.md`](docs/REWARD_SYSTEM_AND_RAM.md).

### 8. RAM-Based Death Detection
- **Issue**: Visual death detection via black-screen thresholding has a long latency: in Tick Tock Clock the screen goes black 122 frames after Mario falls past the course floor (frame 290 vs 168).
- **First solution, withdrawn 2026-11-04**: treat the `0x0217F760 <= -300000` clamp as death. That word clamps on any long drop, including the legitimate drop into the `ds1` end room and drops on the slides, so it produced false deaths (the `ds1`/`ds2`/`ds3` "deaths" at decisions 66, 836 and 38 of the earlier finish-line table).
- **Position rule**: a fall below the course's lowest floor (`kill_y` in `TRACK_GOALS`), which in Tick Tock Clock fires on the same frame as the clamp. Black-screen detection is an optional fallback in the generic environment and is disabled by the BTR runner.

### 9. Savestate Management & External Asset Distribution
- **Issue**: Cold-booting the ROM for each episode reset consumes $\approx 1700\text{--}2400\text{ frames}$ ($28\text{--}40\text{ seconds}$), making RL training intractable across $10^5$ episodes ($>40$ days of idle boot time). Savestates reduce reset latency to $<2\text{ ms}$, but cannot be committed to Git due to proprietary RAM dumps and repository bloat.
- **Solution**: Developed [`scripts/manage_states.py`](scripts/manage_states.py) for automated RAM verification, cryptographic SHA-256 validation, and external bundling. Published savestates for courses `ds1`, `ds2`, `ds3`, `ds8`, and `ds9` under GitHub Release [`v1.1.0`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/v1.1.0). Terminus states `ds4`, `ds5`, and `ds6` were eliminated entirely from runtime by hardcoding finish coordinates in [`src/ram_state.py`](src/ram_state.py).

---

## 📊 Historical Benchmark Results

### Initial 450-Step Regime (30 Seconds, Legacy Configuration)

Initial experiments evaluated policies over 450 steps ($30\text{s}$) with single-episode stochastic evaluations:
- **500k Steps (PPO baseline)**: Achieved survival through step $449/450$, collecting $+148.0$ points prior to a late fall (net $+48.10$).
- **1M Steps (PPO continued via `--resume`)**: Reached the 450-step timeout on `ds1` ($+144.24$) and `ds2` ($+102.85$).
- *Reproducibility Note*: These historical figures reflected single stochastic rollouts without fixed seeds. Systematic evaluations were formalized under `src/eval.py`.

### 100k Controlled Benchmark Grid (CPU Baseline)
Evaluating `(PPO, Rainbow, QR-DQN) × (NatureCNN, IMPALA) × Seeds {0, 1, 2}` over 100k timesteps (`results/results_grid_100k.csv`):

| Algorithm × Extractor @ 100k | Mean Reward $\pm$ SD | Mean Survival Rate | Mean Training Duration | Status |
|---|---|---|---|---|
| **Rainbow + NatureCNN** | **+7.20 $\pm$ 2.99** | **0.50** (3/6 across all seeds) | $\sim 4.5\text{h}$ | 3/3 Converged |
| **PPO + NatureCNN** | -47.03 $\pm$ 32.68 | 0.17 (Seed 0: 3/6) | $\sim 35\text{min}$ | 3/3 Converged |
| **PPO + IMPALA** | -53.62 $\pm$ 36.74 | 0.17 (Seed 1: 3/6) | $\sim 52\text{min}$ | 3/3 Converged |
| **QR-DQN + IMPALA** | -46.55 $\pm$ 24.05 | 0.17 (Seed 1: 3/6) | $\sim 60\text{min}$ | 3/3 Converged |
| **QR-DQN + NatureCNN** | -62.28 $\pm$ 8.98 | 0.00 | $\sim 40\text{min}$ | 3/3 Converged |
| **Rainbow + IMPALA** | -75.83 $\pm$ 0.07 | 0.00 | Aborted (OOM) | Failed (`ArrayMemoryError` in PER deepcopy) |

*Key Findings*:
1. Rainbow with NatureCNN exhibited the highest consistency at 100k steps across all three random seeds.
2. PPO and QR-DQN showed high seed sensitivity at short training horizons, overfitting to one savestate while failing the other.
3. At 100k steps, single-track specialization dominated; multi-track generalizability required longer horizons and structured curricula.

*Effective sample size*: the "3 episodes" per track here are the same
deterministic rollout repeated three times, not three independent trials. The
committed CSV has 108 rows but only 36 unique (run, track, reward, steps)
trajectories; the new `src/eval.py` JSON reports `n_unique` and a Wilson
interval so this is visible at the point of use. See
[results/MANIFEST.md](results/MANIFEST.md).

### 500k Regime Scaling & Generalization
Increasing training to 500k timesteps on two tracks (`ds1` + `ds3`) tested whether scale broke single-track specialization (`results/results_grid_500k.csv`):

| Configuration | `ds1` (3 eps det.) | `ds2` (3 eps det.) | `ds3` (3 eps det.) | Overall Survival |
|---|---|---|---|---|
| **PPO + NatureCNN (500k, Seed 0)** | **+100.36 (450/450)** | **440/450 (98% progress)** | **+55.07 (450/450)** | **6/6 (100% on training tracks)** |
| **Rainbow + NatureCNN (500k)** | +90.77 (450/450) | -63.41 (201 steps) | -37.78 (357 steps, 79%) | 3/9 |

*Zero-Shot Generalization*: The 500k PPO agent, trained strictly on `ds1` and `ds3`, completed 98% of `ds2` (Peach Slide) on its very first evaluation without prior gradient updates on that track.

> **Provenance note.** The committed [results_grid_500k.csv](results/results_grid_500k.csv)
> contains only `ds1` and `ds3` rows. The `ds2` 440/450 cell above came from a
> separate evaluation and is not backed by that CSV; see
> [results/MANIFEST.md](results/MANIFEST.md). Treat it as a historical claim
> until the evaluation is regenerated with the current `src/eval.py`.

---

### Three-Track Generalization Experiments (Pre-Curriculum)

Attempts to train simultaneously on all three tracks using uniform sampling revealed severe interference:

| Experiment | `ds1` | `ds2` | `ds3` | Outcome |
|---|---|---|---|---|
| **A. Fine-tuning** (2-way 500k + `ds2`, $\eta = 3 \times 10^{-4}$) | ✗ 0/3 (-76.99) | **✓ 3/3** (+34.90) | **✓ 3/3** (+60.34) | **Catastrophic forgetting of `ds1`** |
| **B. Fresh 3-way** (500k steps, 3 envs) | ✗ 0/2 (-74.59) | ✗ 0/2 (-44.03) | ✗ 0/2 (-74.93) | Under-trained ($\sim 167\text{k}$/track) |
| **C. Extended 3-way** (1M total steps, 3 envs) | ✗ 0/3 (-60.33) | ✗ 0/3 (-45.94) | ✗ 0/3 (-62.87) | Stochastic survival, 0/3 deterministic |
| **D. Extended 3-way** (2M total steps, 3 envs) | ✗ 420/450 (93%) | ✗ 273/450 | ✗ 203/450 | **0/3 — "More steps alone" hypothesis falsified** |

---

## 🔬 Curriculum Learning & 1350-Step Full Descent

Transitioning from 450 steps to the full track descent (**1350 steps / 90 seconds**) required the alternating curriculum pipeline with decaying learning rates:

```mermaid
graph TD
    A["Base Training (1M steps)<br>Tracks: ds1 + ds3<br>Flow weight: 2.5"] --> B["Curriculum Round 1 (300k steps, lr=5e-5)<br>Uniform mix: ds1, ds2, ds3<br>Achieved: ds1✓, ds2✓"]
    B --> C["Curriculum Round 2 (500k steps, lr=5e-5)<br>Emphasis mix: ds1, ds2, ds3, ds3<br>Achieved: ds2✓, ds3✓"]
    C --> D["Curriculum Round 3 (500k steps, lr=5e-5 -> 2.5e-5)<br>Emphasis mix: ds1, ds2, ds3, ds1<br>Achieved: 1350/1350 survival on all 3 tracks"]
```

### Full Descent Results Summary (`curriculum_flow25_r3_best.zip`)

This historical table measures survival, not confirmed traversal. In particular, its `ds3` 1,350-step episode stalls before the finish. The current slide-completion evidence is the BTR table at the top.

| Track | Independent Eval (flow $\times 1.0$) | Video Rollout (flow $\times 2.5$) | Descent Steps | Survival Rate |
|---|---|---|---|---|
| `ds1` (Cool, Cool Mountain) | +131.77 | +369.94 | **1350 / 1350** | **3 / 3 (100%)** |
| `ds2` (Princess Peach) | +329.92 | +865.29 | **1350 / 1350** | **3 / 3 (100%)** |
| `ds3` (Tall, Tall Mountain) | +185.40 | +504.01 | **1350 / 1350** | **3 / 3 (100%)** |

---

## 🌍 World Model (Model-Based RL) — fast training via a learned latent model

**Historical scope:** the tables in this section use horizon survival and flow return. References to "clearing" or "completing" here mean that historical criterion; they do not establish slide finishes under the later RAM region test. The corrected finish-line table above reports the measured outcomes for `wm_mario64ds_mem`.

Adapting the model-based recipe of the research repo
[`smw-pinn`](https://github.com/PedroM2626/smw-pinn) (learn dynamics `f(s,a)→s'`,
train the agent *inside* that model, deploy on the real console) to this
**pixel-only** environment. Full write-up: [`docs/WORLD_MODEL.md`](docs/WORLD_MODEL.md).

The world model was built before Mario's RAM physics struct was found, so its
dynamics are learned from pixels in a **compact latent space** with a Dreamer/PlaNet-style **RSSM world model**
(`src/world_model.py`): convolutional encoder → Gaussian latent + GRU
recurrent state, with prior/posterior, a reward head and a continue head. The
agent is then learned **fast** (`src/train_world_model.py`) from only **~35k real
emulator transitions** collected once (`src/collect_data.py`):

* **imagination RL** (Dyna-style, `src/world_model_agent.py`) — actor-critic
  trained on GPU rollouts inside the frozen model prior (with reference-style
  epistemic pessimism + uncertainty truncation to curb model exploitation); and
* **amortized policy distillation** — a latent actor that clones expert
  full-descent demonstrations inside the learned latent space (stable + fast),
  optionally refined with **interactive DAgger** (`src/dagger_world_model.py`).

The controller that ultimately survives every track distills a **memoryless**
policy head onto the RSSM's learned encoder (`src/distill_memoryless.py`) and
refines it with **memoryless DAgger** (`src/dagger_memoryless.py`).

The deployed policy runs on the live emulator through a belief-state controller
(`src/world_model_controller.py`) or a closed-loop **CEM-MPC** planner
(`src/mpc_world_model.py`), and is recorded/evaluated in real time
(`scripts/record_world_model.py`, `scripts/eval_world_model.py`).

### ✅ The world-model agent survives all three tracks

> **⚠️ Transparency — read this first.** The policy that clears all three tracks
> does **not** discover the skill from scratch through the world model. It is a
> **distillation of the already-trained model-free PPO agent**
> (`models/curriculum_flow25_r3_best.zip`): the PPO's expert descents are provided
> as demonstrations (behaviour cloning) and, via DAgger, the PPO labels the
> student's own states. So the *competence* (the safe racing line) is copied from
> that pretrained PPO — the world model's learned encoder/dynamics only make
> fitting a deployable policy from it **fast** on a tiny buffer. A reader should
> therefore interpret the table below as "the world-model pipeline **reproduces**
> the trained expert and clears all three tracks", **not** "the world model taught
> the agent the stage by itself". The genuinely world-model-native controllers are
> the two negative/limitation results: **imagination RL collapsed** and the
> expert-free **CEM-MPC** clears only 2 of 3 tracks (it is lured off cliffs on ds1
> by the flow reward). See the caveat under *Time saved* for what this does and
> does not demonstrate.

Amortized policy distillation on the world model's learned perception, deployed
memorylessly (no recurrent-belief compounding) and refined with **memoryless
DAgger** (roll out the student, label its own visited states with the expert),
clears **all three** descents in real time (fresh emulator, deterministic), 3/3
every track, with rewards meeting/exceeding the model-free PPO benchmark:

| Track | Real-game result | Reward |
|---|---|---|
| `ds1` (Cool, Cool Mountain) | **3/3 — 1350/1350** | 717 |
| `ds2` (Peach Slide) | **3/3 — 1350/1350** | 550 |
| `ds3` (Monkey Slide) | **3/3 — 1350/1350** | 535 |

Memoryless DAgger lifted ds3 from 65 → 1088 → 1350 steps across rounds. Videos:
`videos/mem_ds1.mp4`, `videos/mem_ds2.mp4`, `videos/mem_ds3.mp4`.

### ⏱ Time saved with the world model

| | Real emulator steps | Wall-clock to a 3-track agent |
|---|---|---|
| Model-free PPO (curriculum) | ~2,300,000 | **~12.2 h** |
| **World model** (collect → fit → distill + DAgger) | **~59,000** | **~30 min** |

**≈ 40× fewer real emulator interactions and ≈ 24× less wall-clock** — the learning
(world-model fit + distillation + DAgger head retraining) runs in ~6 min of GPU
instead of ~12 h of emulator stepping. **What this saving is and is not.** The
~12 h of PPO that *created* the skill is **not** eliminated — the distillation and
DAgger reuse that trained PPO as the demonstration/labelling source (the
reference's amortized-distillation paradigm), so the ~30 min is the cost of
*copying an already-competent policy into a world-model-grounded controller from a
small buffer*, not of learning the stage from zero through the model. The
pure-dynamics **CEM-MPC** controller (no policy net, no expert) is the honest
world-model-only result: it clears 2/3 tracks in real time but is lured over
cliffs on ds1 because the flow reward is hacked by the fast downward motion of
falling.

### 🔬 Can the world model do it *without* an expert? (controlled study)

We built and studied the two genuinely expert-free controllers — **CEM-MPC over
the RSSM** and **imagination RL** — with a diagnostic harness instead of
guessing from end-to-end runs. Full write-up with all measurements:
[`docs/WORLD_MODEL.md` §8-§9](docs/WORLD_MODEL.md).

**Bug found & fixed:** the replay sampler's window bound meant terminal deaths
— which live on the *final* frame — **never appeared in any training window**.
The continue head learned "never die", which is exactly why MPC walked off
cliffs and the imagined actor collapsed. Fixed, with regression tests.

**The §8 wall, and how far the follow-up program broke it (§9):** the root
cause was measured precisely — every head is **action-blind on imagined
latents** (the prior itself is action-sensitive; posterior-supervised heads
never learned to read those directions), so no planner objective could steer.
The fix program: real-return value/Q heads (corr ≈ 0.98), ~470 near-cliff deaths
at the racing distribution, **counterfactual probe-branch data** (savestate
branching: all 6 actions tried from the same real state, with continuation
tokens), contrast-group sampling, pessimistic value ensembles, and planner
discipline (modal plans, momentum-biased proposals, reward caps, Q-grounded
first actions). Result, on the real game, in real time, **expert-free**:

| Track | Expert-free CEM-MPC (world model only — no policy net, no action labels) |
|---|---|
| `ds2` (Peach Slide)  | **1350/1350 survived ×4** — `videos/mpc_ds2.mp4` (R=571.5) |
| `ds3` (Monkey Slide) | **1350/1350 survived ×2** — `videos/mpc_ds3.mp4` (R=830.5) |
| `ds1` (Cool, Cool Mountain)     | never survived the horizon; best 525/1350 (`videos/mpc_ds1.mp4`, partial) |

**Honest limits:** per-hazard threading is ~40-70%, so completions happen on
~5-15% of episodes on the clearable tracks — not the reliable 3/3 of the
distilled controller, and `ds1` is still blocked by its optically featureless
tunnel section. §9 documents the measured dead ends (prior-anchoring with
dynamics gradients corrupts the model; single-token Q averages contradictory
targets flat; noop-coast Q semantics teaches crawling) and the reproducible
pipeline (data collectors, `scripts/merge_buffers.py`, trainer, MPC flags).

```bash
# expert-free controllers + diagnostics
python -m src.mpc_world_model --bundle models/wm_safe_q7_wm.pt --tracks ds1,ds2,ds3 \
    --q-weight 3.0 --q-cont 0 --reward-cap 2.0 --replan-every 3 --cem-persistence 0.0
python scripts/diagnose_world_model.py --bundle models/wm_safe_q7_wm.pt --check model   # cliff-blind? collapsed?

# the exact-state (RAM) route: find the physics struct, read it, learn dynamics, plan
python -m src.ram_search --state ds2
python -m src.ram_verify --state ds2
python -m src.collect_state --states ds1,ds2,ds3 --episodes 3,6,4 --out data/state_transitions.pkl
python -m src.state_model --data data/state_transitions.pkl --run-id state_wm
python -m src.state_mpc --bundle models/state_wm.pt --tracks ds1,ds2,ds3

# collect -> fit world model -> expert-free MPC (+ on-policy failure collection)
python -m src.collect_data --states ds1,ds2,ds3 --episodes-per-state 6 --behavior random,ppo --ppo-model models/curriculum_flow25_r3_best.zip
python -m src.train_world_model --buffer data/wm_buffer.pkl --run-id wm_mario64ds --model-iters 8000 --actor-iters 0 --bc-iters 0 --eval-episodes 0
# CEM-MPC (pure dynamics, no expert action labels) and the completing distilled head:
python -m src.dagger_memoryless --bundle models/wm_mario64ds_wm.pt --buffer data/wm_buffer.pkl --ppo-model models/curriculum_flow25_r3_best.zip --rounds 8 --finetune-enc
python -m src.distill_memoryless --bundle models/wm_mario64ds_wm.pt --tracks ds1,ds2,ds3 --record   # videos
python -m pytest tests/test_world_model.py -v   # offline unit tests (no emulator)
```

---

<a id="setup"></a>

## 🛠 Reproduction & Execution Guide

### Prerequisites

Use Python 3.10–3.12 (the current local runs use the project's `.venv`), a working `py-desmume` installation and its native emulator dependencies. Install the project dependencies in an isolated environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The pinned requirements are a development dependency snapshot, including CUDA packages; they differ from the observed local BTR runtime documented above. The `pyproject.toml` dependency ranges also differ from that runtime (notably NumPy and OpenCV). These installation instructions set up a candidate environment, not a guarantee of identical historical checkpoints or rollouts. CPU-only experiments need a compatible CPU PyTorch installation; do not change the device and claim an identical evaluation. After activating the environment, `python` in the commands below refers to that interpreter. BTR requires PyTorch, NumPy, OpenCV, Gymnasium and Stable-Baselines3 for its vector environments. Bash reproduction scripts additionally need Bash; the equivalent Python commands work directly in PowerShell. FFmpeg is optional for compact H.264 video encoding. No ROM or trained BTR weights are included in a clean clone.

Store your legally dumped Nintendo DS ROM and savestates under the `data/` directory (ignored by git):
- `data/Super Mario 64 DS (USA) (Rev 1).nds`
- `data/Super Mario 64 DS (USA) (Rev 1).ds1` (Savestate - Track 1)
- `data/Super Mario 64 DS (USA) (Rev 1).ds2` (Savestate - Track 2)
- `data/Super Mario 64 DS (USA) (Rev 1).ds3` (Savestate - Track 3)
- `data/Super Mario 64 DS (USA) (Rev 1).ds8` (Savestate - Tick Tock Clock Start)
- `data/Super Mario 64 DS (USA) (Rev 1).ds9` (Savestate - TTC Star Jump Platform)

### Reproducing the Historical PPO Curriculum Pipeline
```bash
# Step 1: Base two-track pretraining (1M steps)
python -m src.train_ppo --run-id ppo_flow25_ds13 --features nature --states ds1,ds3 --n-envs 2 --timesteps 1000000 --seed 0 --flow-weight 2.5

# Step 2: Curriculum Round 1 (uniform mix)
python -m src.train_curriculum --run-id curriculum_flow25 --start-model models/ppo_flow25_ds13_best.zip --states ds1,ds2,ds3 --phases "300000:5e-5,300000:2.5e-5" --flow-weight 2.5 --eval-freq 10000

# Step 3: Curriculum Round 2 (ds3 emphasis)
python -m src.train_curriculum --run-id curriculum_flow25_r2 --start-model models/curriculum_flow25_best.zip --states ds1,ds2,ds3,ds3 --n-envs 4 --phases "500000:5e-5,300000:2.5e-5" --flow-weight 2.5 --eval-freq 10000

# Step 4: Curriculum Round 3 (ds1 consolidation)
python -m src.train_curriculum --run-id curriculum_flow25_r3 --start-model models/curriculum_flow25_r2_best.zip --states ds1,ds2,ds3,ds1 --n-envs 4 --phases "500000:5e-5,300000:2.5e-5" --flow-weight 2.5 --eval-freq 10000
```

> **Selection weight.** `train_curriculum` now defaults `--eval-flow-weight` to
> 1.0, the instrument used by the independent evaluation table. The historical
> r1-r3 checkpoints were selected at the *training* weight (2.5); pass
> --eval-flow-weight 2.5 to reproduce that exact selection rule. The phase log
> records both weights, and the global best is now chosen by worst-track
> finish rate (RAM finish line) first, then total finishes, worst-track
> survival, total survival and mean reward.
>
> **Environment defaults changed after r3.** `train_curriculum` now trains with
> position-based death (below `kill_y`), the 3D-progress reward and the finish
> bonus. The r1-r3
> runs had none of them: add `--no-ram-death --no-dist-reward` to the commands
> above to reproduce them. `--max-steps` (default 1350) sets the horizon.


### Training Other Baselines

**PPO with IMPALA ResNet:**
```bash
python -m src.train_ppo --run-id ppo_impala_run --features impala --n-envs 4 --seed 0
```

**Rainbow DQN with NatureCNN:**
```bash
python -m src.train --run-id rainbow_nature_run --features nature --seed 0
```

**QR-DQN (Distributional RL):**
```bash
python -m src.train_qrdqn --run-id qrdqn_run --features nature --n-envs 4 --seed 0
```

### Evaluation & Visualization

**Evaluate checkpoint across tracks:**
```bash
python -m src.eval --algo ppo --model models/curriculum_flow25_r3_best.zip \
    --n-episodes 5 --deterministic --seed 0 --device cpu --flow-weight 1.0
# writes eval_ppo.csv plus eval_ppo.json (device, model SHA256, n_unique, Wilson CI)
```

**Visualize agent playing in real-time:**
```bash
python -m src.play --algo ppo --model models/curriculum_flow25_r3_best.zip --deterministic
```

**Record high-definition demonstration MP4s:**
```bash
python scripts/record_phases.py --model models/curriculum_flow25_r3_best.zip --fps 15
```

**Record the annotated 60 Hz dashboard (one process per track, supervised by Rust):**
```bash
bash rust/build.sh                                                  # std-only rustc build
python scripts/record_dashboard.py --supervisor rust --parallel 3   # videos/dashboard/*.mp4
python scripts/record_dashboard.py --supervisor python              # legacy orchestrator
```

**Re-derive the evidence the README quotes:**
```bash
python tools/parity_supervisor.py --steps 40          # results/supervisor_parity.json
python tools/probe_device_divergence.py               # results/device_divergence.json
python tools/profile_step.py --steps 200              # results/step_profile.json
python tools/check_readme_numbers.py                  # gate: prose must equal artifacts
python tools/verify_assets.py                         # model/data asset manifest
```

**Compare Baseline (flow-only) vs. Proposed (3D proximity) Reward Formulations:**
```bash
python scripts/compare_rewards.py                     # writes docs/REWARD_COMPARISON_RESULTS.json
```

### Tick Tock Clock: human route, curriculum and demonstrations (historical QR-DQN)

This table concerns the earlier QR-DQN agents. The current BTR results, rewards and commands are in [Tick Tock Clock: current BTR experiments](#tick-tock-clock-current-btr-experiments).
**None of the QR-DQN agents in this historical comparison climbed Tick Tock Clock.** v1-v3 (QR-DQN + IMPALA) stay on
the start platform; the measured causes are in [section 10.8](docs/REWARD_SYSTEM_AND_RAM.md#108-why-v3-stays-on-the-base-platform-and-what-is-now-in-place).
One human ascent to the star (2,674 decisions, recorded with `record-ttc.bat` /
`scripts/record_human.py`, converted with `scripts/prepare_human_route.py`)
now provides a route reward, 89 curriculum savestates and 1,732 replay-buffer
demonstrations ([docs/HUMAN_RECORDING.md](docs/HUMAN_RECORDING.md)).

| Model | Full start (`ds8`) | From 13 human checkpoints: median route gain / falls |
|---|---|---|
| v3 (100k, progress reward) | survives 1350 on the start platform, $+378$ height | not measured |
| v4 (300k, route + curriculum + demos + `compound12`) | falls at decision 128, $+268.5$ height | 336.7 units / 11 of 13 |
| do nothing (baseline) | stands still | 8.2 units / 2 of 13 |

v4 follows the human path with running jumps but has not learned to survive
the moving platforms. Details and caveats: [section 10.9](docs/REWARD_SYSTEM_AND_RAM.md#109-model-v4-human-route-curriculum-and-demonstrations-2026-11-03);
dashboard: `videos/dashboard_ds8_v4/dashboard_ds8.mp4`.

```bash
python scripts/eval_route_starts.py --model models/qrdqn_impala_ds8_v4_best.zip   # results/route_starts_*.json
python scripts/eval_route_starts.py --model noop                                  # baseline
```

### Savestate & Asset Management
To set up active starting states (`ds1`, `ds2`, `ds3`, `ds8`, `ds9`) from the [v1.1.0 release](https://github.com/PedroM2626/mario64ds-rl/releases/tag/v1.1.0):
```bash
# Unpack savestates bundle into data/ with SHA-256 validation
python scripts/manage_states.py unpack --bundle assets/sm64ds_states.tar.gz

# Verify presence and ROM/RAM coordinates
python scripts/manage_states.py check
python scripts/manage_states.py verify
```

### Automated Testing
```bash
python -m pytest tests/ -v
```

### MLflow & TensorBoard
```bash
# Start MLflow tracking server
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

# Start TensorBoard
tensorboard --logdir tensorboard_logs --port 6006
```

### Docker Containerization
```bash
# Build container image
docker build -t mario64ds-rl .

# Run with the ROM/savestates and checkpoints mounted (data/models are in .dockerignore)
docker run --rm -v ${PWD}/data:/app/data -v ${PWD}/models:/app/models mario64ds-rl
```

The image is CPU-oriented (the published evaluation is defined on CPU); add
`--gpus all` only if you intentionally study the CUDA arm.

---

## 📄 License and asset scope

The code is MIT ([LICENSE](LICENSE)). The game, ROM, savestates, screenshots and
gameplay recordings are Nintendo property and are not relicensed by MIT; see
[NOTICE.md](NOTICE.md). The git tree contains no ROM or savestate; release
[`v1.1.0`](https://github.com/PedroM2626/mario64ds-rl/releases/tag/v1.1.0) attaches
the savestate bundle `sm64ds_states.tar.gz`. Human recordings and curriculum
savestates (`runs/`, `data/curriculum/`) stay local.
