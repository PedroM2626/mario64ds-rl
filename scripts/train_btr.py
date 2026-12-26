"""One value-based agent for the three slides (ds1, ds2, ds3) with the reference's setup.

Setup of the agent in the video this follows: reward only for collecting a coin (no penalty for dying
or falling, no distance or finish reward, no demonstrations), ten actions (None, Up, Up-R, R, Down-R,
Down, Down-L, L, Up-L, A), the same network for every slide, gamma < 1 so that earlier coins are worth
more. The algorithm is BTR-style (src/btr.py: IQN + dueling + noisy nets + n-step + Munchausen +
prioritised replay + IMPALA). The coin counter is read from RAM (src/ram_state.COIN_COUNT_ADDR).

Episode end rules (not rewards): a fall below the course's kill_y, the game's own respawn after a fall
(a displacement above --respawn-jump in one decision) and, on ds3 only, a long free fall
(--ds3-fall-speed); the finish region ends the episode; a black screen does not.

Usage:
    python scripts/train_btr.py --run btr_ref10 --steps 20000000
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from collections import deque

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np  # noqa: E402


TTC_ROUTE = "config/routes/ttc_human_v1.json"


def ref_env_kwargs(track, respawn_jump=2000.0, ds3_fall_speed=140.0, goal_reward=0.0, action_set="ref10",
                   waypoint_reward=1.0, ttc_star_reward=100.0, stall_steps=0, fall_drop=0.0, start_states=None,
                   full_start_prob=1.0, start_stall_steps=0, route_mode="waypoint",
                   explore_bonus=0.0, explore_cell=200.0, explore_episodic=False, noop_max=0,
                   backend="desmume"):
    """Mario64DSEnv settings of the coin-only agent (everything but the coin counter pays nothing, unless
    goal_reward > 0: a one-time reward when the episode ends in the finish region)."""
    kw = dict(action_set=action_set, death_penalty=0.0, step_penalty=0.0, flow_weight=0.0,
              dist_reward_enabled=False, goal_reward=goal_reward, star_reward=0.0, ram_coin_reward=1.0,
              use_ram_death=True, black_screen_death=False, respawn_jump=respawn_jump,
              explore_bonus=explore_bonus, explore_cell=explore_cell, explore_episodic=explore_episodic,
              noop_max=noop_max, backend=backend)
    if track == "ds3":
        kw.update(fall_speed=ds3_fall_speed, fall_steps=15)
    if track == "ds8":
        # Tick Tock Clock: +waypoint_reward for every waypoint of the recorded human ascent reached for the first time
        # (the route progress only ratchets forward) and `ttc_star_reward` once for the star; no coins, no height term.
        kw.update(ram_coin_reward=0.0, dist_reward_enabled=True, dist_reward_mode=route_mode,
                  route_path=os.path.join(ROOT_DIR, TTC_ROUTE), waypoint_reward=waypoint_reward, star_reward=ttc_star_reward,
                  stall_steps=stall_steps, fall_drop=fall_drop)
        if start_states:
            # training only: with probability 1 - full_start_prob an episode starts from one of these savestates
            # (its own place on the route; the route behind it is never paid). Evaluation never passes them.
            kw.update(start_states=list(start_states), full_start_prob=full_start_prob, start_stall_steps=start_stall_steps)
    return kw


def make_ref_env(track, rank=0, seed=0, max_steps=1500, **kw):
    from src.envs import make_env, rom_path, savestate_path
    k = ref_env_kwargs(track, **kw)
    return make_env(rom_path(), savestate_path(track), rank=rank, seed=seed, max_steps=max_steps, monitor=False,
                    **{a: k.pop(a) for a in ("step_penalty", "flow_weight", "dist_reward_enabled", "goal_reward",
                                             "star_reward", "use_ram_death")}, **k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="btr_ref10")
    ap.add_argument("--tracks", default="ds1,ds2,ds3")
    ap.add_argument("--envs-per-track", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20_000_000, help="environment steps (decisions) in total")
    ap.add_argument("--max-steps", type=int, default=1500, help="decisions per episode")
    ap.add_argument("--capacity", type=int, default=400_000, help="replay capacity in steps (all envs)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--utd", type=int, default=1, help="gradient updates per step of all envs")
    ap.add_argument("--learning-starts", type=int, default=20_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--n-step", type=int, default=3)
    ap.add_argument("--ckpt-every", type=int, default=250_000)
    ap.add_argument("--log-every", type=int, default=20_000)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--goal-reward", type=float, default=0.0,
                    help="one-time reward for ending an episode in the finish region (0 = the reference setup)")
    ap.add_argument("--action-set", default="ref10", choices=["ref10", "ref13", "legacy6", "compound12"])
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop after this many minutes of training (0 = no limit)")
    ap.add_argument("--stall-steps", type=int, default=0,
                    help="ds8: end the episode when no new waypoint was reached for this many decisions (0 = off)")
    ap.add_argument("--fall-drop", type=float, default=0.0,
                    help="ds8: end the episode when Mario falls this many units below the highest point "
                         "reached (0 = off); the human route's largest drop is about 516")
    ap.add_argument("--route-mode", default="waypoint", choices=["waypoint", "route_progress", "route_potential"],
                    help="ds8 reward: +waypoint_reward when a waypoint is passed for the first time (default); route_progress: the "
                         "same ratchet paid continuously (new arc length in waypoint units, no penalty for retreating); "
                         "route_potential: the change of the arc length in waypoint units (pays when approaching, takes back when retreating)")
    ap.add_argument("--start-states", default="",
                    help="ds8: directory of *.dst savestates used as extra episode starts (default: none, full start only)")
    ap.add_argument("--start-stall-steps", type=int, default=0,
                    help="with --start-states: stall limit (decisions without a new waypoint) of episodes that start from a savestate; 0 = --stall-steps")
    ap.add_argument("--full-start-prob", type=float, default=0.5,
                    help="with --start-states: probability that an episode starts from the full ds8 savestate")
    ap.add_argument("--burst-prob", type=float, default=0.0,
                    help="training only, with an extended action set: per decision, the chance that an exploring env starts "
                         "a burst of one random NEW action (indices >= 10) held for --burst-min..--burst-max decisions")
    ap.add_argument("--burst-on-start-states", action="store_true",
                    help="bursts only in episodes that started from a --start-states savestate (instead of the first --burst-envs envs)")
    ap.add_argument("--burst-envs", type=int, default=5, help="how many of the envs explore with bursts (the first ones)")
    ap.add_argument("--burst-min", type=int, default=4)
    ap.add_argument("--burst-max", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layernorm", action="store_true",
                    help="enable LayerNorm after the encoder projection and inside the dueling IQN heads (plasticity stability)")
    ap.add_argument("--sigma-min", type=float, default=0.0,
                    help="minimum NoisyLinear sigma scale (|w_sigma| >= sigma_min / sqrt(fan_in)) to prevent exploration collapse (0 = off)")
    ap.add_argument("--eps-floor", type=float, default=0.0,
                    help="minimum uniform random action probability during training (0 = off)")
    ap.add_argument("--reset-every", type=int, default=0,
                    help="gradient updates between Shrink-and-Perturb soft parameter resets (0 = off)")
    ap.add_argument("--reset-shrink", type=float, default=0.8, help="shrink factor for Shrink-and-Perturb resets")
    ap.add_argument("--reset-perturb", type=float, default=0.2, help="perturb factor for Shrink-and-Perturb resets")
    ap.add_argument("--reset-head-only", action="store_true", help="apply Shrink-and-Perturb only to the IQN heads (keep CNN encoder)")
    ap.add_argument("--explore-bonus", type=float, default=0.0,
                    help="count-based 3D voxel visitation bonus explore_bonus / sqrt(N(cell)) during training (0 = off)")
    ap.add_argument("--explore-cell", type=float, default=200.0,
                    help="3D voxel side length (RAM units) for --explore-bonus")
    ap.add_argument("--explore-episodic", action="store_true",
                    help="reset 3D voxel visit counts at the start of every episode (prevents curiosity decay to ~0 in long runs)")
    ap.add_argument("--noop-max", type=int, default=0,
                    help="temporal phase randomization: execute k ~ Uniform(0, noop_max) no-op decisions on each reset (0 = off)")
    ap.add_argument("--log-diagnostics", action="store_true",
                    help="append plasticity/exploration diagnostics (mean_sigma, dormant_frac, weight_norm) to the training CSV")
    ap.add_argument("--state-dir", default="",
                    help="keep the complete training state (networks, optimiser, replay buffer, counters) here: if it holds one, "
                         "training goes on from it (--resume is then ignored); it is written every --state-every steps, at the end "
                         "and when --pause-file appears")
    ap.add_argument("--state-every", type=int, default=0, help="with --state-dir: steps between writes of the state (0 = only on pause and at the end)")
    ap.add_argument("--pause-file", default="", help="with --state-dir: when this file exists, write the state and exit with code 3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="desmume", choices=["desmume", "melonds"],
                    help="DS emulator backend: desmume (default, .ds* savestates) or melonds (x64 JIT, .melonds savestates)")
    args = ap.parse_args()

    from stable_baselines3.common.vec_env import SubprocVecEnv

    from src.btr import BTRAgent, PrioritizedStepBuffer, load_training_state, save_training_state, training_state_dir

    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()]
    names = [t for t in tracks for _ in range(args.envs_per_track)]
    E = len(names)
    out = os.path.join(ROOT_DIR, "models", args.run)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(ROOT_DIR, "results"), exist_ok=True)
    np.random.seed(args.seed)

    start_states = sorted(glob.glob(os.path.join(ROOT_DIR, args.start_states, "*.dst"))) if args.start_states else []
    if args.start_states and not start_states:
        raise SystemExit(f"no .dst files in {args.start_states}")
    vec = SubprocVecEnv([make_ref_env(t, rank=i, seed=args.seed, max_steps=args.max_steps, goal_reward=args.goal_reward,
                         action_set=args.action_set, stall_steps=args.stall_steps,
                         fall_drop=args.fall_drop, start_states=start_states, full_start_prob=args.full_start_prob,
                         start_stall_steps=args.start_stall_steps, route_mode=args.route_mode,
                         explore_bonus=args.explore_bonus, explore_cell=args.explore_cell,
                         explore_episodic=args.explore_episodic, noop_max=args.noop_max,
                         backend=args.backend)
                         for i, t in enumerate(names)])
    n_actions = int(vec.action_space.n)
    n_old_actions = 10 if n_actions > 10 and args.action_set == "ref13" else n_actions   # ref13 extends ref10
    agent = BTRAgent(int(vec.action_space.n), device=args.device, lr=args.lr, gamma=args.gamma,
                     n_step=args.n_step, use_layernorm=args.layernorm, sigma_min=args.sigma_min)
    state_dir = os.path.join(ROOT_DIR, args.state_dir) if args.state_dir else ""
    resuming = bool(state_dir) and training_state_dir(state_dir) is not None
    if args.resume and not resuming:
        from src.env import ACTION_SET_EXTENDS
        ext = ACTION_SET_EXTENDS.get(args.action_set)
        agent.load(args.resume, sources=ext[1] if ext else None)
    buf = PrioritizedStepBuffer(E, args.capacity // E, n_step=args.n_step, gamma=args.gamma)

    obs = vec.reset()                                         # (E, 84, 84, 1)
    stacks = [deque([np.zeros((84, 84), np.uint8)] * 3 + [obs[i, :, :, 0]], maxlen=4) for i in range(E)]
    ep_ret, ep_len = np.zeros(E), np.zeros(E, int)
    recent = {t: deque(maxlen=30) for t in tracks}            # (return, decisions, route arc length) of the last episodes
    routed = [t for t in tracks if t == "ds8"]
    log_diag = bool(args.log_diagnostics or args.layernorm or args.sigma_min > 0 or args.reset_every > 0
                    or args.eps_floor > 0 or args.explore_bonus > 0 or args.noop_max > 0)
    log_path = os.path.join(ROOT_DIR, "results", f"{args.run}_train.csv")
    log = open(log_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(log)
    if os.path.getsize(log_path) == 0:
        writer.writerow(["steps", "minutes", "updates", "loss"] + [f"{t}_coins" for t in tracks] +
                        [f"{t}_len" for t in tracks] + [f"{t}_route_s" for t in routed] +
                        (["new_action_frac", "policy_new_action_frac", "forced_frac"] if n_old_actions < n_actions else []) +
                        (["stars"] if routed else []) +
                        (["mean_sigma", "dormant_frac", "weight_norm"] if log_diag else []))
    t0, step, next_log, next_ckpt, loss = time.time(), 0, args.log_every, args.ckpt_every, float("nan")
    burst_left, burst_act = np.zeros(E, int), np.zeros(E, int)
    from_start = np.zeros(E, bool)                             # env i is in an episode that began at a start-state savestate
    forced_cnt = 0                                             # decisions replaced by a burst action
    pol_new = 0                                                # new actions chosen by the policy itself (before bursts)
    new_cnt = all_cnt = 0                                      # decisions that used an action beyond ref10's ten
    stars = 0                                                  # training episodes that ended in the star since the last log row
    elapsed_before, next_state, restarts = 0.0, args.state_every, 0
    if resuming:
        meta = load_training_state(state_dir, agent, buf)
        for pg in agent.opt.param_groups:
            pg["lr"] = args.lr
        step, next_log, next_ckpt, loss = meta["step"], meta["next_log"], meta["next_ckpt"], meta["loss"]
        next_state, elapsed_before, restarts = meta["next_state"], meta["minutes"], meta["restarts"] + 1
        for t in tracks:
            recent[t].extend(meta["recent"][t])
        np.random.set_state(meta["np_rng"])
        t0 = time.time() - elapsed_before * 60
        print(f"resumed the training state at step {step} ({elapsed_before:.1f} training minutes, restart {restarts}, "
              f"replay {len(buf)} steps)", flush=True)
    started = time.time()

    def write_state():
        save_training_state(state_dir, agent, buf, {
            "step": step, "next_log": next_log, "next_ckpt": next_ckpt, "next_state": next_state, "loss": loss,
            "minutes": (time.time() - t0) / 60, "restarts": restarts, "recent": {t: list(recent[t]) for t in tracks},
            "np_rng": np.random.get_state()})
        print(f"training state written at step {step}", flush=True)

    while step < args.steps:
        if state_dir and args.pause_file and os.path.exists(os.path.join(ROOT_DIR, args.pause_file)):
            write_state()
            vec.close()
            print("paused")
            sys.exit(3)
        if args.max_minutes and time.time() - started > args.max_minutes * 60:
            break
        batch_stacks = np.stack([np.stack(list(s)) for s in stacks])           # (E, 4, 84, 84)
        actions = agent.act(batch_stacks, noisy=True)
        if args.eps_floor > 0:
            rand_mask = np.random.random(E) < args.eps_floor
            if rand_mask.any():
                actions[rand_mask] = np.random.randint(0, n_actions, size=int(rand_mask.sum()))
        pol_new += int((actions >= n_old_actions).sum())
        if args.burst_prob > 0 and n_old_actions < n_actions:
            for i in (range(E) if args.burst_on_start_states else range(min(E, args.burst_envs))):
                if args.burst_on_start_states and not from_start[i]:
                    continue
                if burst_left[i] == 0 and np.random.random() < args.burst_prob:
                    burst_act[i] = np.random.randint(n_old_actions, n_actions)
                    burst_left[i] = np.random.randint(args.burst_min, args.burst_max + 1)
                if burst_left[i] > 0:
                    actions[i] = burst_act[i]
                    forced_cnt += 1
                    burst_left[i] -= 1
        new_cnt += int((actions >= n_old_actions).sum())
        all_cnt += len(actions)
        obs, rewards, dones, infos = vec.step(actions)
        if args.burst_on_start_states:
            for i in range(E):
                from_start[i] = str(infos[i].get("start_state") or "").startswith("dense")
        buf.add(batch_stacks[:, -1], actions, rewards, dones)
        ep_ret += rewards
        ep_len += 1
        for i in range(E):
            if dones[i]:
                if infos[i].get("success") and names[i] == "ds8":
                    stars += 1
                    print(f"STAR in a training episode at step {step} (env {i}, {int(ep_len[i])} decisions)", flush=True)
                recent[names[i]].append((ep_ret[i], ep_len[i], infos[i].get("route_progress") or 0.0))
                ep_ret[i], ep_len[i] = 0.0, 0
                burst_left[i] = 0
                stacks[i] = deque([np.zeros((84, 84), np.uint8)] * 3 + [obs[i, :, :, 0]], maxlen=4)
            else:
                stacks[i].append(obs[i, :, :, 0])
        step += E
        if step >= args.learning_starts:
            beta = 0.4 + 0.6 * min(1.0, step / args.steps)
            for _ in range(args.utd):
                b = buf.sample(args.batch, beta)
                loss, td = agent.learn(b)
                buf.update(b["e"], b["s"], td)
                if args.reset_every > 0 and agent.updates % args.reset_every == 0:
                    agent.shrink_perturb(shrink=args.reset_shrink, perturb=args.reset_perturb,
                                         head_only=args.reset_head_only)
                    print(f"shrink_perturb reset #{agent.resets} at step {step} (updates={agent.updates})", flush=True)
        if step >= next_log:
            next_log += args.log_every
            row = [step, round((time.time() - t0) / 60, 1), agent.updates, round(loss, 4)]
            row += [round(float(np.mean([r[0] for r in recent[t]])), 2) if recent[t] else "" for t in tracks]
            row += [round(float(np.mean([r[1] for r in recent[t]]))) if recent[t] else "" for t in tracks]
            row += [round(float(np.mean([r[2] for r in recent[t]]))) if recent[t] else "" for t in routed]
            if n_old_actions < n_actions:
                row.append(round(new_cnt / max(all_cnt, 1), 4))
                row.append(round(pol_new / max(all_cnt, 1), 4))
                row.append(round(forced_cnt / max(all_cnt, 1), 4))
                new_cnt = all_cnt = pol_new = forced_cnt = 0
            if routed:
                row.append(stars)
                stars = 0
            diag = None
            if log_diag:
                diag = agent.diagnostics(batch_stacks)
                row.extend([round(diag["mean_sigma"], 5), round(diag["dormant_frac"], 4), round(diag["weight_norm"], 2)])
            writer.writerow(row)
            log.flush()
            print("steps {} | {} min | loss {} | coins {} | decisions {}".format(
                row[0], row[1], row[3], dict(zip(tracks, row[4:4 + len(tracks)])),
                dict(zip(tracks, row[4 + len(tracks):4 + 2 * len(tracks)]))) +
                ("" if not routed else " | route arc length {}".format(row[4 + 2 * len(tracks):4 + 2 * len(tracks) + len(routed)])) +
                ("" if n_old_actions >= n_actions else " | new-action share {} (policy {}, forced {})".format(*row[4 + 2 * len(tracks) + len(routed):4 + 2 * len(tracks) + len(routed) + 3])) +
                ("" if diag is None else f" | sigma {diag['mean_sigma']:.4f} dormant {diag['dormant_frac']:.3f} wnorm {diag['weight_norm']:.1f}"), flush=True)
        if step >= next_ckpt:
            next_ckpt += args.ckpt_every
            agent.save(os.path.join(out, f"step_{step}.pt"))
        if state_dir and args.state_every and step >= next_state:
            next_state += args.state_every
            write_state()
    agent.save(os.path.join(out, "final.pt"))
    if state_dir:
        write_state()
    vec.close()
    print("Training complete")


if __name__ == "__main__":
    main()
