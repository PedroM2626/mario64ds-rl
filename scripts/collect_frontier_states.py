"""Collect self-generated frontier savestates on Tick Tock Clock (ds8) without human demonstrations.

Rolls out a BTR checkpoint from the canonical ds8 start with random initial no-op delays
k ~ Uniform(0, --noop-max) (using the [0, 0, 0, frame_k] stack that matches Mario64DSEnv(noop_max>0)
training) and saves DeSmuME savestates whenever Mario is in the frontier band [--min-wp, --max-wp]
and not falling. The resulting directory can be passed directly to `scripts/train_btr.py --start-states`
for Go-Explore-style frontier curriculum training (50% full starts, 50% frontier starts).

Usage (use scripts/lowprio.py when the CPU is shared):
    python scripts/lowprio.py scripts/collect_frontier_states.py \
        --model models/btr_ttc_plasticity_noop/step_18250005.pt \
        --out-dir data/ttc_frontier_wp180_215 --min-wp 180 --max-wp 215 --episodes 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-wp", type=int, default=180)
    ap.add_argument("--max-wp", type=int, default=215)
    ap.add_argument("--every", type=int, default=15, help="minimum decisions between saved states in one episode")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--max-states", type=int, default=80)
    ap.add_argument("--noop-max", type=int, default=39)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--idle", type=int, default=400, help="stop an episode after this many decisions without new progress")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from scripts.train_btr import ref_env_kwargs
    from src.btr import BTRAgent, checkpoint_actions, checkpoint_layernorm
    from src.env import Mario64DSEnv
    from src.envs import rom_path, savestate_path
    from src.route import Route

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    route = Route.load(os.path.join(ROOT_DIR, "config/routes/ttc_human_v1.json"))
    model_path = os.path.join(ROOT_DIR, args.model)
    n_act = checkpoint_actions(model_path)
    action_set = {10: "ref10", 13: "ref13"}[n_act]
    agent = BTRAgent(n_act, device="cpu", use_layernorm=checkpoint_layernorm(model_path))
    agent.load(model_path)

    out_dir = os.path.join(ROOT_DIR, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    env = Mario64DSEnv(
        rom_path=rom_path(), state_path=savestate_path("ds8"),
        max_steps=args.max_steps + args.noop_max + 5, track_id="ds8",
        **ref_env_kwargs("ds8", action_set=action_set, fall_drop=1500.0),
    )

    saved = []
    for ep in range(args.episodes):
        if len(saved) >= args.max_states:
            break
        k = int(rng.integers(0, args.noop_max + 1)) if args.noop_max > 0 else 0
        obs, _ = env.reset()
        for _ in range(k):
            obs, *_ = env.step(0)
        dq = deque([np.zeros((84, 84), np.uint8)] * 3 + [obs[:, :, 0]], maxlen=4)
        best_wp, last_gain, last_save = 0, 0, -args.every
        max_y = float(env.ram.get_pos_3d()[1])
        prev_y = max_y
        ep_saved = 0
        for t in range(args.max_steps):
            a = int(agent.act(np.stack(list(dq))[None], noisy=False, fixed_taus=False)[0])
            obs, _, term, trunc, info = env.step(a)
            dq.append(obs[:, :, 0])
            pos = env.ram.get_pos_3d()
            y = float(pos[1])
            dy = y - prev_y
            prev_y = y
            if y > max_y:
                max_y = y
            wp = route.passed(0, float(info.get("route_progress") or 0.0))
            if wp > best_wp:
                best_wp, last_gain = wp, t
            if (not term and not trunc and args.min_wp <= wp <= args.max_wp
                    and t - last_save >= args.every and y >= max_y - 250.0 and dy >= -80.0):
                fname = f"frontier-ep{ep:02d}-k{k:02d}-wp{wp:03d}-d{t:04d}.dst"
                fpath = os.path.join(out_dir, fname)
                env.emu.savestate.save_file(fpath)
                saved.append({"file": fname, "episode": ep, "k": k, "wp": wp, "decision": t,
                              "pos": [round(float(v), 1) for v in pos]})
                last_save = t
                ep_saved += 1
                if len(saved) >= args.max_states:
                    break
            if term or trunc or (args.idle and t - last_gain >= args.idle):
                break
        print(f"ep {ep:02d} (k={k:02d}): best_wp={best_wp}, saved={ep_saved}, total={len(saved)}", flush=True)

    env.close()
    manifest = {
        "model": args.model, "min_wp": args.min_wp, "max_wp": args.max_wp,
        "noop_max": args.noop_max, "seed": args.seed, "count": len(saved), "states": saved,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Saved {len(saved)} frontier states to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
