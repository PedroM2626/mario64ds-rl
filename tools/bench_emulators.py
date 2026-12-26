"""Controlled throughput and parity benchmark: DeSmuME vs DeSmuME (subscreen-off) vs melonDS DS (x64 JIT).

Measures real Super Mario 64 DS (USA Rev 1) pixel+RAM stepping (`frameskip=4`, matching BTR training)
in single-process (1w) and SubprocVecEnv (4w, 8w) regimes, plus bit-exact pixel/RAM parity between
DeSmuME baseline (`disable_subscreen=False`) and DeSmuME optimized (`disable_subscreen=True`).

Usage:
    .venv\\Scripts\\python.exe tools/bench_emulators.py --out results/emulator_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np  # noqa: E402


def _make_melonds_boot_state(state_path: str):
    """Cold-boot SM64DS in melonDS past the Nintendo logo into live 3D title/demo rendering and save."""
    from src.envs import rom_path
    from src.melonds_backend import MelonDSEmulator

    emu = MelonDSEmulator(jit=True, threaded_renderer=False)
    try:
        emu.open(rom_path())
        # Advance 420 frames (~7s) with A taps to enter live 3D rendering on top screen
        for i in range(420):
            if i in (220, 221, 222, 300, 301, 302):
                emu.input.keypad_add_key(1)  # A
            else:
                emu.input.keypad_update(0)
            emu.cycle()
        emu.input.keypad_update(0)
        emu.savestate.save_file(state_path)
        frame = np.frombuffer(emu.display_buffer_as_rgbx(), dtype=np.uint8).reshape((384, 256, 4))
        top_nonzero = int((frame[:192, :, :3] > 0).sum())
    finally:
        emu.destroy()
    return top_nonzero


def _run_parity_worker(disable_subscreen: bool, n_steps: int) -> dict:
    """Run in a subprocess (DeSmuME allows one emulator per process) and return hashes."""
    from src.env import Mario64DSEnv
    from src.envs import rom_path, savestate_path
    import hashlib

    env = Mario64DSEnv(
        rom_path=rom_path(), state_path=savestate_path("ds8"),
        max_steps=n_steps + 10, frameskip=4, action_set="ref10",
        flow_weight=0.0, dist_reward_enabled=False, black_screen_death=False,
        disable_subscreen=disable_subscreen,
    )
    obs, _ = env.reset(seed=0)
    h = hashlib.sha256(obs.tobytes())
    positions = []
    for t in range(n_steps):
        a = (t * 3 + 1) % 10
        obs, _, term, trunc, info = env.step(a)
        h.update(obs.tobytes())
        pos = info.get("pos_3d")
        if pos is not None:
            positions.append([round(float(v), 4) for v in pos])
        if term or trunc:
            break
    env.close()
    return {"obs_sha256": h.hexdigest(), "steps": len(positions), "last_pos": positions[-1] if positions else None}


def _bench_single(backend: str, state_path: str, disable_subscreen: bool, n_steps: int) -> dict:
    from src.env import Mario64DSEnv
    from src.envs import rom_path

    env = Mario64DSEnv(
        rom_path=rom_path(), state_path=state_path,
        max_steps=n_steps + 50, frameskip=4, action_set="ref10",
        flow_weight=0.0, dist_reward_enabled=False, black_screen_death=False,
        use_ram_death=False, backend=backend, disable_subscreen=disable_subscreen,
    )
    env.reset(seed=0)
    # Warmup (JIT compile + cache)
    for t in range(20):
        env.step(t % 10)
    t0 = time.perf_counter()
    for t in range(n_steps):
        env.step((t + 1) % 10)
    dt = time.perf_counter() - t0
    env.close()
    steps_s = n_steps / dt
    return {"workers": 1, "steps": n_steps, "seconds": round(dt, 3),
            "steps_per_sec": round(steps_s, 2), "game_fps": round(steps_s * 4, 2)}


def _bench_vec(backend: str, state_path: str, disable_subscreen: bool, n_workers: int, steps_per_worker: int) -> dict:
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from src.envs import make_env, rom_path

    vec = SubprocVecEnv([
        make_env(
            rom_path(), state_path, rank=i, seed=0,
            max_steps=steps_per_worker + 50, frameskip=4, monitor=False,
            flow_weight=0.0, dist_reward_enabled=False, black_screen_death=False,
            use_ram_death=False, action_set="ref10",
            backend=backend, disable_subscreen=disable_subscreen,
        )
        for i in range(n_workers)
    ])
    vec.reset()
    acts = np.arange(n_workers) % 10
    for _ in range(10):
        vec.step(acts)
    t0 = time.perf_counter()
    for t in range(steps_per_worker):
        vec.step((acts + t) % 10)
    dt = time.perf_counter() - t0
    vec.close()
    total_steps = n_workers * steps_per_worker
    steps_s = total_steps / dt
    return {"workers": n_workers, "steps": total_steps, "seconds": round(dt, 3),
            "steps_per_sec": round(steps_s, 2), "game_fps": round(steps_s * 4, 2)}


def _run_sub(mode: str, *extra) -> dict:
    cmd = [sys.executable, os.path.abspath(__file__), "--internal", mode, *map(str, extra)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT_DIR)
    if r.returncode != 0:
        raise RuntimeError(f"sub-benchmark {mode} failed rc={r.returncode}:\n{r.stderr[-800:]}")
    for line in reversed(r.stdout.splitlines()):
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:"):])
    raise RuntimeError(f"no BENCH_JSON in output of {mode}:\n{r.stdout[-500:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/emulator_benchmark.json")
    ap.add_argument("--steps-1w", type=int, default=200)
    ap.add_argument("--steps-vec", type=int, default=120)
    ap.add_argument("--internal", nargs="*", default=None)
    args = ap.parse_args()

    if args.internal:
        mode = args.internal[0]
        if mode == "parity":
            res = _run_parity_worker(args.internal[1] == "1", int(args.internal[2]))
        elif mode == "single":
            res = _bench_single(args.internal[1], args.internal[2], args.internal[3] == "1", int(args.internal[4]))
        elif mode == "vec":
            res = _bench_vec(args.internal[1], args.internal[2], args.internal[3] == "1",
                             int(args.internal[4]), int(args.internal[5]))
        else:
            raise SystemExit(f"unknown internal mode {mode}")
        print("BENCH_JSON:" + json.dumps(res), flush=True)
        return

    from src.envs import savestate_path
    from src.melonds_backend import default_melonds_state_path
    ds8 = savestate_path("ds8")
    ds8_melon = default_melonds_state_path(ds8)
    cleanup_melon = False
    if os.path.exists(ds8_melon):
        melon_state = ds8_melon
        melon_scene = "ds8.melonds"
        top_nz = None
        print(f"Using real 3D Tick Tock Clock melonDS state: {melon_state}", flush=True)
    else:
        melon_state = os.path.join(ROOT_DIR, "scratch", "bench_sm64ds.melonds")
        melon_scene = "cold_boot_fallback"
        top_nz = _make_melonds_boot_state(melon_state)
        cleanup_melon = True
        print(f"Created melonDS cold-boot SM64DS state ({top_nz} non-zero top-screen RGB values)", flush=True)

    # 1. Bit-exact DeSmuME parity: disable_subscreen=False vs True
    p_base = _run_sub("parity", "0", "80")
    p_opt = _run_sub("parity", "1", "80")
    parity_ok = (p_base["obs_sha256"] == p_opt["obs_sha256"] and p_base["last_pos"] == p_opt["last_pos"])
    print(f"DeSmuME subscreen-off parity: {'EXACT' if parity_ok else 'MISMATCH'} ({p_base['steps']} steps)", flush=True)

    # 2. Controlled throughput benchmarks (each in its own clean process)
    results = {}
    cases = [
        ("desmume_baseline_1w", ("single", "desmume", ds8, "0", str(args.steps_1w))),
        ("desmume_opt_1w", ("single", "desmume", ds8, "1", str(args.steps_1w))),
        ("melonds_1w", ("single", "melonds", melon_state, "1", str(args.steps_1w))),
        ("desmume_opt_4w", ("vec", "desmume", ds8, "1", "4", str(args.steps_vec))),
        ("melonds_4w", ("vec", "melonds", melon_state, "1", "4", str(args.steps_vec))),
        ("desmume_opt_8w", ("vec", "desmume", ds8, "1", "8", str(args.steps_vec))),
        ("melonds_8w", ("vec", "melonds", melon_state, "1", "8", str(args.steps_vec))),
    ]
    for name, spec in cases:
        res = _run_sub(*spec)
        results[name] = res
        print(f"{name:22s}: {res['steps_per_sec']:7.2f} steps/s ({res['game_fps']:7.2f} game-fps)", flush=True)

    if cleanup_melon and os.path.exists(melon_state):
        os.remove(melon_state)

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "frameskip": 4,
        "melonds_scene": melon_scene,
        "melonds_boot_top_nonzero": top_nz,
        "desmume_subscreen_parity": {"exact": parity_ok, "baseline": p_base, "optimized": p_opt},
        "benchmarks": results,
    }
    os.makedirs(os.path.dirname(os.path.join(ROOT_DIR, args.out)), exist_ok=True)
    with open(os.path.join(ROOT_DIR, args.out), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
