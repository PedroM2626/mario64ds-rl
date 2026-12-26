"""Build native melonDS DS (.melonds) savestates for all SM64DS tracks.

Generates ``<rom_stem>.ds{1,2,3,8,9}.melonds`` directly inside ``melonDS DS``
(x64 JIT) from the local ROM and battery save (auto-extracting the 8 KiB raw
EEPROM ``.sav`` from DeSmuME's ``.dsv`` when needed):

  - ds1.melonds: Cool, Cool Mountain slide (level ID 0x0B, course_id=11)
  - ds2.melonds: The Princess's Secret Slide (level ID 0x1D, course_id=5)
  - ds3.melonds: Tall, Tall Mountain slide (level ID 0x17, course_id=3)
  - ds8.melonds: Tick Tock Clock entry (level ID 0x1B, course_id=14)
  - ds9.melonds: Tick Tock Clock star-jump platform (level ID 0x1B, course_id=14)

How level entry works:
  Mario walks from the Castle Grounds spawn across the bridge to Peach's Castle
  front door. For the single warp transition, two ARM9 instructions at
  ``0x020A8DAC`` / ``0x020A8DD0`` (USA Rev 1 level-warp loader) are temporarily
  patched to ``MOV R1, #<level_id>`` / ``MOV R1, #0``, then immediately
  restored to their original opcodes (``0xE1A01C22`` / ``0xE20210FF``) as soon
  as the level loads. Every saved ``.melonds`` file therefore contains 100%
  unmodified vanilla game RAM initialized by SM64DS's own native level loader.

Usage:
  python tools/build_melonds_states.py
  python tools/build_melonds_states.py --states ds8 ds9
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.env import Mario64DSEnv
from src.melonds_backend import MelonDSEmulator, default_melonds_state_path
from src.ram_state import POS_X_ADDR, POS_Y_ADDR, POS_Z_ADDR, SCALE, Sm64DsState

DEFAULT_ROM = "data/Super Mario 64 DS (USA) (Rev 1).nds"
DEFAULT_SAV = "data/Super Mario 64 DS (USA) (Rev 1).sav"
DEFAULT_DSV = "data/Desmume/Battery/Super Mario 64 DS (USA) (Rev 1).dsv"

# DeSmuME / libretro key bitmasks (matching src/melonds_backend.py)
KEY_A = 1 << 0
KEY_RIGHT = 1 << 4
KEY_LEFT = 1 << 5
KEY_UP = 1 << 6
KEY_L = 1 << 9
KEY_Y = 1 << 11

# SM64DS USA Rev 1 ARM9 warp instruction addresses & original opcodes
WARP_GUARD_ADDR = 0x020A8DA8
WARP_GUARD_OPCODE = 0xE1A00422
WARP_LEVEL_ADDR = 0x020A8DAC
WARP_LEVEL_ORIG = 0xE1A01C22
WARP_ENTRANCE_ADDR = 0x020A8DD0
WARP_ENTRANCE_ORIG = 0xE20210FF

# Target starting positions measured from the reference DeSmuME .ds* savestates
REF_TARGETS = {
    "ds1": {"lid": 0x0B, "star_select": True, "course_id": 11,
            "target_pos": np.array([-4444.5, 6409.8, -5976.6])},
    "ds2": {"lid": 0x1D, "star_select": False, "course_id": 5,
            "target_pos": np.array([2144.9, 5802.8, -5500.0])},
    "ds3": {"lid": 0x17, "star_select": True, "course_id": 3,
            "target_pos": np.array([10012.9, 12697.5, 11114.6])},
    "ds8": {"lid": 0x1B, "star_select": True, "course_id": 14,
            "target_pos": np.array([1470.0, -4710.0, 128.0])},
    "ds9": {"lid": 0x1B, "star_select": True, "course_id": 14,
            "target_pos": np.array([2342.5, 6885.7, 2351.1])},
}


def ensure_sav(sav_path: str, dsv_path: str) -> str:
    """Return a raw 8 KiB .sav path, extracting from DeSmuME .dsv if needed."""
    sp = Path(sav_path)
    if sp.exists() and sp.stat().st_size == 8192:
        return str(sp)
    dp = Path(dsv_path)
    if not dp.exists():
        raise FileNotFoundError(
            f"Neither {sav_path} nor {dsv_path} exists; cannot boot a populated save file."
        )
    raw = dp.read_bytes()
    if len(raw) < 8192:
        raise ValueError(f"Unexpected .dsv size ({len(raw)} bytes): {dsv_path}")
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_bytes(raw[:8192])
    return str(sp)


def _step(emu: MelonDSEmulator, n: int):
    for _ in range(n):
        emu.cycle(with_joystick=False)


def _tap(emu: MelonDSEmulator, x: int, y: int, hold: int = 6, wait: int = 120):
    emu.input.touch_set_pos(x, y)
    _step(emu, hold)
    emu.input.touch_release()
    _step(emu, wait)


def _boot_to_castle_door(emu: MelonDSEmulator, tmp_door_path: str):
    """Boot ROM+SAV -> Title -> Adventure -> File A -> walk to Castle front door."""
    _step(emu, 220)
    _tap(emu, 128, 128, hold=6, wait=560)   # Touch To Start
    _tap(emu, 128, 170, hold=6, wait=150)   # Adventure
    _tap(emu, 45, 80, hold=6, wait=360)     # File A (70 stars)

    guard = emu.memory.read(WARP_GUARD_ADDR, WARP_GUARD_ADDR, 4, False)
    if guard != WARP_GUARD_OPCODE:
        raise RuntimeError(
            f"Expected USA Rev 1 warp guard {hex(WARP_GUARD_OPCODE)} at "
            f"{hex(WARP_GUARD_ADDR)}, got {hex(guard)}."
        )

    # Walk Mario from Castle Grounds spawn across the bridge right up to the front door
    emu.input.keypad_update(KEY_UP | KEY_RIGHT | KEY_Y)
    _step(emu, 22)
    emu.input.keypad_update(KEY_UP | KEY_Y)
    _step(emu, 360)
    emu.input.keypad_update(KEY_UP | KEY_LEFT | KEY_Y)
    _step(emu, 25)
    emu.input.keypad_update(KEY_UP | KEY_Y)
    _step(emu, 40)
    emu.input.keypad_update(0)
    emu.savestate.save_file(tmp_door_path)


def _warp_to_level(emu: MelonDSEmulator, tmp_door_path: str, lid: int, star_select: bool):
    """Warp cleanly through the castle front door into ``lid`` and restore opcodes."""
    emu.savestate.load_file(tmp_door_path)
    assert emu.memory.read(WARP_GUARD_ADDR, WARP_GUARD_ADDR, 4, False) == WARP_GUARD_OPCODE
    emu.memory.write(WARP_LEVEL_ADDR, WARP_LEVEL_ADDR, 4, 0xE3A01000 | int(lid))
    emu.memory.write(WARP_ENTRANCE_ADDR, WARP_ENTRANCE_ADDR, 4, 0xE3A01000)

    emu.input.keypad_update(KEY_UP | KEY_Y)
    _step(emu, 120)
    emu.input.keypad_update(0)
    _step(emu, 120)

    # Restore original vanilla ARM9 opcodes immediately
    emu.memory.write(WARP_LEVEL_ADDR, WARP_LEVEL_ADDR, 4, WARP_LEVEL_ORIG)
    emu.memory.write(WARP_ENTRANCE_ADDR, WARP_ENTRANCE_ADDR, 4, WARP_ENTRANCE_ORIG)

    if star_select:
        _step(emu, 180)
        _tap(emu, 128, 128, hold=6, wait=240)  # Tap Mario's face on Star Select
    else:
        _step(emu, 150)


def _advance_to_closest_pos(emu: MelonDSEmulator, st: Sm64DsState,
                            key_mask: int, target_pos: np.ndarray,
                            max_frames: int = 240,
                            tmp_best_path: str | None = None) -> tuple[float, int]:
    """Run ``key_mask`` and save the frame that minimizes 3D distance to ``target_pos``."""
    best_dist = float("inf")
    best_frame = 0
    emu.input.keypad_update(key_mask)
    for f in range(1, max_frames + 1):
        emu.cycle(with_joystick=False)
        pos = st.get_pos_3d()
        d = float(np.linalg.norm(pos - target_pos))
        if d < best_dist:
            best_dist = d
            best_frame = f
            if tmp_best_path is not None:
                emu.input.keypad_update(0)
                emu.savestate.save_file(tmp_best_path)
                emu.input.keypad_update(key_mask)
    emu.input.keypad_update(0)
    if tmp_best_path is not None:
        emu.savestate.load_file(tmp_best_path)
    return best_dist, best_frame


def build_state(emu: MelonDSEmulator, st: Sm64DsState, tmp_dir: str,
                tmp_door_path: str, name: str, out_path: str) -> dict:
    spec = REF_TARGETS[name]
    _warp_to_level(emu, tmp_door_path, spec["lid"], spec["star_select"])

    if name == "ds1":
        # CCM slide: angle slightly up-right so Mario drops onto the ice slide cleanly
        tmp_best = os.path.join(tmp_dir, "best_ds1.melonds")
        dist, frame = _advance_to_closest_pos(
            emu, st, KEY_UP | KEY_RIGHT | KEY_Y, spec["target_pos"],
            max_frames=220, tmp_best_path=tmp_best,
        )
    elif name == "ds2":
        tmp_best = os.path.join(tmp_dir, "best_ds2.melonds")
        dist, frame = _advance_to_closest_pos(
            emu, st, KEY_UP | KEY_Y, spec["target_pos"],
            max_frames=240, tmp_best_path=tmp_best,
        )
    elif name == "ds3":
        tmp_best = os.path.join(tmp_dir, "best_ds3.melonds")
        dist, frame = _advance_to_closest_pos(
            emu, st, KEY_UP | KEY_Y, spec["target_pos"],
            max_frames=220, tmp_best_path=tmp_best,
        )
    elif name == "ds8":
        dist = float(np.linalg.norm(st.get_pos_3d() - spec["target_pos"]))
        frame = 0
    elif name == "ds9":
        # Teleport Mario onto the Tick Tock Clock star-jump platform and center camera
        tp = spec["target_pos"]
        for addr, val in ((POS_X_ADDR, tp[0]), (POS_Y_ADDR, tp[1]), (POS_Z_ADDR, tp[2])):
            emu.memory.write(addr, addr, 4, int(round(val * SCALE)) & 0xFFFFFFFF)
        emu.input.keypad_update(KEY_L)
        _step(emu, 6)
        emu.input.keypad_update(0)
        _step(emu, 30)
        dist = float(np.linalg.norm(st.get_pos_3d() - tp))
        frame = 36
    else:
        raise ValueError(f"Unknown state name: {name}")

    # Sanity-verify unmodified opcodes before saving
    assert emu.memory.read(WARP_LEVEL_ADDR, WARP_LEVEL_ADDR, 4, False) == WARP_LEVEL_ORIG
    assert emu.memory.read(WARP_ENTRANCE_ADDR, WARP_ENTRANCE_ADDR, 4, False) == WARP_ENTRANCE_ORIG

    emu.savestate.save_file(out_path)
    return {
        "state": name,
        "out_path": out_path,
        "course_id": st.get_course_id(),
        "expected_course_id": spec["course_id"],
        "verify_ok": st.verify(),
        "pos_3d": [round(float(x), 1) for x in st.get_pos_3d()],
        "target_pos": [round(float(x), 1) for x in spec["target_pos"]],
        "dist_to_ref": round(float(dist), 1),
        "align_frame": frame,
        "coins": st.get_coins(),
    }


def verify_with_env(rom_path: str, ds_state_path: str, expected_course_id: int) -> dict:
    """Verify the generated .melonds savestate via Mario64DSEnv(backend='melonds')."""
    env = Mario64DSEnv(
        rom_path=rom_path,
        state_path=ds_state_path,
        backend="melonds",
        frameskip=4,
        coin_reward_enabled=False,
    )
    try:
        obs, info = env.reset()
        ram = env.ram
        p0 = ram.get_pos_3d().copy()
        cid = ram.get_course_id()
        ok = ram.verify()
        for _ in range(10):
            obs, r, term, trunc, info = env.step(1)  # hold UP
            if term or trunc:
                break
        p1 = ram.get_pos_3d().copy()
        moved = float(np.linalg.norm(p1 - p0))
        return {
            "env_reset_ok": bool(ok and cid == expected_course_id and obs.shape == (84, 84, 1)),
            "course_id": cid,
            "obs_mean": round(float(obs.mean()), 2),
            "moved_10_steps": round(moved, 1),
        }
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser(description="Build native .melonds savestates for SM64DS.")
    ap.add_argument("--rom", default=DEFAULT_ROM)
    ap.add_argument("--sav", default=DEFAULT_SAV)
    ap.add_argument("--dsv", default=DEFAULT_DSV)
    ap.add_argument("--states", nargs="+", default=["ds1", "ds2", "ds3", "ds8", "ds9"],
                    choices=list(REF_TARGETS.keys()))
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    rom_stem = os.path.splitext(args.rom)[0]
    results = []
    if not args.verify_only:
        sav_path = ensure_sav(args.sav, args.dsv)
        with tempfile.TemporaryDirectory(prefix="melonds_build_") as tmp_dir:
            tmp_door = os.path.join(tmp_dir, "at_door.melonds")
            emu = MelonDSEmulator()
            try:
                emu.open(args.rom, save_path=sav_path)
                st = Sm64DsState(emu)
                print("Booting ROM + SAV to Peach's Castle front door...")
                _boot_to_castle_door(emu, tmp_door)
                for name in args.states:
                    ds_path = f"{rom_stem}.{name}"
                    out_path = default_melonds_state_path(ds_path)
                    print(f"Building {name} -> {out_path} ...")
                    rec = build_state(emu, st, tmp_dir, tmp_door, name, out_path)
                    results.append(rec)
                    print(
                        f"  cid={rec['course_id']} ok={rec['verify_ok']} "
                        f"pos={rec['pos_3d']} dist_to_ref={rec['dist_to_ref']}"
                    )
            finally:
                emu.destroy()
    else:
        for name in args.states:
            ds_path = f"{rom_stem}.{name}"
            results.append({
                "state": name,
                "out_path": default_melonds_state_path(ds_path),
                "expected_course_id": REF_TARGETS[name]["course_id"],
            })

    if not args.no_verify:
        print("\nVerifying all generated .melonds states through Mario64DSEnv(backend='melonds')...")
        for rec in results:
            ds_path = f"{rom_stem}.{rec['state']}"
            v = verify_with_env(args.rom, ds_path, rec["expected_course_id"])
            rec["env_verify"] = v
            print(
                f"  {rec['state']}: env_reset_ok={v['env_reset_ok']} "
                f"cid={v['course_id']} obs_mean={v['obs_mean']} moved={v['moved_10_steps']}"
            )
            if not v["env_reset_ok"]:
                raise SystemExit(f"Verification failed for {rec['state']}: {v}")

    print("\nSummary JSON:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
