"""Unit and integration tests for the melonDS DS (`melondsds_libretro.dll`) backend."""
import os

import numpy as np
import pytest

from src.melonds_backend import (
    CORE_REL,
    RAM_BASE,
    RAM_SIZE,
    ROOT_DIR,
    MelonDSEmulator,
    bus_to_ram_offset,
    default_melonds_state_path,
    keymask_to_libretro_set,
)


def test_bus_to_ram_offset_valid_and_invalid():
    assert bus_to_ram_offset(RAM_BASE) == 0
    assert bus_to_ram_offset(0x0217F714) == 0x0017F714
    assert bus_to_ram_offset(RAM_BASE + RAM_SIZE - 4) == RAM_SIZE - 4
    assert bus_to_ram_offset(0x100) == 0x100
    with pytest.raises(ValueError):
        bus_to_ram_offset(0x03000000)
    with pytest.raises(ValueError):
        bus_to_ram_offset(-1)


def test_keymask_to_libretro_set_mapping():
    assert keymask_to_libretro_set(0) == set()
    # DeSmuME bit 0 = A -> Libretro 8; bit 1 = B -> Libretro 0; bit 6 = UP -> Libretro 4
    assert keymask_to_libretro_set(1 << 0) == {8}
    assert keymask_to_libretro_set(1 << 1) == {0}
    assert keymask_to_libretro_set((1 << 6) | (1 << 1)) == {4, 0}


def test_default_melonds_state_path_preserves_track_suffix():
    p = "data/Super Mario 64 DS (USA) (Rev 1).ds8"
    assert default_melonds_state_path(p) == p + ".melonds"
    assert default_melonds_state_path(p + ".melonds") == p + ".melonds"


def test_ref_env_kwargs_passes_backend():
    from scripts.train_btr import ref_env_kwargs

    assert ref_env_kwargs("ds8")["backend"] == "desmume"
    assert ref_env_kwargs("ds8", backend="melonds")["backend"] == "melonds"


def test_env_rejects_unknown_backend():
    from src.env import Mario64DSEnv

    with pytest.raises(ValueError, match="unknown backend"):
        Mario64DSEnv(rom_path="x.nds", state_path="x.ds1", backend="invalid")


@pytest.mark.skipif(
    not (
        os.path.exists(os.path.join(ROOT_DIR, CORE_REL))
        and os.path.exists(os.path.join(ROOT_DIR, "data", "Super Mario 64 DS (USA) (Rev 1).nds"))
    ),
    reason="requires local SM64DS ROM and melondsds_libretro.dll",
)
def test_melonds_sm64ds_boot_ram_and_reset_roundtrip(tmp_path):
    from src.envs import rom_path
    from src.ram_state import POS_X_ADDR

    emu = MelonDSEmulator(jit=True, threaded_renderer=False)
    try:
        emu.open(rom_path())
        for _ in range(30):
            emu.cycle()
        # Zero-copy RAM read and framebuffer shape check
        val = emu.memory.read(POS_X_ADDR, POS_X_ADDR, 4, False)
        assert isinstance(val, int)
        frame = np.frombuffer(emu.display_buffer_as_rgbx(), dtype=np.uint8).reshape((384, 256, 4))
        assert frame.shape == (384, 256, 4)
        st = str(tmp_path / "test.melonds")
        emu.savestate.save_file(st)
        emu.savestate.load_file(st)
        emu.cycle()
    finally:
        emu.destroy()
