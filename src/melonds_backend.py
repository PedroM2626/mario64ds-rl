"""melonDS DS (`melondsds_libretro.dll`) x64-JIT backend via ctypes for Mario 64 DS.

Ported from the `mario-ds` repository and adapted for `Mario64DSEnv` / `Sm64DsState`:
  - Zero external BIOS required (uses melonDS DS built-in FreeBIOS).
  - Zero C/C++ compiler required: loads `data/cores/melondsds_libretro.dll`
    (auto-downloaded from the official Libretro buildbot if absent).
  - x64 dynamic recompiler (JIT) enabled natively (`melonds_jit_enable=enabled`).
  - Direct zero-copy 4 MiB ARM9 main-RAM view (`retro_get_memory_data(SYSTEM_RAM)`).
  - Native `XRGB8888` framebuffer (little-endian BGRX) matches DeSmuME's
    `display_buffer_as_rgbx()` layout with zero channel swizzle.
  - In-memory savestate cache (`retro_unserialize`) and clean teardown.
  - Optional SRAM/EEPROM `.sav`/`.srm` loading for booting into unlocked saves (e.g. 70-star TTC).
"""
from __future__ import annotations

import ctypes
from ctypes import (
    CFUNCTYPE, POINTER, Structure, c_bool, c_char_p, c_int, c_int16,
    c_size_t, c_uint, c_uint8, c_void_p, byref, cast,
)
import io
import os
import shutil
import struct
import tempfile
import urllib.request
import zipfile

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE_REL = os.path.join("data", "cores", "melondsds_libretro.dll")
CORE_URL_WIN64 = (
    "https://buildbot.libretro.com/nightly/windows/x86_64/latest/"
    "melondsds_libretro.dll.zip"
)

RAM_BASE = 0x02000000
RAM_SIZE = 0x00400000  # 4 MiB DS main RAM

# Libretro constants
_ENV_GET_CAN_DUPE = 3
_ENV_GET_SYSTEM_DIRECTORY = 9
_ENV_SET_PIXEL_FORMAT = 10
_ENV_GET_VARIABLE = 15
_ENV_GET_VARIABLE_UPDATE = 17
_ENV_GET_LOG_INTERFACE = 27
_ENV_GET_SAVE_DIRECTORY = 31
_ENV_GET_INPUT_BITMASKS = 51
_ENV_GET_CORE_OPTIONS_VERSION = 52

_MEM_SAVE_RAM = 0
_MEM_SYSTEM_RAM = 2
_DEV_JOYPAD = 1
_DEV_POINTER = 6
_PTR_X = 0
_PTR_Y = 1
_PTR_PRESSED = 2

# Map DeSmuME KEYINPUT bit index (0..11) -> Libretro RETRO_DEVICE_ID_JOYPAD_*
# DeSmuME keymask bits: 0:A, 1:B, 2:SELECT, 3:START, 4:RIGHT, 5:LEFT, 6:UP, 7:DOWN, 8:R, 9:L, 10:X, 11:Y
# Libretro joypad IDs:  0:B, 1:Y, 2:SELECT, 3:START, 4:UP, 5:DOWN, 6:LEFT, 7:RIGHT, 8:A, 9:X, 10:L, 11:R
DS_BIT_TO_LIBRETRO_JOY = {
    0: 8,   # A
    1: 0,   # B
    2: 2,   # SELECT
    3: 3,   # START
    4: 7,   # RIGHT
    5: 6,   # LEFT
    6: 4,   # UP
    7: 5,   # DOWN
    8: 11,  # R
    9: 10,  # L
    10: 9,  # X
    11: 1,  # Y
}


class _RetroGameInfo(Structure):
    _fields_ = [
        ("path", c_char_p),
        ("data", c_void_p),
        ("size", c_size_t),
        ("meta", c_char_p),
    ]


class _RetroVariable(Structure):
    _fields_ = [("key", c_char_p), ("value", c_char_p)]


class _RetroLogCallback(Structure):
    _fields_ = [("log", c_void_p)]


_LOG_CB_T = CFUNCTYPE(None, c_int, c_char_p)
_ENV_CB_T = CFUNCTYPE(c_bool, c_uint, c_void_p)
_VID_CB_T = CFUNCTYPE(None, c_void_p, c_uint, c_uint, c_size_t)
_AUD_S_CB_T = CFUNCTYPE(None, c_int16, c_int16)
_AUD_B_CB_T = CFUNCTYPE(c_size_t, POINTER(c_int16), c_size_t)
_INP_P_CB_T = CFUNCTYPE(None)
_INP_S_CB_T = CFUNCTYPE(c_int16, c_uint, c_uint, c_uint, c_uint)


def bus_to_ram_offset(addr: int) -> int:
    """Translate DS ARM9 main-RAM bus address (0x02000000..0x023FFFFF) to 0-based offset."""
    if RAM_BASE <= addr < RAM_BASE + RAM_SIZE:
        return addr - RAM_BASE
    if 0 <= addr < RAM_SIZE:
        return addr
    raise ValueError(f"Address 0x{addr:08X} is outside DS main RAM (0x02000000..0x023FFFFF)")


def keymask_to_libretro_set(mask: int) -> set[int]:
    """Convert a DeSmuME keymask integer to a set of Libretro joypad button IDs."""
    return {
        DS_BIT_TO_LIBRETRO_JOY[bit]
        for bit in range(12)
        if (mask & (1 << bit))
    }


def default_melonds_state_path(desmume_state_path: str) -> str:
    """Derive a per-track `.melonds` savestate path (preserving `.ds1`/`.ds8` in the filename)."""
    if desmume_state_path.lower().endswith(".melonds"):
        return desmume_state_path
    return desmume_state_path + ".melonds"


def ensure_melonds_core(core_path: str | None = None) -> str:
    """Return path to `melondsds_libretro.dll`, downloading it from Libretro buildbot if absent."""
    target = core_path if (core_path and os.path.isabs(core_path)) else os.path.join(ROOT_DIR, core_path or CORE_REL)
    if os.path.exists(target):
        return target
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with urllib.request.urlopen(CORE_URL_WIN64, timeout=60) as resp:
        zbytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        dll_members = [n for n in zf.namelist() if n.lower().endswith(".dll")]
        if not dll_members:
            raise RuntimeError("No DLL found in melondsds_libretro archive")
        with zf.open(dll_members[0]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return target


class _MelonDSInput:
    def __init__(self):
        self._mask = 0
        self._held: set[int] = set()
        self._touch_pressed = False
        self._touch_x = 0
        self._touch_y = 0

    def keypad_get(self) -> int:
        return self._mask

    def keypad_update(self, keys: int) -> int:
        self._mask = int(keys) & 0x0FFF
        self._held = keymask_to_libretro_set(self._mask)
        return self._mask

    def keypad_add_key(self, key: int):
        self.keypad_update(self._mask | int(key))

    def keypad_rm_key(self, key: int):
        self.keypad_update(self._mask & ~int(key))

    def touch_set_pos(self, x: int, y: int):
        self._touch_x = int(x)
        self._touch_y = int(y)
        self._touch_pressed = True

    def touch_release(self):
        self._touch_pressed = False


class _MelonDSMemory:
    def __init__(self, emu: "MelonDSEmulator"):
        self._emu = emu

    def read(self, start: int, end: int, size: int = 1, signed: bool = False):
        ram = self._emu._ram
        if ram is None:
            raise RuntimeError("melonDS ROM not opened")
        off_start = bus_to_ram_offset(start)
        if start == end:
            fmt = {
                (1, False): "<B", (1, True): "<b",
                (2, False): "<H", (2, True): "<h",
                (4, False): "<I", (4, True): "<i",
            }.get((size, bool(signed)))
            if fmt is None:
                raise ValueError(f"Unsupported read size: {size}")
            return int(struct.unpack_from(fmt, ram, off_start)[0])
        off_end = bus_to_ram_offset(end)
        raw = bytes(ram[off_start:off_end])
        if size == 1 and not signed:
            return raw
        dtype = {
            (1, True): "<i1", (1, False): "<u1",
            (2, True): "<i2", (2, False): "<u2",
            (4, True): "<i4", (4, False): "<u4",
        }[(size, bool(signed))]
        return np.frombuffer(raw, dtype=dtype).tolist()

    def write(self, start: int, end: int, size: int, values):
        ram = self._emu._ram
        if ram is None:
            raise RuntimeError("melonDS ROM not opened")
        off_start = bus_to_ram_offset(start)
        if start == end:
            val = values[0] if isinstance(values, (list, tuple)) else int(values)
            fmt = {1: "<B", 2: "<H", 4: "<I"}.get(size)
            if fmt is None:
                raise ValueError(f"Unsupported write size: {size}")
            mask = (1 << (8 * size)) - 1
            struct.pack_into(fmt, ram, off_start, int(val) & mask)
        else:
            b = bytes(values)
            ram[off_start:off_start + len(b)] = np.frombuffer(b, dtype=np.uint8)


class _MelonDSSavestate:
    def __init__(self, emu: "MelonDSEmulator"):
        self._emu = emu
        self._cache: dict[str, bytes] = {}

    def load_file(self, file_name: str):
        if self._emu._lib is None or not self._emu._loaded:
            raise RuntimeError("melonDS ROM not opened")
        data = self._cache.get(file_name)
        if data is None:
            if not os.path.exists(file_name):
                raise FileNotFoundError(
                    f"melonDS savestate not found: {file_name} "
                    f"(DeSmuME .ds* savestates are incompatible with melonDS; create a .melonds savestate first)"
                )
            with open(file_name, "rb") as f:
                data = f.read()
            self._cache[file_name] = data
        buf = ctypes.create_string_buffer(data, len(data))
        if not self._emu._lib.retro_unserialize(buf, len(data)):
            raise RuntimeError(f"melonDS retro_unserialize failed for {file_name}")
        self._emu.input.keypad_update(0)

    def save_file(self, file_name: str):
        if self._emu._lib is None or not self._emu._loaded:
            raise RuntimeError("melonDS ROM not opened")
        ser_size = self._emu._lib.retro_serialize_size()
        buf = ctypes.create_string_buffer(ser_size)
        if not self._emu._lib.retro_serialize(buf, ser_size):
            raise RuntimeError("melonDS retro_serialize failed")
        os.makedirs(os.path.dirname(os.path.abspath(file_name)), exist_ok=True)
        raw = buf.raw
        with open(file_name, "wb") as f:
            f.write(raw)
        self._cache[file_name] = raw


class MelonDSEmulator:
    """DeSmuME-compatible wrapper around `melondsds_libretro.dll` (x64 JIT)."""

    def __init__(self, core_path: str | None = None, jit: bool = True,
                 threaded_renderer: bool = False):
        dll_path = ensure_melonds_core(core_path)
        self._tmp_sys = tempfile.mkdtemp(prefix="melonds_sys_")
        self._tmp_save = tempfile.mkdtemp(prefix="melonds_save_")
        self._sys_b = self._tmp_sys.encode("utf-8")
        self._save_b = self._tmp_save.encode("utf-8")

        self._vars = {
            b"melonds_jit_enable": b"enabled" if jit else b"disabled",
            b"melonds_jit_block_size": b"32",
            b"melonds_jit_branch_optimisations": b"enabled",
            b"melonds_jit_literal_optimisations": b"enabled",
            b"melonds_jit_fast_memory": b"enabled",
            b"melonds_render_mode": b"software",
            b"melonds_threaded_renderer": b"enabled" if threaded_renderer else b"disabled",
            b"melonds_boot_mode": b"direct",
            b"melonds_console_mode": b"ds",
            b"melonds_screen_layout1": b"top-bottom",
            b"melonds_touch_mode": b"touch",
            b"melonds_show_cursor": b"never",
            b"melonds_show_bios_warnings": b"disabled",
            b"melonds_show_unsupported_features": b"disabled",
            b"melonds_show_mic_state": b"disabled",
            b"melonds_show_camera_state": b"disabled",
            b"melonds_show_current_layout": b"disabled",
            b"melonds_show_sensor_reading": b"disabled",
        }
        self._keep_refs = [self._sys_b, self._save_b] + list(self._vars.values())

        self._input = _MelonDSInput()
        self._memory = _MelonDSMemory(self)
        self._savestate = _MelonDSSavestate(self)
        self._ram: np.ndarray | None = None
        self._rom_buf = None
        self._loaded = False
        self._frame_buf = np.zeros((384, 256, 4), dtype=np.uint8)
        self._capture_video = True

        @_LOG_CB_T
        def _log_cb(level, fmt):
            pass

        @_ENV_CB_T
        def _env_cb(cmd, data):
            if cmd == _ENV_GET_SYSTEM_DIRECTORY:
                cast(data, POINTER(c_char_p))[0] = self._sys_b
                return True
            if cmd == _ENV_GET_SAVE_DIRECTORY:
                cast(data, POINTER(c_char_p))[0] = self._save_b
                return True
            if cmd == _ENV_GET_CAN_DUPE:
                cast(data, POINTER(c_bool))[0] = True
                return True
            if cmd == _ENV_SET_PIXEL_FORMAT:
                return True
            if cmd == _ENV_GET_CORE_OPTIONS_VERSION:
                cast(data, POINTER(c_uint))[0] = 0
                return True
            if cmd == _ENV_GET_VARIABLE:
                rv = cast(data, POINTER(_RetroVariable))[0]
                if rv.key in self._vars:
                    cast(data, POINTER(_RetroVariable))[0].value = self._vars[rv.key]
                    return True
                return False
            if cmd == _ENV_GET_VARIABLE_UPDATE:
                cast(data, POINTER(c_bool))[0] = False
                return True
            if cmd == _ENV_GET_LOG_INTERFACE:
                cast(data, POINTER(_RetroLogCallback))[0].log = cast(_log_cb, c_void_p)
                return True
            if cmd == _ENV_GET_INPUT_BITMASKS:
                return False
            return False

        @_VID_CB_T
        def _vid_cb(data, width, height, pitch):
            if not self._capture_video or not data:
                return
            if width == 256 and height == 384 and pitch == 1024:
                ctypes.memmove(self._frame_buf.ctypes.data, data, 256 * 384 * 4)

        @_AUD_S_CB_T
        def _aud_s_cb(l, r):
            pass

        @_AUD_B_CB_T
        def _aud_b_cb(data, frames):
            return frames

        @_INP_P_CB_T
        def _inp_p_cb():
            pass

        @_INP_S_CB_T
        def _inp_s_cb(port, device, index, id_):
            if port != 0:
                return 0
            if device == _DEV_JOYPAD:
                return 1 if id_ in self._input._held else 0
            if device == _DEV_POINTER:
                if id_ == _PTR_PRESSED:
                    return 1 if self._input._touch_pressed else 0
                if id_ == _PTR_X:
                    return int((self._input._touch_x / 256.0) * 65534.0 - 32767.0)
                if id_ == _PTR_Y:
                    full_y = 192.0 + self._input._touch_y
                    return int((full_y / 384.0) * 65534.0 - 32767.0)
            return 0

        self._cbs = (_log_cb, _env_cb, _vid_cb, _aud_s_cb, _aud_b_cb, _inp_p_cb, _inp_s_cb)

        lib = ctypes.CDLL(dll_path)
        lib.retro_load_game.restype = c_bool
        lib.retro_get_memory_data.restype = c_void_p
        lib.retro_get_memory_size.restype = c_size_t
        lib.retro_serialize_size.restype = c_size_t
        lib.retro_serialize.argtypes = [c_void_p, c_size_t]
        lib.retro_serialize.restype = c_bool
        lib.retro_unserialize.argtypes = [c_void_p, c_size_t]
        lib.retro_unserialize.restype = c_bool

        lib.retro_set_environment(_env_cb)
        lib.retro_set_video_refresh(_vid_cb)
        lib.retro_set_audio_sample(_aud_s_cb)
        lib.retro_set_audio_sample_batch(_aud_b_cb)
        lib.retro_set_input_poll(_inp_p_cb)
        lib.retro_set_input_state(_inp_s_cb)
        lib.retro_init()
        self._lib = lib

    @property
    def input(self):
        return self._input

    @property
    def memory(self):
        return self._memory

    @property
    def savestate(self):
        return self._savestate

    def open(self, rom_path: str, save_path: str | None = None):
        if not os.path.exists(rom_path):
            raise FileNotFoundError(f"ROM not found: {rom_path}")
        if save_path and os.path.exists(save_path):
            stem = os.path.splitext(os.path.basename(rom_path))[0]
            for ext in (".srm", ".sav"):
                shutil.copy2(save_path, os.path.join(self._tmp_save, stem + ext))
        with open(rom_path, "rb") as f:
            rom_bytes = f.read()
        self._rom_buf = ctypes.create_string_buffer(rom_bytes, len(rom_bytes))
        rom_path_b = rom_path.encode("utf-8")
        self._keep_refs.append(rom_path_b)
        gi = _RetroGameInfo(
            path=rom_path_b,
            data=cast(self._rom_buf, c_void_p),
            size=len(rom_bytes),
            meta=None,
        )
        if not self._lib.retro_load_game(byref(gi)):
            raise RuntimeError(f"melonDS retro_load_game failed for {rom_path}")
        self._loaded = True
        if save_path and os.path.exists(save_path):
            sram_ptr = self._lib.retro_get_memory_data(_MEM_SAVE_RAM)
            sram_size = self._lib.retro_get_memory_size(_MEM_SAVE_RAM)
            if sram_ptr and sram_size > 0:
                with open(save_path, "rb") as f:
                    sbytes = f.read(sram_size)
                ctypes.memmove(sram_ptr, sbytes, len(sbytes))
                self._lib.retro_reset()
        ram_ptr = self._lib.retro_get_memory_data(_MEM_SYSTEM_RAM)
        ram_size = self._lib.retro_get_memory_size(_MEM_SYSTEM_RAM)
        if not ram_ptr or ram_size < RAM_SIZE:
            raise RuntimeError(f"melonDS SYSTEM_RAM unavailable (ptr={ram_ptr}, size={ram_size})")
        self._ram = np.ctypeslib.as_array((c_uint8 * ram_size).from_address(ram_ptr))

    def volume_set(self, volume: int):
        pass

    def gpu_set_layer_sub_enable_state(self, layer: int, state: bool):
        pass

    def skip_next_frame(self):
        pass

    def cycle(self, with_joystick: bool = False):
        self._lib.retro_run()

    def display_buffer_as_rgbx(self) -> memoryview:
        """Return (384, 256, 4) BGRX buffer (native XRGB8888 matches DeSmuME)."""
        return memoryview(self._frame_buf)

    def destroy(self):
        if self._lib is not None:
            try:
                if self._loaded:
                    self._lib.retro_unload_game()
                    self._loaded = False
                self._lib.retro_deinit()
            except Exception:
                pass
            self._lib = None
            self._ram = None
        for d in (self._tmp_sys, self._tmp_save):
            shutil.rmtree(d, ignore_errors=True)
