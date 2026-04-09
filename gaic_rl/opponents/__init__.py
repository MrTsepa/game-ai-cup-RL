"""C++ strategy opponents loaded as shared libraries or subprocess binaries."""

import ctypes
import json
import os
import subprocess
from pathlib import Path

_LIB_DIR = Path(__file__).parent
_EXT = ".dylib" if os.uname().sysname == "Darwin" else ".so"

# Search path for compiled strategy binaries (stdin/stdout protocol)
_GAIC_STRATEGIES = Path(__file__).parent.parent.parent.parent / "gaic" / "strategies"


class CppOpponent:
    """Wraps a compiled C++ strategy shared library."""

    def __init__(self, name):
        lib_path = _LIB_DIR / f"{name}{_EXT}"
        if not lib_path.exists():
            raise FileNotFoundError(f"Opponent library not found: {lib_path}. Run 'make' in {_LIB_DIR}")
        self._lib = ctypes.CDLL(str(lib_path))

        # void init(const char*)
        self._init = self._lib[f"{name}_init"]
        self._init.argtypes = [ctypes.c_char_p]
        self._init.restype = None

        # const char* get_action(const char*)
        self._get_action = self._lib[f"{name}_get_action"]
        self._get_action.argtypes = [ctypes.c_char_p]
        self._get_action.restype = ctypes.c_char_p

        # void reset()
        self._reset = self._lib[f"{name}_reset"]
        self._reset.argtypes = []
        self._reset.restype = None

    def init(self, player_index, width, height):
        init_data = json.dumps({
            "player_index": player_index,
            "width": width,
            "height": height,
        })
        self._init(init_data.encode())

    def get_action(self, game_state_dict):
        """Get action from C++ strategy given a game state dict.

        The state dict must have the format expected by the strategy:
        {"player": {"ships": [...]}, "opponent": {"ships": [...]}, "asteroids": [...]}
        """
        state_json = json.dumps(game_state_dict)
        result = self._get_action(state_json.encode())
        return json.loads(result.decode())

    def reset(self):
        self._reset()


class SubprocessOpponent:
    """Wraps a compiled C++ strategy binary using stdin/stdout protocol."""

    def __init__(self, name):
        # name like "strategy_5" or "strategy_18"
        bin_path = _GAIC_STRATEGIES / name / "main"
        if not bin_path.exists():
            raise FileNotFoundError(f"Strategy binary not found: {bin_path}")
        self._bin_path = str(bin_path)
        self._proc = None

    def init(self, player_index, width, height):
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
        self._proc = subprocess.Popen(
            [self._bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        init_data = json.dumps({
            "player_index": player_index,
            "width": width,
            "height": height,
        })
        self._proc.stdin.write((init_data + "\n").encode())
        self._proc.stdin.flush()
        # Read READY
        self._proc.stdout.readline()

    def get_action(self, game_state_dict):
        state_json = json.dumps(game_state_dict)
        self._proc.stdin.write((state_json + "\n").encode())
        self._proc.stdin.flush()
        result = self._proc.stdout.readline().decode().strip()
        return json.loads(result)

    def reset(self):
        # Restart the process for a new game
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None

    def __del__(self):
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
