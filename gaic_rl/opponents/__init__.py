"""C++ strategy opponents loaded as shared libraries via ctypes."""

import ctypes
import json
import os
from pathlib import Path

_LIB_DIR = Path(__file__).parent
_EXT = ".dylib" if os.uname().sysname == "Darwin" else ".so"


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
