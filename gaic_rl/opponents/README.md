# C++ Opponents

Compiled C++ strategies from the GAIC competition, wrapped as shared libraries
for use as training opponents in the RL env.

## Build

```bash
cd gaic_rl/opponents && make
```

## Adding a new strategy

1. Copy `main_vN.cpp` from `../gaic/strategies/`
2. Create `stratN_lib.cpp` wrapper (see existing ones as template)
3. Add to Makefile
4. Register in `space_miners_env.py` opponent dispatch
