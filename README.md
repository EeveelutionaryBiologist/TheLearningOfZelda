# The Learning of Zelda (`loz_harness`)

Vision-parity 15 Hz RL harness for *The Legend of Zelda* (NES) built over `triforce._native.Game` (zero Rust edits), designed for the `Cerebellum` / `Cortex` / `Hippocampus` two-layer architecture from [TrainingOfTheAgent](https://github.com/EeveelutionaryBiologist/TrainingOfTheAgent).

## Prerequisites

- Sibling `../triforce` ([Triforce](https://github.com/DarkAutumn/triforce), all credit belongs to [DarkAutumn](https://github.com/DarkAutumn)) checkout with compiled `triforce/triforce/_native.abi3.so`
- *The Legend of Zelda (USA)* Rev 0 (`PRG0`) ROM (128 KiB PRG payload SHA-1 `a12d74c73a0481599a5d832361d168f4737bbcf6`), placed in `../Rom/*.nes`, `../triforce/roms/zelda.nes`, or pointed to by `TRIFORCE_ROM`.

## Architecture Highlights

- **Action space (`MultiDiscrete([5, 6])` @ 15 Hz, `frame_skip = 4`):** `move_face` (`IDLE, N, S, W, E`) × `use_weapon` (`NONE, SWORD_A, BOMB_B, BOOMERANG_B, ARROW_B, CANDLE_B`) with fair `allow_move` (`game.mask[11:15]` + cave-mouth hysteresis latch) and fair HUD/pose `allow_weapon` (keeping `SWORD_A` unmasked during invisible Bubble curses).
- **Turn-assisted micro-stepping (`stepper.py`):** Automatic `START` sub-screen B-item switching (0 gameplay frames charged), `$394` off-grid turn alignment before `A`/`B`, automatic skip of uncontrollable scroll/transition modes, and optional `[4, 240, 256, 3]` RGB capture (`render=True`).
- **Vision-parity `zobs_v1` (`obs.py`, `grid.py`, `intent.py`):** Strictly visual features (zero analytical trajectory forecasts, zero hidden enemy HP/RNG/Bubble timers, 4-frame finite-diff velocities, explicit enemy flank `(flank_cos, flank_sin)`, intact uncracked bomb walls identical to solid walls, submerged/burrowed/off-screen enemies omitted, fair `22×32` Dijkstra `goal_grid`).
- **Privileged side-channel (`PrivilegedTracker`):** Separate training/eval telemetry (`effective_enemy_hp` with Zol=3.0 split accounting, damage dealt/taken, `bubble_touched`, kills by enemy type, wasted bombs, shield blocks).

## Quick Commands

```bash
# Run fairness, Vision-parity, and live emulator tests
uv run pytest -v

# Multi-worker throughput benchmark (14 workers, 112 envs)
uv run loz-harness bench --envs 112 --workers 14 --steps 300 --policy uniform

# Goal 0 baseline evaluations (null, uniform, sticky:8) + record transcripts
uv run loz-harness eval --suite sanity --state 1_53s_0 --policy uniform --episodes 200 --record 5 --out recordings
uv run loz-harness eval --suite goal0 --policy sticky:8 --episodes 200

# Deterministically verify recorded transcripts
uv run loz-harness replay recordings/*.json

# Watch replays in the browser (includes Cortex thought/decision & Hippocampus memory trace stream)
uv run loz-harness view recordings --port 8765 --open
```
