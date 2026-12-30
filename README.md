# The Learning of Zelda (`loz_harness`)

Vision-parity 15 Hz RL harness for *The Legend of Zelda* (NES) built over `triforce._native.Game` (zero Rust edits), designed for the `Cerebellum` / `Cortex` / `Hippocampus` two-layer architecture from [TrainingOfTheAgent](https://github.com/EeveelutionaryBiologist/TrainingOfTheAgent).

## Prerequisites

- Sibling `../triforce` ([Triforce](https://github.com/DarkAutumn/triforce), all credit belongs to [DarkAutumn](https://github.com/DarkAutumn)) checkout with compiled `triforce/triforce/_native.abi3.so`
- *The Legend of Zelda (USA)* Rev 0 (`PRG0`) ROM (128 KiB PRG payload SHA-1 `a12d74c73a0481599a5d832361d168f4737bbcf6`), placed in `../Rom/*.nes`, `../triforce/roms/zelda.nes`, or pointed to by `TRIFORCE_ROM`.

## Architecture Highlights

- **Action space (`MultiDiscrete([5, 6])` @ 15 Hz, `frame_skip = 4`):** `move_face` (`IDLE, N, S, W, E`) × `use_weapon` (`NONE, SWORD_A, BOMB_B, BOOMERANG_B, ARROW_B, CANDLE_B`) with fair `allow_move` (`game.mask[11:15]` + cave-mouth hysteresis latch) and fair HUD/pose `allow_weapon` (keeping `SWORD_A` unmasked during invisible Bubble curses).
- **Turn-assisted micro-stepping & Cortex-owned inventory (`stepper.py`):** `step_15hz` never presses `START` (`0` menu frames during Cerebellum control); Cortex swaps B-items cleanly via `ZeldaSession.equip_item(..., via_menu=True)` and `Intent` authorization flags. Includes `$394` off-grid turn alignment before `A`/`B`, automatic skip of uncontrollable scroll/transition modes, and optional RGB capture (`render=True`).
- **Vision-parity `zobs_v1` (`obs.py`, `grid.py`, `intent.py`):** Strictly visual features (zero analytical trajectory forecasts, zero hidden enemy HP/RNG/Bubble timers, 4-frame finite-diff velocities, explicit enemy flank `(flank_cos, flank_sin)`, intact uncracked bomb walls identical to solid walls, submerged/burrowed/off-screen enemies omitted, fair `22×32` Dijkstra `goal_grid` supporting `COMBAT`, `GOTO_POINT`, `EXIT_EDGE`, `BOMB_POINT`, and opposite-face `PUSH_BLOCK`).
- **Two-Layer `Hippocampus` + `Cortex` (`loz_agent/`):** Strictly fair multi-layer world graph, closed decision-outcome tracing (`outcome`, `dmg_delta`, `items_gained`), pure-geometry topological landmarks (`water_lake`, `bridge_W/E`, `island`, `cave_mouth`), `AlgorithmicCortex` v1, and local LLM `OllamaCortex` v2 (`gemma4:26b` / `qwen3.8:27b`) with optional conditional screenshot input (`--cortex-vision=true`).
- **Privileged side-channel (`PrivilegedTracker`):** Separate training/eval telemetry (`effective_enemy_hp` with Zol=3.0 split and Dodongo `$437`/`$3D` accounting, damage dealt/taken, `bubble_touched`, `sword_whiffs`, kills by enemy type, wasted bombs, shield blocks).

## Quick Commands

See [docs/USAGE.md](docs/USAGE.md) for the full CLI & flag reference, [docs/LAB_NOTEBOOK.md](docs/LAB_NOTEBOOK.md) for experiment history, and [checkpoints/README.md](checkpoints/README.md) for archived milestone weights.

```bash
# Run fairness, Vision-parity, Cortex, and live emulator tests (54 tests)
uv run --offline pytest -v

# Multi-worker throughput benchmark (14 workers, 112 envs)
uv run --offline loz-harness bench --envs 112 --workers 14 --steps 300 --policy uniform

# Cortex v2 Stage-A offline sanity check & live Goal 1 benchmark (text-only or --cortex-vision=true)
uv run --offline loz-cortex-bench offline --model gemma4-26b-a4b --prompt-preset guided
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset guided --context-mode structured --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_guided
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset guided --cortex-vision=true --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_vision

# Deterministically verify recorded transcripts
uv run --offline loz-harness replay recordings/goal1_cortex_v2_gemma4_verified.json

# Watch replays in the browser (60 FPS + live NES APU audio + Cortex/Hippocampus trace stream)
uv run --offline loz-harness view recordings --port 8765 --open
```
