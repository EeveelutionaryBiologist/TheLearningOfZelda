# Usage Guide — *The Learning of Zelda* (`loz_harness` & `loz_agent`)

Operational reference for running the NES Zelda 1 harness, training `Cerebellum` (`ControlNet`),
evaluating `Cortex v1` (`AlgorithmicCortex`) and `Cortex v2` (`OllamaCortex`), toggling optional
multimodal screenshots (`--cortex-vision`), and viewing verified replays with NES APU audio.

Companion docs: [README.md](../README.md) · [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) · [checkpoints/README.md](../checkpoints/README.md)

---

## 1. Setup & Verification

Requires Python 3.12+, `uv`, compiled sibling `../triforce/triforce/_native.abi3.so`, and the
*The Legend of Zelda (USA)* Rev 0 (`PRG0`) ROM (`TRIFORCE_ROM` or `../Rom/*.nes` / `../triforce/roms/zelda.nes`).

```bash
cd TheLearningOfZelda

# Sync environment offline
uv sync --offline --no-build-isolation

# Run full unit + live NES emulator test suite (54 tests, ~6.5 s)
uv run --offline pytest -v
```

> Always pass `--offline` when running `uv` in sandboxed/offline environments.

---

## 2. Harness, Baselines, Replays & Viewer (`loz-harness`)

```bash
# Multi-worker throughput benchmark (keep workers <= 14 on 16-core hosts)
uv run --offline loz-harness bench --envs 112 --workers 14 --steps 300 --policy uniform

# Fair masked random baselines (null, uniform, sticky:8)
uv run --offline loz-harness eval --suite sanity --state 1_53s_0 --policy uniform --episodes 200 --record 5 --out recordings
uv run --offline loz-harness eval --suite goal0 --policy sticky:8 --episodes 200

# Deterministically verify any recorded v1 JSON transcript against live RAM signature
uv run --offline loz-harness replay recordings/goal1_cortex_v2_gemma4_verified.json

# Launch browser replay viewer (60 FPS + live 44.1 kHz NES APU audio + Cortex/Hippocampus stream)
uv run --offline loz-harness view recordings --port 8765 --open
```

---

## 3. Training `Cerebellum` (`loz-train`)

`ControlNet` (`804,396` params, `GRU-256` with reactive skip) trains via sequence-chunked recurrent
PPO over strictly Vision-parity `zobs_v1` (zero enemy HP, zero trajectory forecasts, zero `hud_map`).

```bash
# Example warm-started multi-intent PPO run (112 envs, 14 workers, 4 GB VRAM headroom)
uv run --offline loz-train \
  --task stage1b_multi_intent --adaptive \
  --run-name my_run \
  --init-weights checkpoints/stage1b_multi_intent_v1_zobs_v1.pt \
  --total-decisions 2000000 \
  --num-envs 112 --workers 14 \
  --lr 2e-4 --lr-end 2e-5 \
  --ent-coef 0.012 --ent-coef-end 0.003 \
  --eval-tasks push_bomb l2_l3_combat nav_l1 l1_combat goal0 \
  --eval-every 40 --save-every 40 \
  --eval-episodes 100 --eval-final-episodes 400 \
  --eval-record 8 --no-progress
```

Current recommended milestone weights: `checkpoints/stage1b_multi_intent_v1_zobs_v1.pt` (see [checkpoints/README.md](../checkpoints/README.md)).

---

## 4. Two-Layer `Cortex v1` & Local LLM `Cortex v2` (`loz-cortex-bench`)

`loz-cortex-bench` runs both **Stage-A offline snapshot sanity checks** (10 deterministic Zelda cases)
and **live console power-on Goal 1 benchmarks** (`0:0x77 Start → Wood Sword → Overworld → Level 1 → Aquamentus → Triforce → Return to 0:0x77`).

### Model Registry (`configs/cortex_models.yaml`)

Model tags, defaults (`num_ctx: 8192`, `think: false`, `cerebellum_device: "cpu"`), and `supports_vision` flags live strictly in [configs/cortex_models.yaml](../configs/cortex_models.yaml):

| Preset | Ollama Tag | `supports_vision` | Notes |
| :--- | :--- | :---: | :--- |
| `gemma4-26b-a4b` *(default)* | `gemma4:26b` | `true` | Fast MoE (~260–400 ms/call), default benchmark model |
| `qwen-27b` | `qwen3.8:27b` | `true` | Dense 27B ceiling, `think_on_stall: true` |
| `glm-4.7-flash` | `GLM-4.7-flash:latest` | `false` | Text-only fast contender (guarded against `--cortex-vision`) |
| `qwen4-35b-a3b` | `qwen4:35b-a3b` (Ollama) | `true` | Heavier local MoE (`36 GB` Q4_K_M, `3B` active, native thinking & vision) |
| `deepseek-flash` | `deepseek-flash` (DeepSeek API) | `false` | DeepSeek V4.1 Flash text-only API (`DEEPSEEK_API_KEY` from env or `.env`) |
| `gemini-helium` | `gemini-helium` (Gemini API) | `true` | Fast cloud API (`MINIMAL` routine, `HIGH` on Milestone Rethink; reads `GEMINI_API_KEY` from env or `.env`) |
| `gemini-4-neon` | `gemini-4-neon` (Gemini API) | `true` | Frontier reasoning ceiling (Gemini API, native vision) |

`Cerebellum` defaults to **`cpu`** during Ollama runs so 100% of GPU VRAM stays free for the LLM.

### Stage-A Offline Sanity Benchmark (`offline`)

```bash
# AlgorithmicCortex reference (10/10)
uv run --offline loz-cortex-bench offline --cortex algo --prompt-preset guided

# Gemma4:26b text-only (guided or vague)
uv run --offline loz-cortex-bench offline --model gemma4-26b-a4b --prompt-preset guided
uv run --offline loz-cortex-bench offline --model gemma4-26b-a4b --prompt-preset vague

# Gemma4:26b with raw NES screenshots attached to Overworld cases
uv run --offline loz-cortex-bench offline --model gemma4-26b-a4b --prompt-preset guided --cortex-vision=true
```

### Live Power-On Goal 1 Benchmark (`goal1`)

```bash
# AlgorithmicCortex baselines (guided hint=(7,3) vs vague hint=None)
uv run --offline loz-cortex-bench goal1 --cortex algo --prompt-preset guided --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/algo_guided
uv run --offline loz-cortex-bench goal1 --cortex algo --prompt-preset vague  --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/algo_vague

# Gemma4:26b text-only arms (vague vs landmark-guided, structured 3-tier memory)
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset vague  --context-mode structured --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_vague
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset guided --context-mode structured --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_guided

# Context-retention ablations (Goal c)
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset guided --context-mode minimal     --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_minimal
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset guided --context-mode no_outcomes --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_no_outcomes
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset guided --context-mode structured --no-notes --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_no_notes

# Milestone Rethink (game-agnostic deliberation + think=True on major item/layer/warp transitions)
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --prompt-preset guided --context-mode structured --rethink-on-milestone=true --seeds 0 1 2 3 4 --out runs/eval/cortex_v2/gemma4_rethink
```

### Conditional Vision Switch (`--cortex-vision`)

Raw NES screenshots can be conditionally routed to multimodal Cortex models **with zero changes to `Cerebellum`**:

```bash
# Default: 1 screenshot PNG per room transition (EPISODE_START / ROOM_ENTERED / STALLED)
uv run --offline loz-cortex-bench goal1 \
  --model gemma4-26b-a4b --prompt-preset guided --context-mode structured \
  --cortex-vision=true --seeds 0 1 2 3 4 \
  --out runs/eval/cortex_v2/gemma4_guided_vision

# Explicitly disable (default; safe for non-vision dense models)
uv run --offline loz-cortex-bench goal1 --model gemma4-26b-a4b --cortex-vision=false --out runs/eval/cortex_v2/gemma4_text

# Optional tuning: 2x nearest-neighbor upscale (512x480), playfield-only crop (256x176), or attach on every wake
uv run --offline loz-cortex-bench goal1 \
  --model gemma4-26b-a4b --prompt-preset guided \
  --cortex-vision=true --vision-scale 2 --vision-crop-playfield \
  --out runs/eval/cortex_v2/gemma4_vision_2x_crop
```

| Flag | Values | Default | Behavior |
| :--- | :--- | :---: | :--- |
| `--cortex-vision` | `true` / `false` (or bare flag) | `false` | Enables `vision_mode="on_enter"` (attaches 1 PNG on `EPISODE_START`, `ROOM_ENTERED`, `STALLED`) and sets `ZeldaSession(render=True)`. |
| `--vision-mode` | `off` \| `on_enter` \| `always` | `None` | Explicit mode override (`always` attaches a PNG on every Cortex wake). |
| `--vision-scale` | `1` \| `2` | `1` | `1` = native `256×240` (`~4 KB`), `2` = crisp `512×480` nearest-neighbor (`~11 KB`). |
| `--vision-crop-playfield` | flag | `False` | Crops top 64 px HUD (`256×176` playfield only). |

> Models marked `supports_vision: false` in `configs/cortex_models.yaml` raise a clear `ValueError` if `--cortex-vision=true` is passed.

### Output Artifacts (`--out <dir>`)

Every `loz-cortex-bench goal1` run writes:
- `summary.json` — milestone rates (`got_sword`, `entered_dungeon`, `got_map`, `got_compass`, `got_boomerang`, `reached_boss`, `got_triforce`, `returned_to_start`), median decisions per milestone, revisit ratio, backtrack loops, and aggregate LLM telemetry (`total_calls`, `retries`, `schema_errors`, `http_errors`, `fallbacks`, `images_sent`, `median_p50_ms`).
- `episodes.jsonl` — per-seed summary row.
- `cortex_decisions.jsonl` — full per-call trace including **closed decision outcomes** (`outcome`, `loc_after`, `elapsed_s`, `dmg_delta`, `hp_after`, `items_gained`), pure-geometry `landmarks`, `reason`, `notes`, and `llm` metadata (`latency_ms`, `has_image`, `attempts`, `fallback`).
- `recordings/seed_<NN>.json` — deterministically verified v1 transcripts playable in `loz-harness view`.
