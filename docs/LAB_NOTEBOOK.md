# Lab Notebook — The Learning of Zelda

Chronological research and implementation diary for `TheLearningOfZelda`. Records design decisions, goal definitions,
architecture iterations, experiment runs, quantitative comparisons, and observed failure modes.

Companion design spec: [`../zelda1_brainstorm_and_harness.md`](../../zelda1_brainstorm_and_harness.md).
Sister project diary: [`../../TrainingOfTheAgent/docs/LAB_NOTEBOOK.md`](../../TrainingOfTheAgent/docs/LAB_NOTEBOOK.md).

---

## Entry 1 — 2026-12-26: Harness Baseline (`loz_harness`), Vision-Parity Contract & Replay/Audio Viewer

### Context & Baseline Setup

- **Game:** *The Legend of Zelda* (NES, USA Rev 0 / `PRG0`, payload SHA-1 `a12d74c73a0481599a5d832361d168f4737bbcf6`).
- **Emulator bridge:** Zero-Rust-edit Python pool (`Path A`) over compiled `triforce._native` (`v2.0.5.0`, Rust `1.101.0`,
  `abi3-py312`, `look_ahead=False`, `route=None`, `clips_allowed=False`).
- **Hardware & headroom:** AMD Ryzen 9 7950X3D (16C/32T, 96 GB RAM) + RTX 4090 (24 GB VRAM).
  Worker pool capped at `workers <= 14` (>= 1 core free); CUDA memory capped with `vram_headroom_gb = 4.0`.
- **Action & Observation Contract (`zobs_v1`, 15 Hz, `FRAME_SKIP = 4`):**
  - Action space: factored `MultiDiscrete([5, 6])` (`move_face: IDLE/N/S/W/E`, `use_weapon: NONE/SWORD_A/BOMB_B/BOOMERANG_B/ARROW_B/CANDLE_B`),
    with deterministic `START`-submenu B-item switching (0 gameplay frames charged) and `$394` off-grid turn alignment before `A`/`B`.
  - Observation (`zobs_v1`): strictly Vision-parity room-local tensors (`link_hud[39]`, `exits[5,6]`, `grid[22,32]` 8-class fair tiles,
    `intent_vec[17]`, fair Dijkstra `goal_grid[22,32]`, 4 masked entity pools `enemies[12,21]`, `hostile[16,13]`, `weapons[8,13]`, `pickups[8,13]`,
    and fair action masks `allow_move[5]`, `allow_weapon[6]`). `hud_map[7]` is reserved exclusively for Hippocampus / Cortex and excluded from `ControlNet`.
  - Strict fairness invariants: zero hidden enemy HP, zero RNG / room-ID leaks, zero analytical trajectory forecasts, invisible Bubble sword-curse
    timers (`$4C` / `$52E`) kept unmasked, intact bombable walls indistinguishable from solid walls, submerged/burrowed/off-screen entities omitted.

### Harness Throughput & Random Baselines

Measured across 14 workers (`spawn` pool) on 7950X3D:

| Benchmark | Config | Throughput | Realtime |
| :--- | :--- | ---: | ---: |
| Steady-state stepping (`null`) | 112 envs, 14 workers | **10,528 dec/s** (42,112 NES FPS) | **702×** |
| High-reset churn (`uniform`) | 112 envs, 14 workers | **6,557 dec/s** (26,227 NES FPS) | **437×** |
| Full 4-frame RGB capture (`--render`) | 56 envs, 14 workers | **1,373 dec/s** | **92×** |

Fair masked random baselines (`n = 200` episodes each, `0` faults across 1,200 episodes):

| Suite | Policy | Win (`room_clear`) | Death | Exited Room | Timeout |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `sanity` (`1_53s_0`, 5 Stalfos, 4/6 half-HP) | `null` | 0.0% | 0.0% | 0.0% | 100.0% |
| `sanity` (`1_53s_0`) | `uniform` | 2.0% | 5.0% | **93.0%** | 0.0% |
| `sanity` (`1_53s_0`) | `sticky:8` | 0.0% | 2.5% | **97.5%** | 0.0% |
| `goal0` (Overworld + L1–3, 75% no-beam) | `null` | 0.0% | 28.0% | 0.0% | 72.0% |
| `goal0` (Overworld + L1–3) | `uniform` | 2.0% | 21.5% | **76.5%** | 0.0% |
| `goal0` (Overworld + L1–3) | `sticky:8` | 0.5% | 17.0% | **82.5%** | 0.0% |

### Replay Viewer, Cortex Trace Stream & NES APU Sound

- Replays store compact v1 JSON action transcripts (`scenario`, `seed`, `actions`, `signature` final 10 KB RAM SHA-1, plus optional
  Cortex/Hippocampus `telemetry` compatible with `TrainingOfTheAgent/js/viewer`).
- Browser viewer (`loz-harness view`, stdlib `ThreadingHTTPServer`) deterministically re-simulates transcripts at 60 FPS with
  lossless palette-indexed XOR-zlib frame streaming, Intent overlays, NES controller HUD, 3-component LED + Cortex/Hippocampus stream,
  and live NES APU 44.1 kHz audio synthesized zero-Rust-edit via `triforce._native.ReplayPlayer` (`TFREPLAY v8` embedded start).

---

## Entry 2 — 2026-12-26: `ControlNet` Port (`loz_agent`) & IO Sanity Check

### Architecture Summary (`src/loz_agent/model.py`)

Direct port of `TrainingOfTheAgent`'s proven `ControlNet` v1 architecture adapted to `zobs_v1`:

- **Parameter budget:** **804,396** trainable parameters (~3.22 MB FP32).
- **Branches:**
  - `SelfEncoder`: `link_hud (39)` + `exits (30)` + `intent_vec (17)` → `player_ctx (128)` (`hud_map` excluded).
  - `GridEncoder`: `22×32` 8-class tile one-hot + `goal_grid` + isotropic Link-relative CoordConv (`/32.0`) → 3× `Conv2d(3×3)` →
    bilinear sample at Link (`local_grid`, 64) + max/mean pool (`global_grid`, 64).
  - `EntityEncoder`: shared sprite embedding (`256→16`, OOV=0) + Vision-parity ego geometry & enemy-facing flank features (`flank_cos`, `flank_sin`)
    → 4 category MLPs → 4× (`CrossAttn(4h, 64)` + `MaskedMaxPool(64)`) = `512`.
  - **Fusion & Core:** `Concat(768) → LN → 256 → SiLU → LN` → `GRU-256` (`b_hz = +1.0`, block-wise orthogonal `weight_hh`) with reactive skip
    `concat(fused, LN(h_t))` (`512-d`). (`core="mlp"` kept for ablations.)
  - **Heads:** Fair-masked `MultiDiscrete([5, 6])` + fair Critic `V(s)`.

### Live IO Sanity Verification (`loz_agent.sanity_circle`)

- 60-epoch supervised behavioral-cloning IO sanity check on power-on Overworld `0:0x77` following a 4-waypoint clockwise patrol loop via `GOTO_POINT` intents.
- Live deterministic `ControlNet` rollout reached **24 waypoints (6 full clockwise laps)**, deterministic replay signature verified (`replay_ok = True`),
  and NES APU Overworld audio synthesized cleanly (`470,360` samples @ 44.1 kHz).
- Saved artifact: `recordings/sanity_controlnet_circle_0_77.json`.

---

## Entry 3 — 2026-12-26: `triforce` Episode-Construction Audit & Stage 0a PPO Baseline Setup

### Key Lessons Extracted from `triforce`

Audited `triforce`'s episode pipeline (`start_states.rs`, `curriculum.rs`, `specialist_env.rs`, `end_conditions.rs`, `rewards.rs`,
and `docs/training-mistakes.md` M1–M32):

1. **M30 Failure-Cost Symmetry (critical catch for our own `Goal0CombatTask`):**
   - In `triforce`, whenever walking out a doorway (`exit-wrong`) or stalling (`stuck`) was cheaper than fighting and risking death,
     PPO immediately collapsed into fleeing out the entrance door.
   - Our own initial `Goal0CombatTask` had `exited_room = -2.5` vs `death = -4.5` (+ damage penalties ≈ `-6.7`), while Link spawns inside
     `1_53s_0`'s South doorway (93% random exit rate).
   - **Fix applied in `RewardConfig` (`src/loz_harness/task.py`):** Raised `exited_room_penalty` to **`-6.5`** (>= full death cost on 4 half-hearts),
     increased Ng et al. `effective_enemy_hp` potential shaping to `hp_potential_scale = 2.0` (`+0.20`/hit on 5 Stalfos), and kept
     `room_clear = +4.0 + 2.0 * hp_ratio` (`+4.0` to `+6.0`).
2. **Valid pre-entry starts & RNG randomization (M6):**
   - Use walked pre-entry `.state` files with `randomize_rng=True` rather than uniform `$524` spawn-cycle randomization.
   - Staged pre-kills (`room_kills`) hurt full-pack play in `triforce` (M21) and stay **off**.
3. **Optional `no_damage` bootstrapping truncation (`end_conditions.rs`):**
   - Added opt-in `no_damage_decisions` to `Scenario` + `LozVecEnv` (`REASON_NO_DAMAGE = 8`) with pure value bootstrapping (`V(s')`, zero extra terminal penalty)
     for later multi-room / boss tasks where non-connecting attack loops occur.
4. **Disjoint evaluation seeds (M27):**
   - `PPOConfig.eval_seed` defaults to `10_000` (offset by `+10_000` per eval task) so evaluation seeds never overlap training seeds.
5. **What we deliberately skip from `triforce`:**
   - No `routes.yaml` oracle, no `doorways_kept_out` route masking, no 1-step weapon look-ahead credit assignment, and no Go-Explore backward
     trajectories for Stage 0a (keep our Cerebellum strictly fair and general).

### Minimal PPO Trainer (`src/loz_agent/ppo.py`, `loz-train`)

- Ported `TrainingOfTheAgent`'s sequence-chunked recurrent PPO (`rollout_steps=128`, `seq_len=32`, `num_envs=112`, `workers=14`,
  `gamma=0.996`, `gae_lambda=0.95`, `lr: 3e-4 → 5e-5`, `ent_coef: 0.015 → 0.005`, `vram_headroom_gb=4.0`).
- Exact `NEXT_STEP` autoreset masking (`valid = ~was_reset`), exact truncation bootstrapping (`no_damage` always, `time_limit` when unpenalized),
  and automatic GRU hidden resets on episode / room entry.
- Unit & integration test suite (`tests/test_ppo.py` + existing suite): **31 / 31 passed** (`5.34 s`).

### First Convergence Smoke Test (`stage0a_stalfos_v1`)

- **Task:** `stage0a_stalfos` (`1_53s_0`, 5 Stalfos, pure 16 px Wooden Sword melee at 4/6 half-hearts = no Sword Beams, `max_decisions=450` = 30 s).
- **Budget:** `500,000` decisions (35 updates, 112 envs / 14 workers, `T=128`, `L=32`).
- **Status:** Completed — see Entry 4 below.

---

## Entry 4 — 2026-12-26: Stage 0a Stalfos (`1_53s_0`) Convergence Verified (94.0% Clear in 2m45s)

### Run Summary (`runs/train/stage0a_stalfos_v1`)

- **Wall time:** **2m 45s** for `499,904` valid decisions (`~2.0M` NES frames @ 15 Hz), steady-state **~4,100–4,330 dec/s**
  end-to-end (rollout ~1.9 s + GPU PPO update ~1.5 s per 14.3k-decision update), **0 faults**, VRAM well within headroom.
- **M30 failure-cost fix validated immediately:** `exited_room` collapsed from `99.4%` at update 1 → `15.2%` at update 10 →
  `0.0%` by update 29 without any doorway action masking.

### Fixed-Seed Evaluation Progression (`seed = 10000`, sampled policy)

| Checkpoint | Decisions | Eval `n` | Win (`room_clear`) | Death | Exited Room | Timeout | Median Win | Mean Return | Mean Kills | Mean Dmg In (½♥) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` baseline | 0 | 200 | 2.0% | 5.0% | 93.0% | 0.0% | — | — | — | — |
| `u0010` | 142,827 | 100 | 53.0% | 23.0% | 2.0% | 22.0% | 18.87 s | −0.48 | 4.11 / 5 | 2.47 |
| `u0020` | 285,750 | 100 | 63.0% | 25.0% | 1.0% | 11.0% | 16.80 s | +0.64 | 4.25 / 5 | 2.41 |
| `u0030` | 428,554 | 100 | 90.0% | 9.0% | 0.0% | 1.0% | 13.00 s | +3.96 | 4.80 / 5 | 1.77 |
| **`u0035` (`best.pt`)** | **499,904** | **200** | **94.0%** | **5.5%** | **0.0%** | **0.5%** | **12.93 s** | **+4.55** | **4.89 / 5** | **1.57** |

### Diagnostics & Artifacts

- **PPO health at `u0035`:** `entropy = 1.37`, `approx_kl = 0.0024`, `explained_var = +0.74` (monotonic climb from `-0.10`).
- **Artifacts:**
  - Checkpoints: `runs/train/stage0a_stalfos_v1/checkpoints/{best.pt, latest.pt}`
  - Verified winning replay (playable with NES APU sound via `loz-harness view`): `recordings/stage0a_stalfos_v1_u35_win.json`
- **Next steps:**
  1. Inspect the winning replay visually to check melee spacing, `$394` turn alignment, and dodging quality.
  2. Expand to `stage0a_stalfos_goriya` (adding projectile-throwing Red Goriyas in `1_44w_0`) and then full stratified **Goal 0** (`goal0` Overworld + Level 1–3 buckets with 75% beam-deprived loadouts).

---

## Entry 5 — 2026-12-26: Pre-Flight Goal 0 Audit & First Diverse Multi-Archetype Run (`goal0_diverse_v1`)

### Pre-Flight Harness Audit & Fixes

Live reset + 12-step post-spawn audit across all states in `GOAL0_BUCKETS` caught two major bugs before training:

1. **Post-spawn `initial_effective_hp` bug (`src/loz_harness/obs.py`):**
   - At frame 0 of room entry (`ms=1` spawn cloud), NES has not yet populated `ObjHealth` (`hp=0`), causing `init_eff_hp`
     to be 2×–16× too low (e.g., 3 Red Darknuts `3.0 → 12.0`, Aquamentus `1.0 → 6.0`, Manhandla `1.0 → 16.0`), which pinned
     potential shaping `phi` to `0.0` for the first 75–94% of every fight.
   - **Fix:** Ratchet `self._init_eff_hp = max(self._init_eff_hp, eff_hp + self._cum_damage_dealt)` in `PrivilegedTracker.on_step`
     (exact across staggered spawns, Darknuts, bosses, and Zol splits; verified by `test_live_post_spawn_init_effective_hp_ratchets_correctly`, **32 / 32 tests passing**).
2. **Cleaned `GOAL0_BUCKETS` catalog (`src/loz_harness/scenario.py`):**
   - Removed `1_22e` (4 invincible Blade Traps, `0` killable enemies — un-clearable; Blade Traps remain tested alongside killable Keese/Zols in `3_5a` and `3_4c`).
   - Replaced duplicated/mislabelled Overworld entries with verified Red Tektites (`0_76`, `0_2c`), Moblins (`0_5c`, `0_52`), Octoroks/Zora (`0_68`, `0_58`, `0_38`),
     and added **Moldorm** (`2_3e`) alongside Aquamentus (`1_35`), Manhandla (`3_4d`), and Wallmasters (`1_45`) — **33 distinct rooms across 5 buckets (`B0..B4`)**.
   - Added `by_archetype` and `by_enemy` evaluation breakdowns + archetype-stratified replay recording in `src/loz_agent/ppo.py`.

### Experiment `goal0_diverse_v1` (2.0M Decisions from Scratch, 10m 47s)

- **Config:** `task=goal0` (`B0..B4`, 75% beam-deprived loadouts, `max_decisions=600` = 40 s, `no_damage_decisions=240` = 16 s bootstrap truncation),
  `112` envs / `14` workers, `140` updates (`1,997,272` valid decisions ≈ `8.0M` NES frames), ~3,750 dec/s end-to-end, **0 faults**, `explained_var = +0.95`.

#### Fixed-Seed Evaluation Curve (`seed = 10000`, `n = 200` periodic / `n = 400` final)

| Update | Decisions | Overall Win | Death | Exit | No-Dmg | Mean Ret | B0 (Fly/Zol) | B1 (Walk/Chg) | B2 (Shoot) | B3 (Darknut) | B4 (Boss/Spec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 0 | 2.0% | 21.5% | 76.5% | 0.0% | — | — | — | — | — | — |
| `u0020` | 285k | 31.5% | 44.5% | 11.5% | 10.0% | −2.47 | 63% | 62% | 18% | 0% | 4% |
| `u0040` | 570k | 36.0% | 49.0% | 7.5% | 6.5% | −2.09 | 55% | 64% | 37% | 2% | 15% |
| `u0060` | 856k | 43.0% | 43.0% | 6.0% | 7.5% | −1.02 | 74% | 74% | 38% | 0% | 12% |
| `u0080` | 1.14M | 41.5% | 40.5% | 7.5% | 9.5% | −1.18 | 77% | 73% | 35% | 0% | 11% |
| `u0100` | 1.43M | 46.0% | 42.0% | 3.0% | 9.0% | −0.52 | 84% | 73% | 43% | 0% | 19% |
| `u0120` (`best.pt`) | 1.71M | **46.0%** | 39.0% | 2.5% | 10.5% | −0.34 | **85%** | 75% | 47% | 0% | 12% |
| `u0140` (`n=400`) | 2.00M | 44.5% | 39.2% | **2.2%** | 12.8% | −0.36 | 70% | **77%** | **47%** | 0% | **21%** |

#### Per-Enemy Snapshot at `u0140` (`n = 400`)

- **Strong single-policy generalization across diverse rosters:**
  - `blue_gel`: **100.0%** (0.07 dmg/ep), `rope_8`: **88.9%**, `red_octorok`: **87.5%**, `blue_keese_trap`: **86.7%**, `rope_5`: **85.0%**,
    `mixed_octorok`: **82.1%**, `red_leever`: **80.0%** (4.07 s med), `rope_3`: **80.0%**, `zol_6`: **66.7%**, `red_tektite`: **63.0%**,
    `octorok_zora`: **61.9%**, `stalfos_3`: **61.5%**, `zol_trap`: **60.0%**, `stalfos_5`: **57.1%**, **`moldorm` (L2 boss): 54.5%** (17.5 / 20 dmg!).
- **Struggling / failure modes diagnosed:**
  1. **`no_damage` passive-dodge loophole (`aquamentus`, `red_goriya_3`, `wallmaster`):**
     - `aquamentus`: **0% win, 0% death, 100% `no_damage`** (`dmg_out = 0.0`, `ret = -1.24`).
     - `red_goriya_3`: **6.2% win, 12.5% death, 68.8% `no_damage`** (`ret = -1.67`).
     - `wallmaster`: **0% win, 0% death, 100% `no_damage`** (`dmg_in = 0.0`, `ret = -0.69`).
     - **Root cause:** Pure `no_damage` bootstrap truncation (with zero terminal penalty) has infinite-horizon value `≈ -0.50` (`-0.002 / (1 - 0.996)`),
       which is **13× better than risking a `-6.7` death**! The agent learned to dodge Aquamentus fireballs and Goriya boomerangs cleanly without attacking.
     - **Fix for next run:** Disable zero-penalty `no_damage` truncation (or penalize `no_damage` like `timeout_penalty = -3.5` to `-4.5`), so passive stalling can never outscore engaging!
  2. **Front-shielded flanking & burst bosses (`B3` Red Darknuts `0%`, `manhandla` `0%`):**
     - Red Darknuts (`88.3%` death, `dmg_out = 1.87`, `kills = 0.14`) and Manhandla (`100%` death, `dmg_out = 1.47`) brutally punish the "run straight in and stab" melee habit.
     - Flanking around Darknut front shields (`flank_cos = -1`) and bomb-timing on Darknuts/Manhandla will likely need (a) closing the `no_damage` loophole, (b) longer training budget (5M–10M dec) or targeted multi-room upsampling (PLR / `ProbabilisticSelector`), and (c) checking whether `0_5c` (`red_moblin`, 6.2% win, 18.8% exit) has an obstacle/edge quirk.

### Saved Replays (`recordings/`)

Copied 5 representative replays from `u0140` for visual inspection (`loz-harness view recordings/`):
- `goal0_v1_B0_keese_trap_win.json` (Blue Keese + Blade Traps clear)
- `goal0_v1_B0_zol_trap_win.json` (Zols + Blade Traps clear)
- `goal0_v1_B1_leever_win.json` (Overworld Red Leevers clear)
- `goal0_v1_B3_darknut_death.json` (Red Darknuts 3-pack attempt)
- `goal0_v1_B4_moldorm_death.json` (Level 2 Moldorm boss fight)
