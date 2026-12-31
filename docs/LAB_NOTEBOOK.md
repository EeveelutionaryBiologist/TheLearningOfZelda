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

---

## Entry 6 — 2026-12-27: `triforce` Adaptive Difficulty Sampling (`ProbabilisticSelector`) & `goal0_adaptive_v2` (6.0M Decisions)

### Changes from `v1` → `v2`

1. **Ported `triforce`'s `ProbabilisticSelector` (`src/loz_harness/task.py`, `vec_env.py`):**
   - Wired via `Task.on_episode_end(episode)` inside `LozVecEnv` (zero IPC overhead across all 14 workers).
   - Exact `triforce` formula: shuffled warm-up over all 33 rooms, recency-decayed mean badness rate (`DECAY_FACTOR = 0.9`,
     `FAILURE_WEIGHT = 2.0`, `DAMAGE_WEIGHT = 1.5`), multiplied by bucket base priors and mixed with a `15%` uniform floor.
   - Fixed-seed evaluation always runs on the **stationary** `GOAL0_BUCKETS` distribution (`adaptive=False`) for apples-to-apples comparison.
2. **Closed the `no_damage` passive-dodge loophole (`RewardConfig` v2):**
   - Set `no_damage_penalty = 5.5` and `timeout_penalty = 5.5` (no bootstrapping on penalized stalls) with `no_damage_decisions = 300` (20 s)
     and `max_decisions = 600` (40 s), restoring full M30 symmetry (`exit = -6.5`, `timeout = -6.7`, `no_damage = -6.1`, `death = -4.5..-6.7`).
   - Raised `hp_potential_scale` from `2.0 → 3.0` for sharper per-hit credit on tanky multi-HP enemies.
3. **Training run (`runs/train/goal0_adaptive_v2`):**
   - `6,000,000` valid decisions (~24M NES frames, `419` updates, **29m 47s**, ~3,650 dec/s, **0 faults**, `explained_var = +0.95`),
     `lr: 3e-4 → 3e-5`, `ent_coef: 0.015 → 0.004`.

### Stationary Fixed-Seed Evaluation Curve (`seed = 10000`, `n = 200` periodic / `n = 400` final)

| Update | Decisions | Overall Win | Death | Exit | No-Dmg | Mean Ret | B0 (Fly/Zol) | B1 (Walk/Chg) | B2 (Shoot) | B3 (Darknut) | B4 (Boss/Spec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1 u0140` (`n=400`) | 2.00M | 44.5% | 39.2% | 2.2% | 12.8% | −0.36 | 70% | 77% | 47% | 0% | 21% |
| `v2 u0040` | 571k | 31.0% | 50.5% | 9.5% | 7.0% | −2.84 | 43% | 59% | 29% | 2% | 8% |
| `v2 u0080` | 1.14M | 40.0% | 48.5% | 5.0% | 4.0% | −1.61 | 57% | 69% | 42% | 2% | 12% |
| `v2 u0160` | 2.28M | 47.5% | 34.5% | 5.5% | 11.5% | −0.46 | 77% | 74% | 51% | 0% | 21% |
| `v2 u0240` | 3.43M | 53.0% | 32.0% | 3.5% | 9.5% | +0.23 | 81% | 86% | 47% | 0% | 33% |
| `v2 u0320` | 4.57M | 55.0% | 31.0% | 1.0% | 11.5% | +0.70 | 78% | 81% | 56% | 0% | **38%** |
| **`v2 u0400` (`best.pt`)** | **5.71M** | **59.5%** | **28.5%** | 1.5% | 10.0% | **+1.47** | **89%** | **91%** | **59%** | 0% | 20% |
| `v2 u0419` (`n=400`) | 5.98M | 54.0% | 29.0% | **1.2%** | 12.5% | +0.61 | 86% | 85% | 54% | 0% | 33% |

### Major Breakthroughs (`v1 → v2` at `n = 400`)

- **Passive-dodge loophole completely eliminated on Goriyas & Wallmasters:**
  - `red_goriya_3`: `6.2% → 52.9%` (`no_damage` dropped `68.8% → 5.9%`!).
  - `red_goriya_5`: `28.6% → 57.1%`.
  - **`wallmaster` (`1_45w_0`):** `0.0% → 44.4%` win (6.0 / 8.0 kills/ep!) — Link learned to walk toward walls to flush out invisible (`vis=0`) Wallmasters and sword them down!
- **Bosses & melee/projectile mastery:**
  - `moldorm` (L2 boss): `54.5% → 63.6%` win (17.7 / 20 dmg).
  - `manhandla` (L3 boss): `0.0% → 6.7%` (first full Manhandla clears!).
  - `blue_gel` (**100%**), `red_octorok` (**100%**), `rope_3` (**100%**), `keese_zol_bubble` (**100%**), `rope_5` (**95%**),
    `blue_keese_trap` (**93.3%**, 0.13 dmg/ep), `rope_8` (**90%**), `red_leever` (**84.6%**), `red_tektite` (**81.5%**),
    `zol_6` (**80%**), `zol_trap` (**80%**), `mixed_octorok` (**79.3%**), `stalfos_5` (**71.4%**), `stalfos_3` (**66.7%**).
- **Adaptive selector behaved as designed:** Top-5 sampling weights automatically locked onto the hardest frontier (`3_59` 9.0%, `3_5b` 7.4%, `3_5c` 6.6%, `3_69` 6.3%, `3_4d` 6.0%) while keeping mastered rooms refreshed at >85% win.

### Remaining Hard Frontier (Diagnosed)

1. **Red Darknuts (`B3`: `0%` win at `u0419`, peaked `3%` at `u0280`):**
   - Death rate halved (`88% → 46%`) while `no_damage` rose (`10% → 43%`) and `dmg_out` rose (`1.87 → 2.55`): the policy stopped blindly suiciding into front shields, learned to evade Darknuts, and lands occasional flanks (`0.31` kills/ep), but has not yet cracked consistent flank-and-stab / bomb-placement under pure from-scratch multi-task PPO.
2. **Aquamentus (`1_35s_0`: `0%` win, `0%` death, `100%` `no_damage`, `0.18` dmg):**
   - Link cleanly dodges the 3-way fireballs for 20 s (`0.27` dmg taken) but rarely connects Wooden Sword melee on Aquamentus's narrow head/horn hurtbox (`(173, 128)`).
3. **Manhandla (`6.7%` win, `93.3%` death) & Overworld `red_moblin` (`0_5c`: `0%` win, `75%` death):**
   - High burst damage from 4-direction Manhandla fireballs and open-lane Moblin arrows.

### Saved Replays (`recordings/`)

Copied 5 representative `u0419` replays into `recordings/` (`loz-harness view recordings/`):
- `goal0_v2_B4_moldorm_win.json` (Level 2 Moldorm boss clear!)
- `goal0_v2_B1_rope_win.json` (Rope room clear)
- `goal0_v2_B0_zol_trap_win.json` (Zols + Blade Traps clear)
- `goal0_v2_B3_darknut5_attempt.json` (5 Red Darknuts evasion/flanking attempt)
- `goal0_v2_B4_manhandla_attempt.json` (Level 3 Manhandla boss fight)

---

## Entry 7 — 2026-12-27: Isolated Red Darknut Flanking Probe (`darknut3_probe_v1`, 82.5% Clear, Zero Bombs!)

### Root-Cause Discovery on `B3` Red Darknuts

Inspecting native Level 3 save states (`3_5bs_0`, `3_5cw_0`, `3_59e_0`, `3_69c_0`, `3_4dw_0`) showed that real Dungeon 3
arrivals carry **White Sword (`sword = 2`, 2 hits per Red Darknut)** and **6 heart containers (`12` half-hearts)** —
whereas `sample_goal0_loadout` had been overriding Dungeon 3 rooms to **Wood Sword (`sword = 1`, 4 hits per Darknut)**
and **1–3 hearts** (dying in 1–2 touches).

### Isolated Flanking Test (`runs/train/darknut3_probe_v1`)

- **Task:** `stage0a_darknut3` (`3_5bs_0` + `3_5cw_0`, 3 Red Darknuts), **White Sword (`sword = 2`)**, **6 containers**
  with `75%` sub-full HP (`4..11` half-hearts, pure melee) / `25%` full (`12/12`), **`bombs = 0`**, **`boomerang = 0`**
  (forces genuine side/rear sword flanking with zero bomb cheese), `max_decisions = 450`, `no_damage_decisions = 240`.
- **Init & Budget:** Warm-started from `runs/train/goal0_adaptive_v2/checkpoints/best.pt`, `1,500,000` valid decisions
  (`105` updates, **6m 53s**, ~4,250 dec/s, **0 faults**), `lr: 2e-4 → 3e-5`, `ent_coef: 0.015 → 0.004`.

#### Fixed-Seed Evaluation Curve (`seed = 10000`, sampled policy)

| Checkpoint | Decisions | Eval `n` | Win (`room_clear`) | Death | Exit | No-Dmg | Median Win | Mean Kills | Mean Dmg In (½♥) | Mean Ret |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `u0015` | 214k | 100 | 10.0% | 16.0% | 0.0% | 49.0% | 25.13 s | 0.78 / 3 | 2.45 | −5.94 |
| `u0030` | 429k | 100 | 26.0% | 16.0% | 1.0% | 32.0% | 22.17 s | 1.44 / 3 | 2.90 | −4.22 |
| `u0045` | 643k | 100 | 58.0% | 24.0% | 1.0% | 3.0% | 20.03 s | 2.17 / 3 | 3.76 | −0.57 |
| `u0060` | 857k | 100 | 76.0% | 19.0% | 1.0% | 2.0% | 17.07 s | 2.49 / 3 | 3.88 | +1.65 |
| `u0075` | 1.07M | 100 | 76.0% | 23.0% | 1.0% | 0.0% | 12.90 s | 2.51 / 3 | 4.30 | +1.75 |
| **`u0090` (`best.pt`)** | **1.29M** | **100** | **83.0%** | **17.0%** | **0.0%** | **0.0%** | **11.53 s** | **2.64 / 3** | **4.14** | **+2.65** |
| **`u0105`** | **1.50M** | **200** | **82.5%** | **17.5%** | **0.0%** | **0.0%** | **9.93 s** | **2.68 / 3** | **3.75** | **+3.02** |

### Takeaways & Saved Replay

- **Hard wall cleared:** `ControlNet` + `zobs_v1` (`flank_cos` / `flank_sin`) + 15 Hz `$394` turn-alignment mastered
  pure-melee Red Darknut flanking (82.5%–83.0% clear, median **9.93 s**, **0.0%** exit, **0.0%** stall) in <7 minutes
  once given realistic Dungeon 3 progression gear (White Sword + 6 containers).
- **Implication for `Goal0CombatTask`:** `sample_goal0_loadout` should respect dungeon-appropriate progression gear
  (e.g., Level 0/1 = Wood Sword / 3–4 containers, Level 2/3 = White Sword / 5–6 containers while keeping `75%` sub-full HP)
  instead of forcing Wood Sword + 1–3 hearts into Dungeon 3 Darknuts & Manhandla.
- **Verified pure-melee winning replay (`recordings/`):**
  - `recordings/darknut3_probe_v1_3_5cw_0_melee_win.json` (`3_5cw_0`, `7/12` half-hearts = **no Sword Beams**, `0` bombs,
    clears all 3 Red Darknuts in **76 decisions / 5.07 s**, `verify: ok = True`, `sig = 1bbe91e46b246a09`).

---

## Entry 8 — 2026-12-27: Cortex-Owned Inventory (`equip_item`), Zero Menu Spam, `sword_whiffs`, & `goal0_adaptive_v3` (63.2% Overall, All 5 Buckets Active!)

### Architectural & Reward Upgrades (`v2 → v3`)

Visual replay inspection of `v2` surfaced two concrete behavioral flaws — both fixed structurally before `v3`:

1. **Removed `START`-submenu switching from Cerebellum (`stepper.py`, `intent.py`, `obs.py`, `vec_env.py`):**
   - `v2` had spammed the inventory/map screen in mixed-item rooms (`goal0_v2_B0_zol_trap_win`) because `step_15hz`
     auto-swapped B-items with 0 gameplay frames / 0 penalty.
   - `step_15hz` now **never presses `START`** (`menu_frames == 0` always during Cerebellum control).
   - Added Cortex-owned `ZeldaSession.equip_item(item, via_menu=True)` and three orthogonal `Intent` controls:
     `allow_b_item`, `allow_bombs` (independent of `IntentMode.BOMB_POINT`), and `equip_b_item`.
   - `compute_fair_action_masks` strictly unmasks **only the currently equipped NES B-item (`$656`)** and only when
     authorized by Cortex.
2. **Disciplined swordplay (`sword_whiffs`, `sword_whiff_penalty = 0.025`):**
   - Added privileged `sword_whiffs` tracking (swings completing with 0 damage dealt and no sword beam fired — including
     bounces off Darknut front shields) to eliminate frantic empty-air sword mashing.
3. **Progression-appropriate Goal 0 loadouts (`scenario.py`):**
   - OW/L1: Wood Sword (3–4 containers), L2: 50% Wood / 50% White (4–5 containers), L3: White Sword (5–6 containers),
     always 75% sub-full HP, with clean single-item Cortex authorizations (`50%` sword-only, `25%` Boomerang, `25%` Combat Bombs).
   - Verified **36 / 36** unit & integration tests passing (`5.51 s`).

### Experiment `goal0_adaptive_v3` (6.0M Decisions from Scratch, 26m 08s)

- **Speedup from zero menu spam:** ~4,150 dec/s end-to-end (down from 29m 47s in `v2` to **26m 08s**), **0 faults**,
  `explained_var = +0.94`, `entropy = 0.93`, **0 menu frames** across all 15 recorded eval episodes.

#### Stationary Fixed-Seed Evaluation Curve (`seed = 10000`, `n = 200` periodic / `n = 400` final)

| Run / Checkpoint | Decisions | Overall Win | Death | Exit | No-Dmg | Mean Ret | B0 (Fly/Zol) | B1 (Walk/Chg) | B2 (Shoot) | B3 (Darknut) | B4 (Boss/Spec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1 u0140` (`n=400`) | 2.00M | 44.5% | 39.2% | 2.2% | 12.8% | −0.36 | 70% | 77% | 47% | 0% | 21% |
| `v2 u0419` (`n=400`) | 5.98M | 54.0% | 29.0% | 1.2% | 12.5% | +0.61 | 86% | 85% | 54% | 0% | 33% |
| `v3 u0080` | 1.14M | 43.0% | 46.0% | 8.0% | 3.0% | −1.62 | 80% | 65% | 35% | 14% | 33% |
| `v3 u0240` | 3.42M | 51.0% | 39.0% | 5.5% | 4.0% | −0.41 | 86% | 64% | 41% | 34% | 37% |
| `v3 u0320` | 4.57M | 60.0% | 33.5% | 2.0% | 4.5% | +0.82 | 90% | 71% | 47% | **48%** | **53%** |
| `v3 u0400` | 5.70M | 62.5% | 28.5% | 3.5% | 5.5% | +1.37 | 89% | 68% | **64%** | 43% | 48% |
| **`v3 u0419` (`best.pt`, `n=400`)** | **5.98M** | **63.2%** | **28.2%** | **1.2%** | **6.8%** | **+1.35** | **89%** | **82%** | **57%** | **47%** | **50%** |

#### Key Per-Enemy Highlights at `u0419` (`n = 400`)

- **7 enemy classes at 100.0% clear:** `blue_gel`, `blue_keese_trap` (0.27 dmg/ep), `red_octorok` (0.33 dmg/ep), `rope_3`, `rope_8`, `zol_6` (0.29 dmg/ep), `zol_trap` (0.22 dmg/ep).
- **Generalist Red Darknut breakthrough (`B3 = 47%`):**
  - `red_darknut_3`: **68.0%** (2.36 / 3 kills), `red_darknut_5`: **40.9%** (3.14 / 5 kills), `red_darknut_8`: **33.3%** (4.89 / 8 kills, 21.8 dmg dealt!).
- **Boss & Special breakthrough (`B4 = 50%`):**
  - `moldorm`: **83.3%** (1.37 dmg/ep), `wallmaster`: **64.3%** (0.07 dmg/ep!), `manhandla`: **16.7%**.
- **Clean sword discipline verified in replays:** `sword_whiffs` dropped to just `3–9` per entire room clear (e.g., Moldorm cleared in 62 decisions / 4.13 s with only **3 whiffs**, 0 bombs, 0 menu frames!).
- **Only 2 stubborn zero-win rooms remaining:** `aquamentus` (`1_35s_0`: 0% win, 0% death, 91.7% `no_damage`, 0.00 dmg dealt — narrow head hurtbox behind 3-way fireballs) and Overworld `red_moblin` (`0_5cw_0`: 0% win, 66.7% death).

### Verified `v3` Replays (`recordings/`, all `ok = True`, `0` menu frames)

- `goal0_v3_B0_zol_trap_clean_win.json` (Zols + Blade Traps, `2/10` HP, 5 whiffs, 0 bombs, 0 menu frames, 2.33 s)
- `goal0_v3_B4_moldorm_3whiff_win.json` (Moldorm boss, `7/10` HP pure melee, 3 whiffs, 0 bombs, 0 menu frames, 4.13 s)
- `goal0_v3_B3_darknut3_win.json` (3 Red Darknuts clear in 5.80 s, 0 bombs, 0 menu frames)
- `goal0_v3_B1_stalfos3_win.json` (Stalfos clear, 6 whiffs, 0 menu frames)
- `goal0_v3_B0_tektite_win.json` (Overworld Red Tektites clear, 3 whiffs, 0 menu frames)

---

## Entry 9 — 2026-12-28: Telemetry Polish & Aquamentus (`1_35s`) Multi-Weapon Breakthrough (`aquamentus_probe_v2`)

### Telemetry & Harness Updates (Phase 0)

- Added `hitless_rate` (fraction of episodes clearing with `0` damage taken) and `whiffs_mean` (`sword_whiffs`) to `_summarize_episodes`, rollout logs, and periodic eval summaries in `src/loz_agent/ppo.py`.
- Fixed single-archetype replay recording cap in `evaluate_policy` so single-room probes save all requested `--eval-record` transcripts.
- Added `--eval-tasks`, `--eval-seed`, `--reward-preset` (`v2`/`v3`), reward override CLI flags, and `hitless_bonus` (tracked via cumulative episode `damage_taken`) in `RewardConfig` / `CombatTaskBase`.
- Added `AquamentusMixedTask` (`stage0a_aquamentus_mixed`, `stage0a_aquamentus_unlock`) testing realistic Level 1 `1_35s` loadouts across 3 Cortex-authorized weapon modes (`40%` Wood Sword pure melee, `40%` Bow + Wooden Arrows, `20%` Bombs; zero START-menu switching). Verified **39 / 39** tests passing (`5.58 s`).

### Root-Cause Diagnosis of `v3`'s `0.00`-Damage Deadlock on `1_35s_0`

- Live 240-step diagnostic rollouts of `goal0_adaptive_v3/best.pt` across all 3 weapon modes showed Link immediately camping in the upper-left corner `(40, 93)` dodging 3-way fireballs with `0` sword swings and `0.00` damage dealt, never aligning with Aquamentus's `(178, 128)` head hurtbox.
- **`aquamentus_probe_v1` (2.0M dec, 9m 22s, warm-started from `v3/best.pt`, realistic 3–4 containers):** Remained stuck in the low-entropy corner-camping local optimum (`ent → 0.40`, `dmg_out ≤ 0.06`) until `u0136`, where it finally broke through on Bow+Arrows (`aq_bow = 8.8%`, `dmg_out = 1.56` by `u0140`) while `aq_melee` remained at `0.0%` (`0.00` dmg).
- **Exploration unlock (`aquamentus_probe_v2`, 1.5M dec, 6m 34s, warm-started from `probe_v1/best.pt`):**
  - Trained on `stage0a_aquamentus_unlock` (`6` heart containers, `80%` sub-full HP, `ent_coef: 0.035 → 0.012`, `hp_potential_scale = 5.0`, `damage_taken_penalty = 0.25`, `no_damage_penalty = 8.0`) so exploring across the fireball barrage into `(178, 128)` strictly outscored passive stalling — while evaluating periodically on the **unmodified realistic low-HP `stage0a_aquamentus_mixed`** (`3–4` containers, `75%` sub-full HP, `seed = 20000`).

### Realistic Low-HP Evaluation (`stage0a_aquamentus_mixed`, `seed = 20000`, `n = 300`, `u0105` / `best.pt`)

| Weapon Mode | `n` | Win (`room_clear`) | Hitless | Death | No-Dmg | Mean Dmg In (½♥) | Mean Whiffs | Median Win |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (`mixed`)** | **300** | **96.7%** | **65.0%** | **3.3%** | **0.0%** | **0.49** | **2.8** | **2.80 s** |
| **Bow + Arrows (`aq_bow`)** | 116 | **100.0%** | **94.8%** | 0.0% | 0.0% | **0.05** | 1.6 | **2.40 s** |
| **Bombs (`aq_bomb`)** | 66 | **98.5%** | **74.2%** | 1.5% | 0.0% | **0.32** | 1.2 | **2.47 s** |
| **Wood Sword Melee (`aq_melee`)** | 118 | **92.4%** | **30.5%** | 7.6% | 0.0% | **1.03** | 4.8 | **4.33 s** |

- **Verified replays saved (`recordings/`, `verify: ok = True`, `0` menu frames):**
  - `recordings/aquamentus_probe_v2_bow_win.json` (`5/6` HP, Bow+Arrows, 34 decisions / 2.27 s)
  - `recordings/aquamentus_probe_v2_melee_subfull_win.json` (`4/6` sub-full HP, pure Wood Sword melee, 0 bombs/beams, 61 decisions / 4.07 s)

---

## Entry 10 — 2026-12-28: Level 1 Low-HP Suite (`l1_combat`) & 3-Way Reward Calibration A/B

### `l1_combat` Suite & Baselines (`seed = 20000`, `n = 200 / 400`)

Implemented `L1CombatTask` (`l1_combat`: all 11 verified Overworld approach + Level 1 rooms across 7 archetypes — `Octoroks`, `Blue Gels`, `Stalfos`, `Red Goriyas`, `Aquamentus Bow`, `Aquamentus Melee`, `Wallmasters` — at strict `3` heart containers, `80%` sub-full HP `2..5`, Wood Sword, Cortex-gated B-items, zero menu frames) and `Goal0L1FocusTask` (`goal0_l1_focus`: 65% L1 + 35% Goal 0 with room-level `ProbabilisticSelector`). Verified **40 / 40** tests passing.

Controlled 3-way reward calibration on `l1_combat --adaptive` (`2.0M` decisions each, ~8m 50s each, identical warm-start `aquamentus_probe_v2/best.pt`, `seed = 0`, `lr: 2e-4 → 3e-5`, `ent_coef: 0.015 → 0.004`):

| Run / Reward Config | Overall Win (`n=400`) | Hitless | Death | Exit | No-Dmg | Mean Dmg In (½♥) | Aq Bow | Aq Melee | Gel | Goriya | Octorok | Stalfos | Wallmaster |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_best` baseline (`n=200`) | 65.5% | 36.5% | 7.5% | 1.5% | 24.0% | 0.75 | 0.0% | 0.0% | 100% | 53.8% | 85.7% | 94.9% | 81.0% |
| `aq_probe_v2` init (`n=200`) | 69.0% | 31.5% | 13.0% | 13.0% | 5.0% | 1.18 | 100% | 91.7% | 100% | 62.0% | 81.1% | 70.6% | 0.0% |
| **Arm A: `l1_ab_rew_v2`** (`dmg=0.55, hp=2.0, hit0=0.0`) | **86.5%** | **53.0%** | 8.8% | **1.8%** | **3.0%** | **0.77** | **100%** | **95.8%** | **100%** | 69.1% | **91.5%** | 86.7% | **85.1%** |
| **Arm B: `l1_ab_rew_v3`** (`dmg=0.85, hp=3.5, hit0=1.0`) | 83.5% | 49.0% | 9.8% | 2.2% | 4.2% | 0.87 | 97.5% | 87.8% | 100% | 71.1% | 90.1% | 83.1% | 73.9% |
| **Arm C: `l1_ab_rew_v2b`** (`dmg=0.65, hp=3.0, hit0=1.0`) | 83.8% | 43.0% | **6.2%** | 4.2% | 4.5% | 0.82 | **100%** | 93.9% | **100%** | **78.6%** | 87.5% | **93.0%** | 38.6% |

### Key Takeaways for Phase 3 Long Training

1. **Steep damage penalties (`0.85` in Arm B) backfire via melee hesitation:** Arm B showed elevated early `no_damage` stalls (`11.5%` at `u0035`) and worse `dmg_in` (`0.87`) than Arm A (`0.77`) because hanging back caused Link to get cornered by Stalfos and Aquamentus fireballs.
2. **Gentle damage penalty (`0.65`) + positive win-side HP/hitless bonuses (`clear_hp=3.0, hitless=1.0` in Arm C) sharply cuts deaths on hard melee/shooter rooms:** Arm C reduced overall death rate by 30% (`8.8% → 6.2%`), pushed Red Goriyas `+9.5%` (`69.1% → 78.6%`, deaths `26.6% → 18.4%`) and Stalfos `+6.3%` (`86.7% → 93.0%`, `0.0%` death, `0.68` dmg/ep), while only lagging on `1_45w` Wallmaster door-exits (`34.1%` exit) within the short 2M window.
3. **Selected Phase 3 Reward Config (`v2b-firm`):** `damage_taken_penalty = 0.65`, `clear_hp_bonus = 3.0`, `hitless_bonus = 1.0`, `exited_room_penalty = 7.5`, `timeout_penalty = 6.5`, `no_damage_penalty = 6.5`, `death_penalty = 4.5` (strict M30 ordering: `-7.5 ≤ -7.1` even after losing 4 half-hearts).

---

## Entry 11 — 2026-12-28: Level 1 Low-Damage Combat Mastery & Generalist Leap (`l1_mastery_v1`, 11.92M Decisions)

### Run Configuration (`runs/train/l1_mastery_v1`)

- **Task:** `goal0_l1_focus --adaptive` (`65%` Level 1 + Overworld approach rooms / `35%` broader `GOAL0_BUCKETS` with room-level `ProbabilisticSelector`).
- **Warm-start:** `runs/train/l1_ab_rew_v2/checkpoints/best.pt` (`--init-weights`, fresh Adam).
- **Reward (`v2b-firm`, M30-safe):** `damage_taken_penalty = 0.65`, `clear_hp_bonus = 3.0`, `hitless_bonus = 1.0`, `exited_room_penalty = 7.5`, `timeout_penalty = 6.5`, `no_damage_penalty = 6.5`, `death_penalty = 4.5`, `hp_potential_scale = 3.0`, `sword_whiff_penalty = 0.025`.
- **Budget & runtime:** `11,923,273` valid decisions (`838` updates, **53m 27s**, ~4,000 dec/s end-to-end, `112` envs / `14` workers, `lr: 2.5e-4 → 2e-5`, `ent_coef: 0.012 → 0.003`), **0 faults**, **0 menu frames**, `explained_var = +0.94..0.97`, `entropy = 0.56`, `approx_kl = 0.0011`.
- **Milestone checkpoint:** `runs/train/l1_mastery_v1/checkpoints/best.pt` (`u0838`).

### Dual Stationary Evaluation Progression (`goal0` `seed=10000` & `l1_combat` `seed=20000`, `n=200` periodic / `n=400` final)

| Update | Decisions | `l1_combat` Win | `l1` Hitless | `l1` Dmg In | `goal0` Win | `goal0` Hitless | `goal0` Dmg In | B0 | B1 | B2 | B3 (Darknut) | B4 (Boss/Spec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3 u0419` (prior best) | 5.98M | 65.5% | 36.5% | 0.75 | 63.2% | — | — | 89% | 82% | 57% | 47% | 50% |
| `u0060` | 0.85M | 89.5% | 55.0% | 0.70 | 62.5% | 27.0% | 2.04 | 89% | 67% | 56% | 33% | 70% |
| `u0240` | 3.42M | 92.5% | 57.5% | 0.61 | 71.5% | 33.0% | 1.87 | 94% | 75% | 61% | 59% | 77% |
| `u0480` | 6.83M | 94.5% | 68.5% | 0.54 | 81.0% | 41.5% | 1.31 | 97% | 85% | 72% | 72% | 84% |
| `u0660` | 9.39M | 97.5% | 68.5% | 0.41 | 82.0% | 49.0% | 1.11 | 100% | 79% | 74% | 76% | 87% |
| `u0780` | 11.10M | 97.5% | 75.5% | 0.30 | 81.5% | 49.0% | 1.12 | 95% | 79% | 75% | 73% | 91% |
| **`u0838` (`best.pt`, `n=400`)** | **11.92M** | **98.2%** | **77.5%** | **0.33** | **83.8%** | **49.2%** | **1.17** | **97%** | **86%** | **80%** | **78%** | **79%** |

### Final Level 1 Low-HP Suite Verification (`l1_combat`, `seed=20000`, `n=400`, strict 3 containers / 80% sub-full HP)

| Archetype / Room Group | Target Goal | `n` | Win | Hitless | Death | Exit | No-Dmg | Mean Dmg In (½♥) | Mean Whiffs | Median Win |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (`l1_combat`)** | — | **400** | **98.2%** | **77.5%** | **1.2%** | **0.2%** | **0.2%** | **0.33** | **4.5** | **5.27 s** |
| **Octoroks (`0_67`, `0_57`, `0_37`)** | ≥95%, ≤0.5 ½♥ | 71 | **97.2%** | **84.5%** | 1.4% | 0.0% | 1.4% | **0.25** | 3.4 | 3.27 s |
| **Blue Gels (`1_43`)** | ≥98%, ≤0.25 ½♥ | 26 | **100.0%** | **92.3%** | 0.0% | 0.0% | 0.0% | **0.08** | 2.3 | 4.07 s |
| **Stalfos (`1_63`, `1_53`, `1_33`)** | ≥95%, ≤0.6 ½♥ | 74 | **100.0%** | **78.4%** | 0.0% | 0.0% | 0.0% | **0.24** | 5.2 | 5.60 s |
| **Red Goriyas (`1_44`, `1_23`)** | ≥85%, ≤1.0 ½♥ | 95 | **95.8%** | **62.1%** | 4.2% | 0.0% | 0.0% | **0.67** | 4.4 | 7.80 s |
| **Aquamentus (`1_35`, Bow+Arrows)** | ≥90%, ≤1.0 ½♥ | 40 | **100.0%** | **97.5%** | 0.0% | 0.0% | 0.0% | **0.03** | 1.7 | 2.40 s |
| **Aquamentus (`1_35`, Wood Sword)** | ≥75%, ≤1.5 ½♥ | 48 | **100.0%** | **52.1%** | 0.0% | 0.0% | 0.0% | **0.58** | 5.0 | 4.40 s |
| **Wallmasters (`1_45`)** | ≥70%, ≤0.5 ½♥ | 46 | **97.8%** | **97.8%** | 0.0% | 2.2% | 0.0% | **0.02** | 8.3 | 16.00 s |

- **3-Mode Aquamentus (`stage0a_aquamentus_mixed`, `seed=20000`, `n=300`):** **99.7% overall win** (`72.0%` hitless, `0.31` ½♥, `0` faults):
  - `aq_bow`: **100.0%** (`95.7%` hitless, `0.04` ½♥, `2.40 s`)
  - `aq_bomb`: **100.0%** (`69.2%` hitless, `0.31` ½♥, `2.73 s`)
  - `aq_melee`: **99.2%** (`50.4%` hitless, `0.58` ½♥, `4.40 s`)
- **Generalist `goal0` highlights (`seed=10000`, `n=400`, `0.0%` `no_damage`, `0` faults):**
  - `red_darknut_3`: **87.5%** (`37.5%` hitless, `3.0` whiffs; and **100.0%** / `55%` hitless on isolated pure-melee `stage0a_darknut3` `n=20`!)
  - `red_darknut_5`: **79.1%** (`32.6%` hitless), `red_darknut_8`: **65.0%**.
  - `aquamentus`: **100.0%**, `wallmaster`: **100.0%** (`100%` hitless!), `moldorm`: **80.0%**, `manhandla`: **25.0%** (`8.3%` hitless), `red_goriya_5`: **100.0%** (`0.62` ½♥), `red_moblin`: **37.5%** (last zero-win room cleared!).
  - **Every single one of the 33 rooms in `goal0` now has positive win rate, with 13 enemy classes at 100.0% clear.**

### Verified Showcase Replays (`recordings/`, all `verify: ok = True`, `0` menu frames, all sub-full HP & hitless!)

- `recordings/l1_mastery_aquamentus_bow_win.json` (`1_35s_2`, `5/6` HP, Bow+Arrows, **0 dmg**, 1 whiff, 2.67 s, `sig=771100b6595d5fb7`)
- `recordings/l1_mastery_aquamentus_melee_win.json` (`1_35s_0`, `2/6` HP, pure Wood Sword melee, **0 dmg**, 5 whiffs, 4.33 s, `sig=46b2b4edf96af4e8`)
- `recordings/l1_mastery_goriya3_lowdmg_win.json` (`1_44w_1`, `3/6` HP, 3 Red Goriyas, **0 dmg**, 1 whiff, 3.80 s, `sig=fc2e1af0484e5f87`)
- `recordings/l1_mastery_stalfos5_lowdmg_win.json` (`1_53s_0`, `4/6` HP, 5 Stalfos, **0 dmg**, **0 whiffs**, 3.07 s, `sig=67deb0c811bbf8e8`)
- `recordings/l1_mastery_darknut3_retention_win.json` (`3_5cw_0`, `8/12` HP, 3 Red Darknuts pure White Sword melee, 0 bombs, **0 dmg**, 1 whiff, 5.20 s, `sig=3a7c721ded514616`)

### Milestone Verdict

All Level 1 combat prerequisites (§4 of `docs/HANDOFF_L1_COMBAT.md`) are cleared with substantial margin (`98.2%` overall win, `77.5%` hitless, `0.33` ½♥ mean damage taken, `0` faults, `0` menu frames) while simultaneously lifting generalist `goal0` performance from `63.2% → 83.8%`. Cerebellum (`ControlNet`) is ready for **Cortex + Hippocampus integration for the unbroken Goal 1 Level 1 playthrough**.

---

## Entry 12 — 2026-12-28: Stage 1a Multi-Intent Navigation (`GOTO_POINT` + `EXIT_EDGE` + Caves) & First Unbroken Power-On Goal 1 On-Rails Clears!

### Harness & Task Implementation

- **Privileged Navigation Probe & `goal_reached` Termination (`obs.py`, `stepper.py`, `vec_env.py`):**
  - Extended privileged `PROBE_NAMES` (never seen by `ControlNet`) with `link_x`, `link_y`, `goal_val` (max `goal_grid` geodesic value over Link's 2×2 sub-tile footprint), and `nav_mode` (`1.0` for non-`COMBAT` intents).
  - Wired exact `REASON_GOAL_REACHED` termination in `_evaluate_end`:
    - `GOTO_POINT`: within `10 px` Euclidean distance of `(tx, ty)`, cave/dungeon entry (`in_cave` or `level` transition), or pickup acquisition (`sword_gained` / `triforce_gained`).
    - `EXIT_EDGE`: room transition matching commanded cardinal direction (`N/S/W/E`), including South cave/cellar exit (`in_cave: 1 → 0`) and South dungeon exit (`level: >0 → 0`). Any non-matching exit terminates as penalized `exited_room`.
  - Generalized `CombatTaskBase.reward()` to apply Ng et al. potential shaping over `goal_val` (`nav_potential_scale = 4.0`, latching initial `phi` on reset for zero reset spike) with identical `clear_bonus + clear_hp_bonus + hitless_bonus` scale and M30 failure-cost symmetry.
- **New Tasks (`src/loz_harness/task.py`):**
  - `NavL1Task` (`nav_l1`, `seed = 30000`): 5 BFS-verified reachable navigation archetypes across Overworld + Level 1 (`nav_goto_empty`, `nav_goto_contested`, `nav_goto_cave`, `nav_exit_empty`, `nav_exit_contested`, including key-locked doors with `keys = 2`).
  - `MultiIntentL1Task` (`multi_intent_l1`): 45% `nav_l1` + 35% `l1_combat` + 20% `goal0` with per-subtask adaptive `ProbabilisticSelector`.
  - Verified **41 / 41** unit & integration tests passing (`5.99 s`).

### Stage 1a Multi-Intent Training (`runs/train/stage1a_multi_intent_v1`, 5.95M Decisions, 30m 47s)

- **Warm-start:** `runs/train/l1_mastery_v1/checkpoints/best.pt`, `v2b-firm` rewards, `lr: 2e-4 → 2e-5`, `ent_coef: 0.015 → 0.003`, `112` envs / `14` workers, `419` updates, **0 faults**, `explained_var = +0.98`.
- **Milestone checkpoint:** `runs/train/stage1a_multi_intent_v1/checkpoints/best.pt` (`u0419`).

#### Triple Stationary Evaluation (`n = 400` each, disjoint seeds `10000 / 20000 / 30000`)

| Suite | Before (`l1_mastery_v1`) | **After (`stage1a_multi_intent_v1` `u0419`)** | Hitless | Mean Dmg In (½♥) | Wrong Exit | Whiffs | Faults |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`nav_l1` (`seed=30000`)** | 16.5% | **95.5%** | **82.2%** | **0.21** | **0.0%** | **0.2** | 0 |
| **`l1_combat` (`seed=20000`)** | 98.2% | **97.0%** | 69.5% | 0.40 | 0.8% | 3.8 | 0 |
| **`goal0` (`seed=10000`)** | 83.8% | **85.5%** *(new high!)* | 46.5% | 1.26 | 0.8% | 4.8 | 0 |

- **`nav_l1` per-archetype (`n = 400`):**
  - `nav_goto_cave`: **100.0%** (`95.9%` hitless, `0.04` ½♥, `1.60 s`)
  - `nav_goto_contested`: **98.8%** (`81.9%` hitless, `0.19` ½♥, `2.27 s`)
  - `nav_exit_empty`: **94.0%** (`76.0%` hitless, `0.0%` wrong exit, `2.57 s`)
  - `nav_exit_contested`: **93.1%** (`81.4%` hitless, `0.0%` wrong exit, `0.25` ½♥, `2.75 s`)
  - `nav_goto_empty`: **92.3%** (`75.8%` hitless, `0.0%` wrong exit, `1.87 s`)
- **`l1_combat` retention (`n = 400`):** `Aquamentus Bow = 100.0%`, `Aquamentus Melee = 100.0%`, `Stalfos = 98.7%`, `Blue Gel = 96.0%`, `Red Goriya = 95.9%`, `Wallmaster = 95.5%`, `Octorok = 94.3%`.
- **`goal0` retention (`n = 400`):** `B0 = 96.0%`, `B1 = 92.4%`, `B2 = 82.4%`, `B3(Darknuts) = 77.4%`, `B4(Bosses/Spec) = 82.2%`.

### First Unbroken Power-On Goal 1 "On-Rails" Playthrough Verification (`seeds 0..9`)

Evaluated `stage1a_multi_intent_v1/checkpoints/best.pt` live from **console power-on (`0:0x77`)** driven by a simple scripted route emitting only `Intent.goto_point`, `Intent.exit_edge`, and `Intent.combat` (zero bombs, Wood Sword only: `0:0x77` → Sword Cave → 6 Overworld screens → Level 1 `1:0x73` → Keys in `1:0x72`, `1:0x74`, `1:0x53`, `1:0x45` → `1:0x63 → 1:0x53 → 1:0x52 → 1:0x42 → 1:0x43 → 1:0x44 → 1:0x45 → 1:0x35` Aquamentus → Heart Container → `1:0x36` Triforce → Overworld return to `0:0x77`):

- **Result:** **5 / 10 (50%) complete unbroken Goal 1 clears** (start → Triforce → back to `0:0x77`, median **143.8 s** / fastest **132.9 s**); **8 / 10 (80%) reached Aquamentus (`1:0x35`)**; **6 / 10 (60%) beat Aquamentus and entered the Triforce room (`1:0x36`)**.
- **Verified full-run replay (`recordings/`):**
  - `recordings/stage1a_on_rails_goal1_full_run.json` (`seed = 0`, `2,140` decisions, `141.8 s`, finishes back at `0:0x77` with **`8/8` full HP**, `verify: ok = True`, `sig = 98ae0d5f877aa6f5`, playable with live NES APU audio via `loz-harness view recordings/`).

---

## Entry 13 — 2026-12-28: Level 2 & Level 3 Combat Mastery (Dodongo, Manhandla, 8-Darknuts, Moldorm & Retention)

### Harness Upgrades & Verified L2/L3 Roster (`18` Rooms Across `7` Archetypes)

- **Dodongo `$437` Bomb-Hit & `$3D` Stun Effective-HP Tracking (`constants.py`, `obs.py`):**
  - Live RAM audit of `2_0es_0` (Level 2 Boss Dodongo, `0x32`) revealed that `ObjHealth` (`$485`) remains `0xF0` even after swallowing Bomb #1; NES tracks swallowed bombs in `Dodongo_ObjBombHits` (`$437`) and bomb-smoke stun in `ObjStunTimer` (`$3D`).
  - Added privileged effective-HP telescoping for Dodongo (`2.0 → 1.0` on Bomb #1 swallowed or smoke-stun → `0.5` on Bomb #2 doomed → `0.0` dead; strictly privileged, zero `zobs_v1` leakage).
- **Replay Verification Polish (`replay.py`):** Updated `replay_transcript` / `verify` to pass `intent` and `prev_loc` into `_evaluate_end`, bringing `nav_l1` `goal_reached` replays to **100% `verify: ok = True`** (`64/64` eval replays verified across all 4 suites, `0` menu frames).
- **Tasks (`scenario.py`, `task.py`):**
  - `L2L3CombatTask` (`l2_l3_combat`, `seed = 40000`): all 18 verified Level 2 & Level 3 combat rooms across 7 archetypes (`L2_rope`, `L2_goriya5`, `L2_moldorm`, `L2_dodongo`, `L3_zol_keese_trap_bubble`, `L3_darknut`, `L3_manhandla`), mixing realistic Level 2 gear (`60%` Wood / `40%` White Sword, `4–5` containers) and partially upgraded Level 3 gear (`70%` White Sword + `5–6` containers, `15%` White Sword + `4` containers, `15%` Wood Sword stress mix; always `75%` sub-full HP).
  - Isolated boss probes `DodongoTask` (`stage0a_dodongo`) and `ManhandlaTask` (`stage0a_manhandla`: `50%` Combat Bombs / `50%` pure White Sword melee), plus joint `L2L3FocusTask` (`l2_l3_focus`: `65%` `l2_l3_combat` + `20%` `l1_combat` + `15%` `nav_l1` with adaptive `ProbabilisticSelector`).
  - Verified **42 / 42** unit & live emulator tests passing (`5.99 s`).

### Stage 1: Isolated Boss Unlocks (`dodongo_probe_v1` & `manhandla_probe_v1`)

Baseline `stage1a_multi_intent_v1_zobs_v1.pt` scored `78.0%` on `l2_l3_combat` (`n = 200`), with only two bottlenecks: `L2_dodongo` (`4.2%`) and `L3_manhandla` (`30.0%`).

- **`dodongo_probe_v1` (`1.5M` dec, 6m 39s, warm-started from `stage1a_multi_intent_v1_zobs_v1.pt`):**
  - `stage0a_dodongo` (`n = 200`, `seed = 40000`): **`99.5%` win (`199/200`)**, **`84.0%` hitless**, **`0.42` ½♥**, `0.0%` exit, `0` faults.
- **`manhandla_probe_v1` (`1.5M` dec, 6m 55s, warm-started from `dodongo_probe_v1/best.pt`):**
  - `stage0a_manhandla` (`u0100`, `best.pt`): **`85.0%` win** (`manhandla_bomb = 93%`, `manhandla_sword = 72%`), while retaining `82.4%` on Dodongo.

### Stage 2: Long Joint Mastery Run (`runs/train/l2_l3_mastery_v1`, 11.92M Decisions, 58m 15s)

- **Config:** `l2_l3_focus --adaptive`, warm-started from `manhandla_probe_v1/checkpoints/best.pt`, `v2b-firm` M30-safe rewards, `lr: 2.5e-4 → 2e-5`, `ent_coef: 0.012 → 0.003`, `838` updates, `112` envs / `14` workers, **0 faults**, **0 menu frames**, `explained_var = +0.95`.
- **Archived Milestone Checkpoint:** **`checkpoints/l2_l3_combat_v1_zobs_v1.pt`** (`u0838`, `3.26 MB` weights-only, beat `u0700` on 3 of 4 suites at apples-to-apples `n = 400`: `93.15%` vs `92.80%` 4-suite mean).

#### 4-Suite Stationary Evaluation (`n = 400` each = `1,600` episodes, disjoint seeds `10000 / 20000 / 30000 / 40000`)

| Suite | Before (`stage1a_multi_intent_v1`) | **`l2_l3_combat_v1` (`u0838`, `n=400`)** | Hitless | Mean Dmg In (½♥) | Exit | Whiffs | Faults |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`l2_l3_combat` (`seed=40000`)** | 78.0% | **95.5%** | **63.0%** | **0.97** *(−60%!)* | **0.0%** | **2.9** | 0 |
| **`goal0` (`seed=10000`)** | 85.5% | **87.8%** *(new high!)* | **59.5%** | **0.80** | 2.2% | **3.0** | 0 |
| **`l1_combat` (`seed=20000`)** | 97.0% | **93.8%** | **74.0%** | **0.37** | 0.2% | 3.8 | 0 |
| **`nav_l1` (`seed=30000`)** | 95.5% | **95.5%** *(0 regression!)* | **81.8%** | **0.26** | **0.0%** | **0.3** | 0 |

#### Detailed Level 2 & Level 3 Breakdown (`l2_l3_combat`, `u0838`, `n = 400`, `seed = 40000`)

| Archetype / Room Group | `n` | Win | Hitless | Death | Mean Dmg In (½♥) | Mean Whiffs | Median Win |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **L2 Dodongo (`2_0e`)** | 46 | **100.0%** | **87.0%** | 0.0% | **0.39** | 4.0 | 5.63 s |
| **L2 5-Red Goriyas (`2_5e`, `2_1e`)** | 53 | **100.0%** | **52.8%** | 0.0% | **0.81** | 3.3 | 6.47 s |
| **L2 Moldorm (`2_3e`)** | 54 | **100.0%** | **72.2%** | 0.0% | **0.39** | 3.3 | 7.00 s |
| **L2 Ropes (`2_6e`, `2_4e`, `2_7e`, `2_2e`)** | 41 | **100.0%** | **68.3%** | 0.0% | **0.32** | 0.9 | 3.60 s |
| **L3 Zols/Keese/Traps/Bubbles (`3_7b..3_49`)** | 60 | **100.0%** | **81.7%** | 0.0% | **0.30** | 2.0 | 3.93 s |
| **L3 Red Darknuts (`3_5b/c`, `3_59`, `3_69`)** | 88 | **95.5%** | **61.4%** | 3.4% | **1.20** | 3.7 | 8.33 s |
| ↳ `red_darknut_3` / `red_darknut_5` / `red_darknut_8` | 40 / 18 / 30 | **97.5% / 100.0% / 90.0%** | **72.5% / 72.2% / 40.0%** | 2.5% / 0% / 6.7% | **0.78 / 0.67 / 2.10** | 2.4 / 3.6 / 5.7 | — |
| **L3 Manhandla (`3_4d`, 50% Bomb / 50% Sword)** | 58 | **75.9%** | **24.1%** | 24.1% | **2.95** | 2.2 | 5.10 s |
| ↳ `stage0a_manhandla` split (`n=200`): **Bomb / Pure Sword** | 115 / 85 | **93.0% / 81.2%** | **40.0% / 4.7%** | 7.0% / 18.8% | **2.06 / 4.98** | — | 3.67 s / 11.07 s |

- **`goal0` retention highlights (`n = 400`):** `B0 = 96.0%`, `B1 = 87.5%`, `B2 = 72.1%`, **`B3 (Darknuts) = 95.3%` (`73.3%` hitless, `0.81` ½♥!)**, **`B4 (Bosses/Spec) = 93.0%` (`56.3%` hitless, `0.96` ½♥!)**.

### Verified Showcase Replays (`recordings/`, all `verify: ok = True`, `0` menu frames, ALL HITLESS!)

- `recordings/l2_l3_dodongo_bomb_win.json` (`2_0es_0`, `5/8` HP, Dodongo bomb kill, **0 dmg**, 1 whiff, `2.07 s`, `sig=898f8120633587b7`)
- `recordings/l2_l3_manhandla_bomb_win.json` (`3_4dw_2`, `6/12` HP, Manhandla bomb burst, **0 dmg**, **0 whiffs**, `1.27 s`, `sig=836da0d61a4c4c28`)
- `recordings/l2_l3_moldorm_win.json` (`2_3es_0`, `6/10` HP Wood Sword, Moldorm clear, **0 dmg**, 2 whiffs, `6.13 s`, `sig=feb1d5dff01c734a`)
- `recordings/l2_l3_darknut8_win.json` (`3_69n_0`, 8 Red Darknuts clear, **0 dmg**, 2 whiffs, `3.80 s`, `sig=06e49502430c9518`)
- `recordings/l2_l3_goriya5_win.json` (`2_5es_2`, `3/10` HP Wood Sword, 5 Red Goriyas clear, **0 dmg**, **0 whiffs**, `5.47 s`, `sig=0c3670f69ce89cef`)
- `recordings/l2_l3_bubble_zol_win.json` (`3_49s_0`, Keese + Zols + Bubbles clear, **0 dmg**, **0 Bubble touches**, 1 whiff, `3.07 s`, `sig=62ccd81187557749`)

### Cortex Design Note (From On-Rails Replay Review)

- **Mid-combat tactical pickup interrupts (Clock / Stopwatch, Hearts, Fairies, Bombs):** Waiting until `room_clear` to collect drops wastes **Clock (`0x21`)** (which freezes all remaining enemies in the current room) and lets mid-fight **Hearts (`0x22`)**, **Fairies (`0x23`)**, and **Bomb drops (`0x00`)** despawn (~8.5 s NES lifetime). Because `zobs_v1["pickups"]` already exposes dropped items with exact `sprite_id = 0x80 + item_id` and `(abs_x, abs_y)` and `ControlNet` already scores `96.4%` on `nav_goto_contested`, **Cortex** should issue a brief `GOTO_POINT(px, py)` interrupt during `COMBAT` for high-priority drops (Clock when `≥ 2` enemies remain; Fairy/Heart when hurt or 1–2 half-hearts from Sword Beams; Bombs when below reserve) and immediately resume `COMBAT` once collected or despawned.

---

## Entry 14 — 2026-12-29: `Hippocampus` + `AlgorithmicCortex` + `PUSH_BLOCK` Geodesic Seeding — Autonomous (Off-Rails) Goal 1 Achieved (`9/10`, `0` Deaths)!

### Architecture Delivered (Strictly Fair `zobs_v1` + `hud_map`)

1. **`PUSH_BLOCK` Opposite-Face Geodesic Seeding (`src/loz_harness/grid.py`):**
   - Updated `compute_goal_grid` so `IntentMode.PUSH_BLOCK` locates the target `2×2` `TILE_BLOCK` metatile and seeds ONLY walkable cells on the **opposite pushing face** (`S` face for `dir="N"`, `N` face for `dir="S"`, `E` face for `dir="W"`, `W` face for `dir="E"`), routing Link around the block instead of jamming it from the wrong side.
2. **`Hippocampus` (`src/loz_agent/hippocampus.py`):**
   - Strictly fair persistent multi-layer world graph (`overworld`, `dungeon@0x<row><col>`, `cave`/`cellar` sub-nodes inferred purely from fair `hud_map`, `exits`, and `grid` — zero privileged RAM).
   - Tracks Overworld split border spans (`EXIT_EDGE(dir, span)`), room clear status (`cleared_all_enemies`) with a 6-decision (`0.40 s`) post-clear settle window so delayed room drops and shutters materialize cleanly, interior `2×2` push-block candidates + unreachable stairs detection, fair Triforce-warp detection, `ObjectiveLedger` structured context retention, BotA-compatible `drain_memory_events()`, and `render_room_ascii` / `render_world_ascii` for future LLM Cortices.
   - 9 event-driven `WakeTrigger`s including mid-combat `HIGH_VALUE_DROP` (Clock, Fairy, Heart, Bomb) and `PICKUP_APPEARED`.
3. **`AlgorithmicCortex` & `TwoLayerPolicy` (`src/loz_agent/cortex.py`, `src/loz_harness/replay.py`):**
   - Strictly fair `Cortex` protocol + `AlgorithmicCortex` v1 with **zero hardcoded dungeon layouts**: Overworld BFS toward optional manual-style dungeon hint `(7, 3)` + Sword cave acquisition + Triforce BFS return to `0:0x77`; Dungeon BFS + Compass Triforce homing (unlocking doors toward `(tri_col, tri_row)` first when `keys > 0`), mid-combat tactical drop preemption, Wallmaster & combat-stall escape, cleared-room `PUSH_BLOCK` solver, and `TwoLayerPolicy` + `run_two_layer_episode` with `TelemetryRecorder` logging and deterministic `menu_swaps` replay verification.
   - Verified **47 / 47** unit & live emulator tests passing (`uv run --offline pytest -v`, `6.11 s`).

### Autonomous (Off-Rails) Goal 1 Benchmark (`power_on=True`, `0:0x77` → Sword → Level 1 → Triforce → Return to `0:0x77`)

- **Policy:** `AlgorithmicCortex` + `Hippocampus` + `checkpoints/l2_l3_combat_v1_zobs_v1.pt` (stochastic, `reset_hidden_on_room=True`, `seed = 0..9`, `max_decisions = 5000`).

| Metric (`n = 10` seeds) | Result | Notes |
| :--- | ---: | :--- |
| **Wood Sword Acquired (`0:0x77` cave)** | **10 / 10 (100.0%)** | Zero swordless dungeon entries |
| **Entered Level 1 (`0:0x37`)** | **10 / 10 (100.0%)** | Fair Overworld BFS (8 OW screens visited) |
| **Map / Compass / Boomerang** | **10 / 10 (100.0%)** | Collected via fair Dungeon BFS + delayed drop detection |
| **Reached & Beat Aquamentus (`1:0x35`)** | **9 / 10 (90.0%)** | 1 timeout (`seed=7` stalled in `1:0x33` water maze) |
| **Collected Triforce (`1:0x36`)** | **9 / 10 (90.0%)** | Navigated U-wall enclosure + detected fair Triforce warp |
| **Returned to Start (`0:0x77`) — Full Goal 1!** | **9 / 10 (90.0%)** | Fair BFS back across explored Overworld graph |
| **Deaths** | **0 / 10 (0.0%)** | Zero deaths across all 10 full power-on runs |
| **Median Full Clear Time** | **2,466 dec (163.4 s)** | Fastest: `2,253 dec` (`149.1 s`, `seed=4`); `74.4` Cortex calls/run |

- **Verified Full Autonomous Replay (`recordings/`):**
  - `recordings/goal1_autonomous_verified.json` (`seed=4`, `2,253` decisions / `149.1 s`, `72` Cortex calls, `verify: ok = True`, `sig = 86dbcdff51598876`, full Cortex thoughts/reasons & Hippocampus memory writes viewable in `loz-harness view recordings/`).

### Zero-Shot `PUSH_BLOCK` Live Probe (`1_22c_0` Bow Diamond, `n = 10` seeds)

- Using the exact opposite-face geodesic seeding in `grid.py` with **zero additional training**, `l2_l3_combat_v1` + `AlgorithmicCortex` achieved:
  - **West diamond block pushed (`N`/`S`, never jamming East):** **`10 / 10` (100.0%)**
  - **Descended into Bow cellar (`1:0x7f`):** **`9 / 10` (90.0%)**

---

## Entry 15 — 2026-12-29: Strict Directional `PUSH_BLOCK` (4×4 Quadrant Mastery) & `BOMB_POINT` Fine-Tune (`stage1b_multi_intent_v1`)

### Root-Cause Diagnosis From Replay Inspection

- Replay review of `1:0x42` (`PUSH_BLOCK N`) showed Link arriving on the South face, pressing `N` for 2 decisions (NES Zelda 1 requires ~16–20 continuous frames / 4–5 decisions), then sidestepping East and pushing **West**.
- Three compounding causes fixed structurally:
  1. **Block origin alignment (`src/loz_agent/hippocampus.py`):** Switched `_detect_interior_blocks` from block center `((c0+1)*8, 56+(r0+1)*8)` to NES sprite top-left `(c0*8, 56+r0*8)` to match Link's top-left `(px, py)` with zero horizontal/vertical bias on all 4 push faces.
  2. **GRU reset on mid-room intent transitions (`src/loz_agent/cortex.py`):** Added `reset_hidden_on_intent_change=True` in `TwoLayerPolicy` so `COMBAT → PUSH_BLOCK / GOTO_POINT / EXIT_EDGE` switches clear stale combat hidden state cleanly.
  3. **Explicit `PUSH_BLOCK` (strict directional) & `BOMB_POINT` training (`vec_env.py`, `intent.py`, `replay.py`, `task.py`):**
     - `_evaluate_end` verifies exact 2×2 block displacement `(r0, c0) → (dr0, dc0)` for `PUSH_BLOCK` (`REASON_GOAL_REACHED` on exact direction; immediate `REASON_EXITED_ROOM` failure on any wrong-direction push) and intact bomb-wall opening (`exits[slot, 4]`) / blast proximity (`≤ 26 px`) for `BOMB_POINT`.
     - Added `PushBombTask` (`push_bomb`, `seed=50000`) covering all 4 push directions (`N/S/W/E`) from **all 4 spawn quadrants (`SW, NW, NE, SE`)** around `states/1_42_cleared*.state` plus `1_22c/e` & `5_06c/w`, alongside intact bomb walls (`1_53s N`, `1_44w S`, `2_1es / 3_5bs / 3_4cs E`) and 4-wall/interior bomb targets.
     - Added `Stage1bMultiIntentTask` (`stage1b_multi_intent`: `35% push_bomb + 35% l2_l3_combat + 15% l1_combat + 15% nav_l1`).
     - Verified **48 / 48** unit & live tests passing (`uv run --offline pytest -v`).

### Training Progression & Archived Checkpoint (`checkpoints/stage1b_multi_intent_v1_zobs_v1.pt`)

- **Zero-shot baseline (`l2_l3_combat_v1`, `push_bomb`, `n=200`):** `25.5%` overall (`push_W = 0.0%` with `100%` wrong-direction push, `push_E = 33.3%`, `push_S = 35.9%`, `push_N = 67.6%`, `bomb_wall = 14.8%`, `bomb_point = 3.8%`).
- **`stage1b_push_bomb_v1` (`4.45M` dec, 23m 49s, warm-started from `l2_l3_combat_v1`):** `push_bomb = 99.2%`, `l2_l3_combat = 95.2%`, `nav_l1 = 96.2%`, `l1_combat = 95.8%`, `goal0 = 88.0%`. Catch: from unseen NE spawn in `1:0x42`, `PUSH_BLOCK N` still bumped the North face (`S=9/10`).
- **`stage1b_push_bomb_v2` (`2.18M` dec, 11m 36s, 4-quadrant polish from `v1`):** Archived as **`checkpoints/stage1b_multi_intent_v1_zobs_v1.pt`** (`3.26 MB` weights-only, `804,396` params, `0` faults, `0` menu frames).

#### 5-Suite Stationary Evaluation (`n = 400` each = `2,000` episodes, disjoint seeds `10000..50000`)

| Suite | Before (`l2_l3_combat_v1`) | **`stage1b_multi_intent_v1` (`v2 u0154`, `n=400`)** | Hitless | Exit / Wrong-Dir | Faults |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`push_bomb` (`seed=50000`)** | 25.5% | **99.2%** *(N:98% S:99% W:100% E:100% Wall:99% Pt:100%)* | **97.5%** | **0.8%** | 0 |
| **`l2_l3_combat` (`seed=40000`)** | 95.5% | **96.8%** *(new high! Manhandla: 88%, Darknut: 96%)* | **68.5%** | **0.2%** | 0 |
| **`nav_l1` (`seed=30000`)** | 95.5% | **96.2%** *(new high!)* | **86.2%** | **0.0%** | 0 |
| **`l1_combat` (`seed=20000`)** | 93.8% | **94.5%** | **75.2%** | 2.0% | 0 |
| **`goal0` (`seed=10000`)** | 87.8% | **89.8%** *(new high! B0:98.7% B2:81.4% B4:95.8%)* | **62.7%** | **1.2%** | 0 |

#### Strict 4-Quadrant × 4-Direction Push Verification (`1:0x42`, 5 trials each = `80` episodes)

- **`SW`: `N=5/5, S=5/5, W=5/5, E=5/5`** | **`NW`: `N=5/5, S=5/5, W=5/5, E=5/5`** | **`NE`: `N=5/5, S=5/5, W=5/5, E=5/5`** | **`SE`: `N=5/5, S=5/5, W=5/5, E=5/5`** → **`80 / 80 (100.0%)` exact directional match!**

#### Autonomous (Off-Rails) Goal 1 Benchmark (`n = 10` seeds, `power_on=True`)

- **Reached Aquamentus:** **`10 / 10 (100.0%)`** | **Full Goal 1 Clear + Return to `0:0x77`:** **`9 / 10 (90.0%)`** (`0` timeouts, `1` boss death on `seed=7`; median clear **`2,346` dec / `155.4 s`**, mean **`78.8`** Cortex calls).
- **Verified Autonomous Replay:** `recordings/goal1_autonomous_verified.json` (`seed=4`, `2,277` dec / `150.8 s`, `77` Cortex calls, `verify: ok = True`, `sig = 24a117848cacf678`) — explicitly verified `1:0x42` (`d=1530→1558`): **`commanded = PUSH_BLOCK N` → `ACTUAL_PUSH = N`**!

---

## Entry 16 — 2026-12-29: Local LLM `Cortex v2` (`OllamaCortex`, `gemma4:26b`), Decision-Outcome Tracing, Pure-Geometry Landmarks & First Autonomous LLM Goal 1 Clear!

### 1. Infrastructure Delivered (Strictly Vision-Fair, Zero Biome Cheating)

- **Closed Decision-Outcome Tracing (`src/loz_agent/hippocampus.py`, `cortex.py`):**
  - Every `DecisionRecord` in `recent_history` is now closed in `Hippocampus.observe()` before the next Cortex wake with `outcome` (`entered_cave`, `moved_to`, `collected:+wood_sword`, `room_cleared`, `triforce_warp->(7,3)`, `stalled`, etc.), `loc_after`, `elapsed_s`, `dmg_delta`, `hp_after`, and fair HUD `items_gained` deltas. Backfilled onto `cortex_decisions.jsonl` on every live run.
  - Deduplicated `stalled_in_room` (`summarize_stalls` → `"EXIT:W (x3)"`) and added fair `[STALLED xN]` annotations on `DOORS_HERE`.
- **Pure-Geometry Topological Landmarks (`extract_geometry_landmarks` in `hippocampus.py`):**
  - Derived strictly from `zobs_v1["grid"]` (`22×32`) with zero biome/sprite peeking: `water`/`water_lake` + border sides, `bridge_W`/`bridge_E`/`bridge_N`/`bridge_S` (narrow 1–4 sub-tile walkable strips flanked on opposite sides by `TILE_WATER`), `island` (water on opposite borders + bridge/single exit), `cave_mouth`/`stairs`, and `split_border_<dir>`.
  - Upgraded `render_world_ascii()` with door-state edge connectors (`-`/`|`/`L`/`S`) and landmark symbols (`D`/`C`/`=`/`~`), plus persistent Tier-1 `build_macro_summary()` (visited landmarks/portals, unvisited frontier, uncleared rooms, locked/shutter rooms) — keeping `render_world_ascii_compact()` for context ablations.
- **Local LLM `Cortex v2` (`src/loz_agent/llm_cortex.py`, `configs/cortex_models.yaml`, `src/loz_agent/cortex_bench.py`):**
  - Ported BotA's `OllamaCortex v2.1` (`oneOf` discriminated JSON schema: `combat` w/ fair `b_item`, `exit_edge` w/ `span_idx`, `pickup`, `enter_cave`, `push_block`, `bomb_wall`, `goto_tile`, plus strategy-only `notes`), zero-dep `OllamaClient`, strict state legality validation + 1 retry + honest minimal fallback (zero silent BFS).
  - Pinned `ControlNet` (`checkpoints/stage1b_multi_intent_v1_zobs_v1.pt`) to `cpu` so 100% of RTX 4090 VRAM stays free for `gemma4:26b` (`think=False`, `num_ctx=8192`).
  - Added CLI `loz-cortex-bench` (`offline` 10-case Stage-A suite + `goal1` live power-on runner writing `summary.json`, `episodes.jsonl`, `cortex_decisions.jsonl`, and verified replays). Verified **53 / 53** tests passing (`tests/test_llm_cortex.py` + full suite).

### 2. Goal (a) Sanity Check — Stage-A 10-Case Offline Benchmark (`gemma4:26b`)

- **`guided` + `structured`:** **`10 / 10 (100.0%)`** (`11` calls, `1` retry, **`0` HTTP errors, `0` fallbacks**, `261.8 ms` p50).
- **`vague` + `structured`:** **`10 / 10 (100.0%)`** (`11` calls, `1` retry, **`0` HTTP errors, `0` fallbacks**, `277.1 ms` p50).
- **`AlgorithmicCortex` reference:** `10 / 10 (100.0%)`.

### 3. Live Power-On Goal 1 Benchmark (`Start 0:0x77 → Sword → Level 1 → Triforce → Return 0:0x77`, `seeds 0..4`, `max_decisions = 5000`, `stage1b_multi_intent_v1_zobs_v1.pt` on CPU)

All `gemma4:26b` arms recorded **0 HTTP errors and 0 fallbacks** across **2,673 total live LLM calls** (`277–401 ms` median p50):

| Arm (`n = 5` seeds: `0..4`) | Sword | Entered L1 | Map / Boomerang | Compass | Boss / Triforce | **Full Goal 1 (Return)** | Med Dec (L1 / Tri) | Mean Calls | OW / DG Rooms | Revisit / Loops | LLM p50 (Err / FB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AlgorithmicCortex` (`hint=(7,3)`) | 100% | 100% | 80% / 80% | 100% | 80% / 40% | **40% (2/5)** | 485 / 2180 | 59.4 | 8.0 / 11.6 | 1.51 / 6.0 | — |
| `AlgorithmicCortex` (`hint=None`) | 100% | 0% | 0% / 0% | 0% | 0% / 0% | 0% | — / — | 35.2 | 6.0 / 0.0 | 2.17 / 5.0 | — |
| **Arm 1 (v1):** `gemma4` `guided` + `structured` *(pre-`[BRIDGE]` tag)* | 100% | 20% | 0% / 0% | 0% | 0% / 0% | 0% | 545 / — | 21.4 | 8.4 / 1.0 | 1.28 / 1.8 | 369 ms (11 / 0) |
| **Arm 2 (b-i):** `gemma4` `vague` + `structured` | 100% | 0% | 0% / 0% | 0% | 0% / 0% | 0% | — / — | 51.8 | 8.8 / 0.0 | 1.27 / 1.2 | 377 ms (**0** / 0) |
| **Arm 3 (v1):** `gemma4` `guided` + `minimal` *(pre-`[BRIDGE]` tag)* | 100% | 0% | 0% / 0% | 0% | 0% / 0% | 0% | — / — | 19.2 | 6.6 / 0.0 | 1.74 / 2.4 | 277 ms (4 / 0) |
| **Arm 1b (b-ii):** **`gemma4` `guided` + `structured` (v2)** | **100%** | **80% (4/5)** | **80% / 80%** | 20% | **60% / 60% (3/5)** | **20% (1/5)** | **425 / 2149** | 119.8 | 11.2 / 10.0 | 3.39 / 31.6 | 401 ms (81 / 0) |
| **Arm 3b (c):** `gemma4` `guided` + `minimal` (v2) | 100% | 40% (2/5) | 40% / 40% | 0% | 20% / 20% (1/5) | 0% | 560 / 2435 | 38.2 | 6.8 / 4.4 | 1.94 / 5.6 | 279 ms (19 / 0) |
| **Arm 4 (c):** `gemma4` `guided` + `no_outcomes` (v2) | 100% | **100% (5/5)** | **100% / 100%** | **100%** | **0% / 0%** *(5/5 timeout)* | 0% | **405** / — | 146.0 | 7.0 / 12.6 | **4.97 / 42.6** | 366 ms (58 / 0) |
| **Arm 5 (c):** `gemma4` `guided` + `structured --no-notes` (v2) | 100% | 80% (4/5) | 80% / 80% | 40% | 40% / 40% (2/5) | 0% | 421 / 2108 | 92.4 | 11.2 / 9.8 | **2.47 / 19.4** | 373 ms (56 / 0) |

### 4. Key Scientific Findings Across (a), (b), and (c)

1. **(a) Viability confirmed decisively:** `gemma4:26b` drove a **complete autonomous power-on Goal 1 playthrough** (`Arm 1b seed=00`: `Start → Sword → Overworld Bridge → Level 1 → Aquamentus → Triforce → Return to 0:0x77` in `4,109` dec / `272.7 s`, `115` LLM calls, `0` fallbacks), **exceeded `AlgorithmicCortex`'s Triforce clear rate on the exact same 5 CPU seeds (`60%` vs `40%`)**, and autonomously used mid-combat Clock/Heart/Fairy pickups and the Wood Boomerang (`b_item="boomerang"`).
2. **(b) Navigation intuition vs. landmark grounding:**
   - Under **`vague` instructions (Arm 2)**, `gemma4:26b` showed **no evidence of memorized Zelda-1 Overworld hex routing**: on 5/5 seeds it systematically marched East from `(7,7) → (8,7) → ... → (15,7)` fighting ~20 Overworld rooms/run (`0/5` L1).
   - Under **`guided` pure-geometry landmark instructions (zero hex coords)**, 5/5 seeds headed immediately North toward the lake. However, **landmark placement in the prompt mattered critically**: in v1 (where `bridge_W` appeared only in `LANDMARKS_HERE`), 4/5 seeds overshot `(8,3)` North to `(8,2)`; once `[BRIDGE]` and `[ON ISLAND]` were surfaced directly on the `DOORS_HERE`/`CAVE_HERE` action lines (v2), **80–100% of seeds crossed straight into Level 1 in 405–425 decisions** (faster than `AlgorithmicCortex`'s 485!).
3. **(c) Context-retention ablations exposed two sharp, actionable mechanisms:**
   - **Decision-outcome tracing is load-bearing inside dungeons:** Stripping ONLY closed outcomes (`Arm 4: no_outcomes`) reached Level 1 on 5/5 seeds and collected 100% Map/Compass/Boomerang, yet collapsed **Boss/Triforce clears from `60% → 0%`** (5/5 timed out oscillating `(2,5) ↔ (3,5) ↔ (4,5)` with a key in hand because Gemma couldn't see `moved_to` cycles in `recent_history`!).
   - **Structured macro memory beats minimal BotA-style context (`80% → 40%` L1, `60% → 20%` Triforce):** Without `macro_summary` + connected `WORLD_MAP`, `minimal` re-entered the same Overworld shop cave twice (`seed=4`) and lost track of explored vs. unvisited Overworld paths.
   - **Why `3/5` Triforce wins yielded only `1/5` Return-to-Start (Phase-transition / stale-`notes` drift):** Both `notes=True` (Arm 1b) and `notes=False` (Arm 5) showed phase-retention failure after the Triforce warp: with `notes`, stale notes (*"exit the island east"*) kept pushing `seed=2, 3` East across `(8,7) → (13,7)` long after leaving the island; without `notes` (Arm 5), after a single mid-return heart/rupee pickup Gemma forgot `triforce_warps=1` (buried in `STATE_JSON.ledger`) and reverted to *"heading north toward dungeon"*. **Next lever:** surface an explicit top-level fair `OBJECTIVE_PHASE` header from `ObjectiveLedger` + auto-reset/prune `notes` on major phase transitions (`SWORD`, `DUNGEON`, `TRIFORCE_WARP`).

### Verified Replay Artifact

- **`recordings/goal1_cortex_v2_gemma4_verified.json`** (`Arm 1b seed=00`, `4,109` dec / `272.7 s`, `115` `gemma4:26b` calls, `verify: ok = True`, `sig = a0bf1c1230ca4649`, full LLM reasons/notes & Hippocampus memory stream + 44.1 kHz NES APU audio playable via `loz-harness view recordings/`).

### 5. Logged Next Ideas & Vision-Cortex Micro-Benchmark (2026-12-29)

1. **Context-Retention Follow-Up (Goal `c`):**
   - Promote an explicit fair **`OBJECTIVE_PHASE`** status line at the top of the prompt derived strictly from `ObjectiveLedger` (e.g., `NEED_WEAPON` → `SEEK_DUNGEON` → `CLEAR_DUNGEON` → `RETURN_TO_START(7,7)`).
   - Auto-prune or phase-reset `notes` whenever `ObjectiveLedger` crosses a major phase boundary (`sword_acquired`, `entered_dungeon`, `triforce_warps` incremented) so stale instructions (*"exit the island east"*) cannot persist across layers/phases.
   - Explore compact visited-loop / key-reminder annotations inside `MACRO_MEMORY` to prevent stateless 3-room dungeon ping-pong (`(2,5) ↔ (3,5) ↔ (4,5)`).
2. **Direct Screenshot Input to Multimodal `Cortex v2` (~1 frame per `ROOM_ENTERED`, zero change to `Cerebellum`):**
   - Both `gemma4:26b` and `qwen3.8:27b` natively support vision in Ollama (`images: [base64_png]`). Feeding 1 raw NES screenshot per screen transition lets the VLM infer visual topography/biomes (forests, cliffs, bridges, dead-tree dungeon entrances, cave text) directly from pixels **without** hand-coded biome classifiers or an ASCII room intermediary — while leaving `Cerebellum` (`ControlNet`) completely untouched.
   - **Live `gemma4:26b` RTX 4090 Latency & Perception Micro-Benchmark (`256×240` RGB PNG, `~3.5–4.4 KB`, `think=False`):**
     - **Latency is NOT prohibitive:** After a one-time `12.4 s` vision-projector cold load on call 1, each `256×240` screenshot adds only **`~108` prompt tokens** (`143` vs `35` text-only) and executes in **`176.6 ms`** for a 23-token JSON decision (`284–331 ms` for 45–54 token descriptions vs `200.1 ms` text-only warm). At ~25–30 `ROOM_ENTERED` calls per Goal 1 run, total added latency is negligible (`< 2–3 s` per full playthrough).
     - **Empirical perception quality (raw `256×240` pixels, zero hints):**
       - `0_77` (Start): **Accurate** — *"sandy clearing surrounded by dense green forests, dark cave entrance in upper left; N/W/E passable, S blocked by trees."*
       - `0_38s_0` (Lake+Bridge): **Mixed** — spotted the *"blue water body on the left, tan sandy area on the right, connected by a brown brick bridge"*, but misread the West bridge edge as *"blocked by water"* and chose `exit_edge N` in raw JSON.
       - `0_37e_0` (Level 1 Island): **Misread** — saw the brown dead-tree walls as an *"indoor brick room"* and hallucinated N/S passable exits (missing the 16 px side water strips and central entrance).
       - `1_44w_0` (Dungeon Goriya): **Mostly accurate** — recognized *"tiled blue floor dungeon room"* and open West door.
     - **Design takeaway:** Raw screenshots are cheap enough to attach on `ROOM_ENTERED` (and worth testing with playfield crop + 2× nearest-neighbor upscale for ViT patch sharpness), **paired with** structured fair `DOORS_HERE` / `CAVE_HERE` / `WORLD_MAP` rather than replacing them — letting vision supply rich non-cheating visual/topographic semantics while `Hippocampus` guarantees exact exit legality and spatial memory.
   - **Conditional Switch Implemented & Verified (`--cortex-vision=true` / `--vision-mode off|on_enter|always`, `--vision-scale 1|2`, `--vision-crop-playfield`):**
     - Wired end-to-end across `hippocampus.py`, `cortex.py` (`TwoLayerPolicy`), `llm_cortex.py` (`encode_rgb_png_b64`, `wants_vision`, `supports_vision` guard in `configs/cortex_models.yaml`), and `cortex_bench.py` (`ZeldaSession(render=...)` enabled automatically only when vision is active; `ControlNet` untouched; **54 / 54 tests passing**).
     - **Live verification (`gemma4:26b`, `guided` + `structured`, `--cortex-vision=true` → `vision_mode="on_enter"`):**
       - Stage-A offline: **`9 / 10 (90.0%)`** (`4` images attached, **`252.6 ms` p50**, `0` HTTP errors, `0` fallbacks).
       - Live Goal 1 `seed=00` smoke: **Got Sword + Entered L1 (`523` dec) + Map + Compass + Boomerang + Beat Aquamentus + Claimed Triforce (`2,878` dec)** in **`55.9 s` wall** (`102` calls, **`37` screenshots**, `381 ms` p50, **`revisit = 1.48`, `loops = 4`**, `0` HTTP errors, `0` fallbacks, deterministic replay `verify: ok = True`).
     - CLI usage & flag reference documented in [`docs/USAGE.md`](USAGE.md) and [`README.md`](../README.md).

---

## Entry 17 — 2026-12-30: Zero-Rails Cortex Hygiene, GBNF Post-Hoc Coercion Discovery & Game-Agnostic `Milestone Rethink`

### 1. Zero-Rails Interface & Episodic Memory Hygiene (`hippocampus.py`, `llm_cortex.py`)

- **Per-room factual incident memory (zero rails):** Added `warped_to_entrance_count`, `dmg_taken_total`, and `stalls_total` to `RoomMemory` (strictly fair HUD/transition observations). Non-adjacent same-dungeon transitions back to `dungeon_entrance_room` (e.g., Wallmaster grabs) now close `DecisionRecord.outcome` as `warped_to_entrance(c,r)` instead of `moved_to(c,r)`, appear in `macro_summary.hazard_rooms`, and annotate neighbor entries in `DOORS_HERE` (e.g. `visited(2x, uncleared, warped_to_entrance=1x, dmg=2)`).
- **Explicit `DOORS_HERE (PASSABLE: ...)` header + optional `build_response_schema_for_snapshot`:** Added snapshot-derived grammar masking (`constrain_schema_actions`, default `False`) and surfaced passable directions directly on the `DOORS_HERE` header before the LLM generates `reason`.

### 2. Game-Agnostic `Milestone Rethink` (`--rethink-on-milestone=true`, `--rethink-use-think=true`)

Instead of hardcoding Zelda phase-state rails or forcibly wiping `notes`, `Hippocampus` records purely factual structural transition tags (`entered_dungeon`, `exited_dungeon`, `triforce_warp`, `warped_to_entrance`, and permanent progression item gains `+wood_sword`/`+compass`/`+wood_boomerang`/`+heart_container`/`+triforce`). On those rare (~2–6 per run) turns, `OllamaCortex`:
1. Prepends a generic `MILESTONE_RETHINK` reflection cue asking the model to re-assess its situation against the quest goal and update/prune obsolete `notes`.
2. Requires `"notes"` in that turn's JSON schema so the LLM itself writes a fresh progression plan.
3. Enables `think=True` (`rethink_use_think=True`, with automatic `think=False` retry fallback).

Verified **56 / 56** unit & live emulator tests passing (`tests/test_llm_cortex.py` + full suite).

### 3. Live `gemma4:26b` Sanity Check (`seeds 0..4`, `guided` + `structured`) & Key Scientific Discovery

- **Stage-A offline (`gemma4:26b`, `--rethink-on-milestone=true`):** **`10 / 10 (100.0%)`**, `0` retries, `0` schema errors, `0` fallbacks, `273.1 ms` p50 (milestone thinking calls `1.2–4.3 s`).
- **Live Goal 1 (`seeds 0..4`, `max_decisions = 5000`, `stage1b_multi_intent_v1_zobs_v1.pt` on CPU):**

| Arm (`gemma4:26b`, `guided` + `structured`, `seeds 0..4`) | Sword | Entered L1 | Map / Boom | Boss / Triforce | **Full Return** | Mean Calls | Revisit / Loops | Schema Err / FB | Rethinks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entry 16 Baseline (`Arm 1b`) | 100% | 80% (4/5) | 80% / 80% | **60% (3/5)** | 20% (1/5) | 119.8 | 3.39 / 31.6 | 81 / 0 | 0 |
| Hygiene + Rethink **(`constrain_schema_actions=True`)** | 100% | **0% (0/5)** | 0% / 0% | 0% (0/5) | 0% (0/5) | 20.4 | 1.79 / 2.4 | **0** / 0 | 5 |
| **Hygiene + Rethink (`PASSABLE` header, non-coercive)** | **100%** | **100% (5/5)** | **100% / 80%** | 40% (2/5) | **20% (1/5)** | **95.8** | **2.21 / 12.4** | **52** / 0 | 20 |

#### Key Findings
1. **GBNF Post-Hoc Direction Coercion Trap (`constrain_schema_actions=True`):** Pruning `exit_edge.dir` in GBNF *after* a free-text `reason` field silently broke Overworld navigation (`80% → 0%` L1!). At `(7,6)` (where `N` is blocked by a cliff), Gemma wrote `"Travel north toward the lake..."`, expecting to emit `"N"`; GBNF masked `"N"` and silently coerced `"dir"` to `"W"` on `5/5` seeds **without Gemma ever noticing `N` was blocked**. Keeping `dir` unconstrained in the grammar (default `constrain_schema_actions=False`) + surfacing `DOORS_HERE (PASSABLE: ...)` upfront restored `100% (5/5)` L1 entry while still cutting schema errors `81 → 52` (`-36%`), loops `31.6 → 12.4` (`-61%`), and revisit ratio `3.39 → 2.21` (`-35%`).
2. **Milestone Rethink worked cleanly with zero rails:** On both Triforce-claiming runs (`seed=00` and `seed=01`), Gemma immediately rewrote clean Phase-3 return plans (`"Phase 3: Triforce obtained. Returning to start (7,7) via south path."`); `seed=01` marched straight home from `(7,3) → (7,7)` in `413` decisions (`3,119` total dec / `207.0 s`, only `3` loops — `990` decisions faster than Entry 16's clear!). On `seed=00`, Gemma still wandered East to `(11,7)/(12,7)` while trying to go South from row 7 (`col=11 > 7`), showing a residual 2D coordinate-arithmetic limitation of `gemma4:26b` rather than forgetting the Triforce objective.
3. **Next:** Wire up a frontier **Gemini API `ChatTransport`** (`GEMINI_API_KEY`) behind the exact same `Cortex` interface to measure the raw-intelligence ceiling on identical unmodified prompts!

---

## Entry 18 — 2026-12-30: Frontier API `Cortex v2` (`gemini-helium`) — **5 / 5 (100.0%)** Unbroken Power-On Goal 1 Clears (`0` Errors, `0` Deaths, `100%` Return-to-Start!)

### 1. `GeminiClient` Integration (`eab71c5`, Zero External Dependencies)

- Implemented stdlib `GeminiClient` (`ChatTransport`) in `src/loz_agent/llm_cortex.py` calling `generateContent` with `x-goog-api-key` loaded from `GEMINI_API_KEY` (env or git-ignored `.env`, never printed/logged), `responseJsonSchema`, inline PNG vision (`--cortex-vision=true`), `thinkingConfig` (`MINIMAL` routine / `HIGH` + `includeThoughts` on Milestone Rethink), and exponential-backoff retry on transient `429`/`5xx` responses (`57 / 57` tests passing).
- **Stage-A Offline Sanity Check (`gemini-helium`, `guided`, `--rethink-on-milestone=true --cortex-vision=true`):**
  - **`10 / 10 (100.0%)`** in `26 s` (`0` retries, `0` schema errors, `0` HTTP errors, `0` fallbacks, `4` PNGs, `2.20 s` p50).
- **Raw NES Pixel Perception Check (`0_37e_0` Level 1 Island — misread by `gemma4:26b` in Entry 16):**
  - `gemini-helium` accurately identified the sandy clearing, brown rock walls, blue water, four dead trees, central hollowed-out tree entrance, and that *only* the right edge is passable through the narrow opening (`4.6 s`, `1,149` prompt tokens).

### 2. Live Power-On Goal 1 Showdown (`seeds 0..4`, `guided` + `structured` + `--rethink-on-milestone=true`, `stage1b_multi_intent_v1_zobs_v1.pt` on CPU)

| Arm (`seeds 0..4`, identical Cerebellum & prompts) | Sword | Entered L1 | Map / Boom | Boss / Triforce | **Full Goal 1 (Return)** | Med Dec (L1 / Tri / Ret) | Mean Calls | Revisit / Loops | Mean Dmg (½♥) | Err / FB | p50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `AlgorithmicCortex` (`hint=(7,3)`) | 100% | 100% | 80% / 80% | 80% / 40% | 40% (2/5) | 485 / 2180 / — | 59.4 | 1.51 / 6.0 | — | — | — |
| `gemma4:26b` (Entry 17, Hygiene + Rethink) | 100% | 100% | 100% / 80% | 40% / 40% | 20% (1/5) | 441 / 2762 / 3119 | 95.8 | 2.21 / 12.4 | 7.8 | 52 / 0 | 413 ms |
| **`gemini-helium` (Text-Only, Hygiene + Rethink)** | **100%** | **100% (5/5)** | **100% / 100%** | **100% / 100% (5/5)** | **100% (5/5)** | **409 / 2761 / 2992** | **90.2** | **1.68 / 4.6** | **5.4** | **0 / 0** | **1,624 ms** |
| **`gemini-helium` (`--cortex-vision=true`, `on_enter`)** | **100%** | 80% (4/5) | 80% / 40% | 60% / 40% (2/5) | 40% (2/5) | 417 / 2803 / 3066 | 79.2 | 1.81 / 5.0 | 7.0 | **0 / 0** | 1,950 ms |

### 3. Key Scientific Takeaways

1. **Raw intelligence completely resolved phase reconstruction, coordinate arithmetic, and schema adherence (zero rails!):**
   - Across **847 live API calls** (`451` text + `396` vision / `196` PNGs), `gemini-helium` had **`0` retries, `0` schema errors, `0` HTTP errors, and `0` fallbacks**!
   - On the Text-Only arm, **`gemini-helium` cleared 5 / 5 (100.0%) unbroken Goal 1 runs with `0` deaths and `0` timeouts** (beating even `AlgorithmicCortex`'s `40%` and `6.0` loops on the same 5 CPU seeds with `4.6` loops and `1.68` revisit ratio!), marching home from the Triforce warp `(7,3) → (7,7)` in a median of just **`231` decisions (`15.4 s`)** (`100%` Triforce → Return conversion across **both** arms: `5/5` text + `2/2` vision = **`7/7`!**).
   - On `seed=01` (Text-Only), `gemini-helium` was even grabbed by a Wallmaster (`warped_to_entrance` Milestone Rethink at `d=2313`), explicitly acknowledged the hazard-room setback in `notes`, rerouted cleanly, beat Aquamentus, and returned home taking only `3` half-hearts total; `seed=04` cleared the entire run taking only **`2` half-hearts (`1` full heart)**!
2. **Text-Only vs. `--cortex-vision=true` on `guided` Goal 1:**
   - Adding raw NES screenshots did **not** improve performance on `guided` Goal 1 (`40%` vs `100%` clears, `+326 ms` p50 latency): two Vision deaths (`seed=00` at `(4,4)` 3-Goriyas, `seed=01` at Aquamentus) were routine Layer-1 combat losses, while `seed=02` turned West at `(7,6)` and chased the unrelated western river bridge (`bridge_EW` at `(5,6)` → 17 Overworld screens).
   - **Implication:** With fair `Hippocampus` geometry landmarks + `WORLD_MAP`, text-only `gemini-helium` is already at ceiling on `guided` Goal 1 (`5/5 = 100%`). Vision is likely much more informative when testing **`vague` / unguided exploration** or screens with visual-only cues (Old Man cave text, shops, visually distinct biomes) rather than duplicating already-clean structured exits/landmarks.
3. **Verified Showcase Replay (`recordings/`):**
   - `recordings/goal1_cortex_v2_gemini_helium_verified.json` (`Text-Only seed=04`, `2,934` dec / `194.5 s`, `82` API calls, **only `2` half-hearts damage total**, `4` loops, `0` errors, `verify: ok = True`, playable with NES APU audio + full Cortex/Hippocampus stream via `loz-harness view recordings/`).

---

## Entry 19 — 2026-12-31: Bracketing the Cortex Intelligence Threshold — Local `qwen4:35b-a3b` vs. Cloud `deepseek-flash` (V4.1 Flash)

### 1. Infrastructure & Stage-A Sanity Checks (`c4f1187`, `58 / 58` Tests Passing)

- Added zero-dependency `OpenAICompatClient` (`ChatTransport`, `backend="deepseek"` / `"openai"`, `Authorization: Bearer` from `DEEPSEEK_API_KEY` in env/`.env`, `response_format={"type": "json_object"}`, DeepSeek `thinking` toggle + `reasoning_content` extraction, transient `429`/`5xx` backoff, strict `supports_vision=false` guard) and registered both `deepseek-flash` (`DeepSeek-V4.1-Flash`, text-only) and `qwen4-35b-a3b` (`qwen4:35b-a3b`, `56.4B` total / `3B` active `36 GB` Q4_K_M local Ollama MoE) in `configs/cortex_models.yaml`.
- **Stage-A Offline (`guided` + `--rethink-on-milestone=true`, text-only):**
  - `qwen4:35b-a3b`: **`10 / 10 (100.0%)`** (`31 s` total, `0` err/fb, `1,114 ms` p50; Rethink `2.1–6.2 s`).
  - `deepseek-flash`: **`10 / 10 (100.0%)`** (`11 s` total, `0` err/fb, **`662 ms` p50**; Rethink `1.19–3.46 s`).

### 2. Live 4-Model Capability Bracket (`seeds 0..4`, Text-Only, `guided` + `structured` + `--rethink-on-milestone=true`, Identical CPU `Cerebellum`)

| Model (Backend / Routine Thinking) | Entered L1 | Map / Boom | Boss / Triforce | **Full Goal 1 (Return)** | L1→Tri→Ret | Med Dec (L1 / Tri / Ret) | Mean Calls | Tok/Call | Revisit / Loops | Err / FB | p50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma4:26b` (Ollama 26B-A4B Q4, `think=off`) | **100% (5/5)** | **100%** / 80% | 40% (2/5) | 20% (1/5) | 2/5 → 1/2 | 441 / 2762 / 3119 | 95.8 | 63 | 2.21 / 12.4 | 52 / 0 | **413 ms** |
| `deepseek-flash` (DeepSeek V4.1 Flash, `think=off`) | 40% (2/5) | 40% / 20% | 20% (1/5) | 0% (0/5) | 1/2 → 0/1* | 873 / 3697 / — | **48.2** | 36 | **1.48** / 5.4 | 13 / 1 | 634 ms |
| `qwen4:35b-a3b` (Ollama 56B-A3B Q4, `think=off`) | 40% (2/5) | 40% / 40% | 40% (2/5) | 40% (2/5) | **2/2 → 2/2** | 623 / **2561 / 2819** | 70.2 | 82 | 2.30 / 6.0 | 35 / 5 | 1,776 ms |
| `qwen4:35b-a3b` (Ollama 56B-A3B Q4, **`think=low`**) | 60% (3/5) | 60% / 40% | 0% (0/5)† | 0% (0/5)† | 0/3 | **410** / — / — | 60.4 | 243 | 1.95 / **4.2** | 45 / 2 | 2,254 ms |
| **`deepseek-flash`** (V4.1 Flash, **`think=low`** / `high`) | **80% (4/5)** | **80% / 80%** | **80% (4/5)** | **80% (4/5)** | **4/4 → 4/4** | 455 / **2591 / 2885** | 77.8 | 470 | 1.73 / 5.0 | 59 / 2 | 985 ms |
| **`gemini-helium`** (Gemini API, `MINIMAL` / `HIGH`) | **100% (5/5)** | **100% / 100%** | **100% (5/5)** | **100% (5/5)** | **5/5 → 5/5** | **409** / 2761 / 2992 | 90.2 | 116 | 1.68 / 4.6 | **0 / 0** | 1,624 ms |

*\*`deepseek-flash` (`think=off`) `seed=01` navigated cleanly from `(7,3)` to `(8,7)` (1 screen from `(7,7)`), then fled East to `(11,7)` after a single `STALLED` on `EXIT:W`.*
*†`qwen4:35b-a3b` (`think=low`) improved every orientation metric (`Entered L1 40%→60%` at `410` dec, `revisit 2.30→1.95`, `loops 6.0→4.2` — lowest of all 6 arms, `fb 5→2`) and explicitly reasoned over `warped_to_entrance=3x` memory on `seed=01`, but lost all 3 dungeon runs to combat/Wallmaster variance (`seed=00` death in `(3,3)`, `seed=01` 3× Wallmaster grabs in `(5,4)` → `time_limit`, `seed=04` Wallmaster grab at `1/6` HP).*

### 3. Key Findings — Closing In on the Sweet Spot

1. **Hypothesis CONFIRMED — Lightweight Per-Step Thinking (`think=off → think=low`) Flipped `deepseek-flash` From `0 / 5` to `4 / 5 (80.0%)` With `0` Deaths!**
   - Changing **only** routine-turn reasoning (`--think=true --thinking-level low`, keeping `rethink_thinking_level="high"`, commit `08dbd6a`) vaulted `deepseek-flash` from **`0% → 80% (4/5)` full unbroken Goal 1 clears**, **`0` deaths**, **`4/4 (100%)` L1 → Boss → Triforce → Return Home**, **`985 ms` p50**, and **faster median clears (`2,885` dec) and fewer calls (`77.8`) than `gemini-helium` (`2,992` dec, `90.2` calls)**!
   - `seed=00` set a **new all-time fastest full LLM Goal 1 clear: `2,601` dec (`172.4 s`, `66` calls, `4` loops)** (verified replay saved to `recordings/goal1_cortex_v2_deepseek_flash_verified.json`).
   - **Its single miss (`seed=02`, `time_limit`, `dmg=1`) was the EXACT same `(6,6)` shop-cave `EXIT:S` trap** that caught `qwen4:35b-a3b` on `seed=00`: entering `(6,6)` shop cave and issuing `COMBAT` on `room_entered` (where 2 brief cave flames/objects appeared before shop items spawned) caused `Cerebellum` to stall exiting South from `(6,6)`'s shop cave.
2. **Clear local step-up from `gemma4:26b` → `qwen4:35b-a3b` on dungeon & return-home orientation:**
   - Even with `think=off`, full Goal 1 clears doubled (`20% → 40%`), backtrack loops dropped in half (`12.4 → 6.0`), schema errors fell (`52 → 35`), and **both times `qwen4:35b-a3b` entered Level 1 (`2/2 = 100%`), it cleared the dungeon, beat Aquamentus, claimed the Triforce, and returned cleanly to `(7,7)`** (`seed=01` `2,712` dec / `179.8 s`, saved to `recordings/goal1_cortex_v2_qwen4_35b_verified.json`).
   - All 3 `qwen4:35b-a3b` failures were Overworld-only: `seed=02`/`04` turned West at `(7,6)` and chased the decoy western river bridge (`bridge_EW` at `(5,6)`), while `seed=00` hit the same `(6,6)` shop-cave `EXIT:S` stall.
3. **Why `deepseek-flash` (`think=off`) failed vs. `think=low`:**
   - With `thinking: disabled` (`36` tok/call), `deepseek-flash` exhibited unidirectional tunnel-vision momentum (`seed=00`/`02` marched straight West `(7,6)→(2,6)`, `seed=04` marched straight East `(8,5)→(12,5)`, `seed=01` panicked East from `(8,7)` on 1 stall). Enabling `low` per-turn thinking completely eradicated unidirectional momentum and panic retreats!
