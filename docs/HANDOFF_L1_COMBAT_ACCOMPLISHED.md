# Agent Handoff — Level 1 Combat Prerequisites & Low-Damage Mastery Session

**Project:** `TheLearningOfZelda` (two-layer `Cerebellum` / `Cortex` / `Hippocampus` architecture for *The Legend of Zelda* NES)
**Workspace:** `/mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda`
**Target Role:** Autonomous RL training & evaluation agent running an extended session (~1–2 hours of GPU time) focused on **clearing all combat prerequisites for a full Level 1 playthrough under realistic low-HP conditions**, while preserving generalist combat across Overworld + Levels 1–3.

> **Scope Boundary:** This session is strictly **Combat / Cerebellum** (`ControlNet` + `loz_harness` tasks/rewards). Do **not** build Cortex or Hippocampus yet — the Cortex layer will be designed and integrated *after* this combat milestone is locked in.

---

## 1. Current Baseline State (Verified 2026-12-27)65

Read [docs/LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) (Entries 1–8) for full experimental history.

- **Test suite:** `cd TheLearningOfZelda && uv run --offline pytest -v` → **36 / 36 passing** (`5.5 s`).
- **Emulator & throughput:** Zero-Rust-edit Python pool over compiled `triforce._native` (`USA Rev 0 / PRG0` ROM). End-to-end PPO throughput is **~4,150 dec/s** (`112` envs, `14` workers, RTX 4090 + Ryzen 9 7950X3D) → **6M decisions takes ~26 min**.
- **Model (`src/loz_agent/model.py`):** `ControlNet` (`804,396` params, `GRU-256` with reactive skip, `22×32` CoordConv `GridEncoder`, 4-pool `CrossAttnMaxPool` `EntityEncoder`, fair-masked `MultiDiscrete([5, 6])` + fair Critic `V(s)`, `hud_map` excluded).
- **Cortex-only inventory control (locked in Entry 8):**
  - `step_15hz` **never presses `START`** (`menu_frames == 0` always during Cerebellum steps).
  - `ZeldaSession.equip_item(item, via_menu=True)` is the Cortex/scenario helper (`"boomerang"`, `"bomb"`, `"bow"`/`"arrow"`, `"candle"`, `"recorder"`, `"food"`, `"potion"`, `"wand"`).
  - `Intent` carries `allow_b_item`, `allow_bombs` (independent of `IntentMode.BOMB_POINT`), and `equip_b_item`.
  - `compute_fair_action_masks` unmasks **only the currently equipped NES B-item (`$656`)** and only when authorized by `Intent`.
- **Best checkpoints currently on disk (`runs/train/`):**
  - **Generalist v3 (recommended warm-start):** `runs/train/goal0_adaptive_v3/checkpoints/best.pt` (`u0419`, 6.0M dec from scratch, **0 faults**, **0 menu frames**):
    - Stationary `goal0` eval (`seed=10000`, `n=400`): **63.2% overall win**, `28.2%` death, `1.2%` exit, `6.8%` no-damage, `+1.35` mean return.
    - Per-bucket: `B0=89%`, `B1=82%`, `B2=57%`, `B3(Darknuts)=47%`, `B4(Bosses/Spec)=50%`.
    - Relevant Level 1 & approach rooms at `v3 u0419`:
      - `blue_gel` (`1_43`): **100.0%** (`0.33` half-hearts dmg/ep)
      - `red_octorok` (`0_68`): **100.0%** (`0.33` dmg/ep)
      - `stalfos_3` (`1_63`, `1_33`): **88.9%** (`0.89` dmg/ep)
      - `stalfos_5` (`1_53`): **75.0%** (`1.25` dmg/ep)
      - `wallmaster` (`1_45`): **64.3%** (`0.07` dmg/ep)
      - `red_goriya_3` (`1_44`, `1_23`): **37.5%** (`37.5%` death, `25.0%` no-damage, `1.81` dmg/ep) ← **weak!**
      - **`aquamentus` (`1_35` — Level 1 Boss):** **0.0% win**, `0.0%` death, `91.7%` no-damage, **`0.00` dmg dealt** ← **critical blocker!**
  - **Isolated Darknut probe:** `runs/train/darknut3_probe_v1/checkpoints/best.pt` (`83.0%` pure-melee White Sword clear on `3_5b`/`3_5c`, 0 bombs).

### Key Qualitative Observations from Replay Review (User Feedback)
1. **Reckless trading / chip damage:** Compared to `v2`, `v3` is much more directed (only 3–9 sword whiffs per room, zero menu spam), **but Link still trades hits recklessly**. Taking `1.0–1.8` half-hearts per room will accumulate across a 6–8 room Level 1 clear and cause death. We must tighten damage discipline (lower `dmg_in_mean` and higher hitless-clear rate).
2. **Aquamentus (`1_35s_0`) zero-damage deadlock:** Across `v1`, `v2`, and `v3`, Link cleanly dodges Aquamentus's 3-way fireballs (`0.25` dmg/ep, `0%` death) but deals **`0.00` damage** and times out on `no_damage`. Needs a dedicated targeted breakthrough (including explicit **Bow + Arrows** episodes alongside Wood Sword melee and Bombs).
3. **Generalization has not plateaued:** `v3` was still climbing cleanly at 6M decisions (`ent = 0.93`, `kl = 0.0014`, `ev = +0.94`).

---

## 2. Non-Negotiable Constraints & Guardrails

1. **Hardware headroom (7950X3D 16C/32T, 96 GB RAM, RTX 4090 24 GB):**
   - Always keep **`workers <= 14`** (leave ≥ 1 full CPU core free).
   - Keep `vram_headroom_gb = 4.0` (default in `PPOConfig`).
2. **Sandbox command rule:** Always use `uv run --offline ...` inside `TheLearningOfZelda/` (never trigger online PyPI lookups).
3. **Strict Vision-parity fairness (§3.3):** Never leak hidden enemy HP, RNG, `room_id`, invisible Bubble sword-curse timers (`$4C`/`$52E`), intact bombable walls, submerged/burrowed/off-screen enemies, or analytical trajectory forecasts into `zobs_v1` / `ControlNet`. Privileged signals belong strictly in `PrivilegedTracker` / `Task.reward()`.
4. **Zero Rust edits to `triforce/`:** Keep the reference repo untouched.
5. **Cortex-only inventory control:** Never re-enable `START` submenu switching inside `step_15hz`. Use `Intent(..., equip_b_item=..., allow_b_item=..., allow_bombs=...)` or `session.equip_item(...)`.
6. **M30 Failure-Cost Symmetry (critical `triforce` lesson):**
   - Whenever you tune `damage_taken_penalty` or `death_penalty`, **always verify the inequality**:
     $$\text{total\_noncombat\_failure} \le \text{total\_death\_cost}$$
   - Specifically: `exited_room_penalty`, `timeout_penalty`, and `no_damage_penalty` must stay **at least as negative as fighting and dying** so the agent NEVER reverts to fleeing out the entrance door or passively dodging until `no_damage`.
   - **Pro tip:** Raising `clear_hp_bonus` (e.g. `2.0 → 4.0`, plus an optional explicit `hitless_bonus` like `+1.0` when `damage_taken == 0` on `room_clear`) rewards zero-chip-damage play **without** making combat riskier than passive stalling! Pair a *moderate* bump in `damage_taken_penalty` (e.g. `0.55 → 0.80`) with a matching bump in `exited_room_penalty` / `no_damage_penalty` / `timeout_penalty` if needed, and keep `test_m30_reward_ordering_prevents_door_flee_exploit` passing.
7. **M27 Disjoint Eval Seeds:** Never overlap eval seeds with training seeds or reuse overlapping seed offsets (`goal0` uses `seed=10000`; use `seed=20000` for any new `l1_combat` eval suite).

---

## 3. Verified Level 1 Combat Roster (Ground Truth)

All verified live in `triforce/triforce/states/` (note: `1_73s`, `1_22e/c`, `1_36w`, `0_47` have `0` killable enemies and are **not** combat rooms):

| Room State(s) | Enemy Roster | Post-Spawn HP | Role in Level 1 Playthrough |
| :--- | :--- | ---: | :--- |
| `0_67c/e/s` | 4 Red Octoroks (`0x07`) | 4.0 | Overworld approach to L1 |
| `0_57w` | 2 Red + 2 Blue Octoroks (`0x07/0x08`) | 4.0 | Overworld approach to L1 |
| `0_37c/e` | 1 Blue Octorok (`0x08`) | 1.0 | Level 1 island entrance |
| `1_63s` | 3 Stalfos (`0x2a`) | 6.0 | L1 early hall |
| `1_53s` | 5 Stalfos (`0x2a`) | 10.0 | L1 main hall (key / central hub) |
| `1_33s`, `1_33n` | 3 Stalfos (`0x2a`) | 6.0 | L1 Bow detour (crossed twice) |
| `1_43s`, `1_43n` | 5 Blue Gels (`0x15`) | 5.0 | L1 Gel room (map room) |
| `1_44w` | 3 Red Goriyas (`0x06`) | 9.0 | L1 Boomerang room (must clear!) |
| `1_23s`, `1_23w` | 3 Red Goriyas (`0x06`) | 9.0 | L1 Bow-detour key room (must clear!) |
| `1_45w` | 8 Wallmasters (`0x27`, `vis=0` until flushed) | 16.0 | L1 East wing hazard room |
| **`1_35s`** | **Aquamentus (`0x3d` + 3× `0x55` fireballs)** | **6.0** | **Level 1 Boss (must clear!)** |

**Verified Aquamentus (`1_35s_0`) weapons & damage:**
- **Wood Sword (`sword=1`):** `1` dmg/hit → **6 hits** to kill; hurtbox is on Aquamentus's upper-left head/horn around `(173..179, 128)`.
- **Bow + Wooden Arrows (`bow=1, arrows=1, rupees=20`, `equip_b_item="bow"`, `allow_b_item=True`):** `2` dmg/arrow → **3 hits** to kill (1 rupee/shot; verified `allow_weapon[WEAPON_ARROW_B] == True`!). Realistic in Level 1 because Link finds the Bow in `1_22` cellar before reaching `1_35` (assuming Cortex buys Arrows on Overworld).
- **Bombs (`bombs=4`, `equip_b_item="bomb"`, `allow_bombs=True`):** `4` dmg/bomb → **2 bombs** (or 1 bomb + 2 sword hits).

---

## 4. Target Exit Criteria (What "Done" Looks Like)

Evaluate the final checkpoint on a **stationary Level 1 Low-HP Suite** (`seed=20000`, `n=400`, Wood Sword `sword=1`, `3` heart containers = `6` half-hearts, realistic `2..5` half-hearts sub-full HP `[80%]` + `6/6` full HP `[20%]`, zero menu frames) **AND** on stationary `goal0` (`seed=10000`, `n=400`):

| Target Metric | Goal (Level 1 Low-HP Suite) | Notes |
| :--- | :---: | :--- |
| **Octoroks (`0_67`, `0_57`, `0_37`)** | **≥ 95% win**, `dmg_in ≤ 0.5` ½♥ | Clean approach without losing full-HP beams |
| **Blue Gels (`1_43`)** | **≥ 98% win**, `dmg_in ≤ 0.25` ½♥ | Essentially hitless |
| **Stalfos (`1_63`, `1_53`, `1_33`)** | **≥ 95% win**, `dmg_in ≤ 0.6` ½♥ | Low chip damage even on 5-Stalfos `1_53s` |
| **Red Goriyas (`1_44`, `1_23`)** | **≥ 85% win**, `dmg_in ≤ 1.0` ½♥ | Boomerang dodging + clean melee/boomerang punish |
| **Aquamentus (`1_35`, Bow+Arrows)** | **≥ 90% win**, `dmg_in ≤ 1.0` ½♥ | Clean ranged arrow sniping between fireballs |
| **Aquamentus (`1_35`, Wood Sword melee)** | **≥ 75% win**, `dmg_in ≤ 1.5` ½♥ | Fallback when Link has no arrows/bombs! |
| **Wallmasters (`1_45`)** | **≥ 70% win**, `dmg_in ≤ 0.5` ½♥ | Optional bonus room, clean edge-flush & dodge |
| **Menu frames & Faults** | **0 menu frames, 0 faults** | Verified across all recorded eval replays |
| **Generalist `goal0` retention (`seed=10000`)** | **≥ 65% overall** (`B3 ≥ 45%`, `B4 ≥ 55%`) | No catastrophic forgetting of Darknuts/Moldorm/etc. |

---

## 5. Step-by-Step Session Playbook

### Phase 0 — Quick Telemetry Polish (5 min)
1. Add `hitless_rate` (fraction of episodes with `success and damage_taken == 0`) and `whiffs_mean` (`sword_whiffs`) to `_summarize_episodes` in [src/loz_agent/ppo.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_agent/ppo.py) so chip-damage discipline is visible on every single eval.
2. Fix the single-archetype replay cap in `evaluate_policy` (`max_per_arch`: only cap per-archetype when the task has multiple archetypes, or dynamically allow overflow once `len(results)` nears completion so single-room probes still save all `eval_record` replays).
3. Add unit tests for any new tasks/metrics and run `uv run --offline pytest -v`.

### Phase 1 — Diagnose & Crack Aquamentus (`1_35s_0`) in Isolation (~15–20 min)
1. **30-second diagnostic first:** Run `v3/best.pt` on `1_35s_0` for 3 episodes (`Wood Sword`, `Bow+Arrows`, `Bombs`), save transcripts, and inspect Link's `(x, y)` trajectory and `actions` histogram. Understand *why* `v3` dealt `0.00` damage (e.g., hugging the West wall afraid of fireballs? Never shooting `ARROW_B` because `v3` never trained with Bow equipped? Missing Aquamentus's upper-left head hurtbox?).
2. **Build `stage0a_aquamentus_mixed` in `src/loz_harness/task.py`:**
   - Start state: `1_35s_0` (`1_35s_0`, `1_35s_1`, `1_35s_2`).
   - Realistic Level 1 HP: `3` or `4` heart containers, `75%` sub-full HP (`2..max-1` half-hearts), `25%` full HP.
   - Balanced Cortex-authorized weapon modes (clean single-item equips, zero START spam):
     - **40% Wood Sword pure melee** (`sword=1, bombs=0`, `allow_b_item=False, allow_bombs=False`)
     - **40% Bow + Wooden Arrows** (`sword=1, bow=1, arrows=1, rupees=20`, `equip_b_item="bow", allow_b_item=True, allow_bombs=False`)
     - **20% Bombs** (`sword=1, bombs=4`, `equip_b_item="bomb", allow_b_item=False, allow_bombs=True`)
   - Note on `rupees` / arrow waste: keep `rupees=20` so Link can learn arrow aiming freely (optional tiny `-0.02` arrow-whiff or let `step_penalty` + `hp_potential_scale` handle it first; check if Link spams arrows before adding any extra penalty).
3. **Run isolated warm-start probe (`aquamentus_probe_v1`):**
   - Warm-start from `runs/train/goal0_adaptive_v3/checkpoints/best.pt`, `1.5M–2.5M` decisions (~6–10 min), `max_decisions=450`, `no_damage_decisions=240`.
   - Evaluate separately by weapon mode (`melee` / `bow` / `bomb`)!
   - **If pure melee still stalls at 0% while Bow hits 90%+:** Test a quick 500k–1M pure-melee Aquamentus curriculum (e.g., higher starting HP `6/6` or `8/8` decaying to `3/6`, OR slightly higher `hp_potential_scale = 4.0`) to break the initial fireball-gap exploration barrier, then verify pure Wood Sword melee clears `1_35s_0` reliably.
   - Copy verified Bow & Melee Aquamentus winning replays to `recordings/` and log **Entry 9** in `docs/LAB_NOTEBOOK.md`.

### Phase 2 — Calibrate Damage-Preservation Rewards (Short Controlled A/B, ~20–30 min)
Goal: Reduce reckless chip damage (`dmg_in_mean`) without breaking M30 symmetry or collapsing aggression on Goriyas/Darknuts/Aquamentus!
1. Create a clean **`l1_combat` task** in `src/loz_harness/task.py` (all 11 verified Level 1 + Overworld approach rooms from §3, realistic `3–4` container low-HP Wood Sword loadouts, Cortex-gated B-items including **Bow+Arrows on `1_35s`** and Boomerang/Bombs across L1 rooms, supporting `--adaptive` `ProbabilisticSelector`).
2. Design a **`RewardConfig` v3 (Damage-Disciplined)** ablation vs. `v2` defaults on a fast `2M–3M` decision run (~10 min) warm-started from `v3/best.pt` (or `aquamentus_probe_v1/best.pt`):
   - **Candidate v3 reward tweaks (keep M30 airtight!):**
     - Raise `damage_taken_penalty`: `0.55 → 0.85` per half-heart (makes every careless 1-heart contact hit hurt `-1.70` instead of `-1.10`).
     - Raise `clear_hp_bonus`: `2.0 → 3.5` (and consider `hitless_bonus = 1.0` on `room_clear` with `0` damage taken!) — **strongly rewards dodging cleanly without incentivizing passive stalling**.
     - Keep M30 symmetry tight: raise `exited_room_penalty: 6.5 → 8.0`, `timeout_penalty: 5.5 → 7.0`, `no_damage_penalty: 5.5 → 7.0` (with `death_penalty = 4.5`, losing 4 half-hearts to death = `-4.5 - 3.4 = -7.9`, so fleeing/stalling stays strictly worse than fighting!).
     - Keep `hp_potential_scale = 3.0`, `sword_whiff_penalty = 0.025`.
   - Compare **both** `win_rate`, **`dmg_in_mean`**, and **`hitless_rate`** on `l1_combat` (`seed=20000`)! Watch out for over-penalizing damage causing `no_damage` stalls to creep back up — if `no_damage_rate > 5%`, dial `damage_taken_penalty` back slightly (e.g. `0.70–0.75`) and lean more on `clear_hp_bonus` / `hitless_bonus`.
3. Log the reward calibration findings in `docs/LAB_NOTEBOOK.md` (**Entry 10**).

### Phase 3 — Long Training Run: Level 1 Combat Mastery + Generalist Retention (~45–75 min)
1. **Build `goal0_l1_focus` training task** (or train with explicit curriculum/mixture):
   - **~65% weight** on the Level 1 + Overworld approach rooms (`0_67`, `0_57`, `0_37`, `1_63`, `1_53`, `1_33`, `1_43`, `1_44`, `1_23`, `1_45`, `1_35` — with realistic Level 1 `3–4` heart container low-HP Wood Sword + Cortex-authorized Bow/Boomerang/Bombs).
   - **~35% weight** on the broader Level 2/3 & Overworld `GOAL0_BUCKETS` (`Ropes`, `Zols`, `Keese+Traps`, `Bubbles`, `Tektites`, `Leevers`, `Moblins`, `Red Darknuts`, `Moldorm`, `Manhandla`) so we **keep scaling generalist combat** instead of overfitting solely to Level 1!
   - Enable **`--adaptive`** (`ProbabilisticSelector`) so whichever rooms still take damage or fail (e.g., `1_35` Aquamentus, `1_44`/`1_23` Red Goriyas, `1_53` 5-Stalfos, `3_5b` Darknuts) automatically receive focused training!
2. **Run a long session (`10M–15M` decisions, ~40–60 min at ~4.1k dec/s):**
   - Warm-start from the best checkpoint of Phase 1/2 (using `--init-weights` with fresh Adam + gentle cosine/linear LR schedule e.g. `lr=2.5e-4 → 2e-5`, `ent_coef=0.012 → 0.003`).
   - Run **dual stationary evaluations** every 50–80 updates (wire `--eval-tasks l1_combat goal0` in `loz-train` CLI if not yet exposed!):
     - `l1_combat` (`seed=20000`, `n=200` periodic / `n=400` final, **realistic low-HP Level 1 conditions**)
     - `goal0` (`seed=10000`, `n=200` periodic / `n=400` final, **generalist retention check**)
   - Monitor training logs periodically; if `l1_combat` hits a specific room bottleneck (e.g., `red_goriya_3` or `aquamentus` melee lagging while everything else is >95%), diagnose from recorded replays and iterate!
3. **Final Verification & Handoff Deliverables:**
   - Run a clean final `n=400` evaluation on **both** `l1_combat` (realistic low HP, reporting per-room AND per-Aquamentus-weapon-mode win / `dmg_in_mean` / `hitless_rate`) and `goal0`.
   - Copy verified (`verify(t)["ok"] == True`, `menu_frames == 0`) showcase replays into `recordings/`:
     - `l1_mastery_aquamentus_bow_win.json`
     - `l1_mastery_aquamentus_melee_win.json`
     - `l1_mastery_goriya3_lowdmg_win.json`
     - `l1_mastery_stalfos5_lowdmg_win.json`
     - `l1_mastery_darknut3_retention_win.json`
   - Export a clean milestone weights-only checkpoint if desired (or clearly record the exact `runs/train/<run>/checkpoints/best.pt` path).
   - Update [docs/LAB_NOTEBOOK.md](LAB_NOTEBOOK.md) with complete quantitative tables, per-room `dmg_in_mean` / `hitless_rate`, and observed behavioral changes so the user can inspect replays and move straight into **Cortex + Hippocampus integration for the unbroken Goal 1 Level 1 clear**.

---

## 6. Quick Reference Commands

```bash
cd /mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda

# Run full unit + live emulator test suite (36 tests, ~5.5s)
uv run --offline pytest -v

# Example warm-started training run
uv run --offline loz-train \
  --task stage0a_aquamentus \
  --run-name aquamentus_probe_v1 \
  --init-weights runs/train/goal0_adaptive_v3/checkpoints/best.pt \
  --total-decisions 2000000 \
  --num-envs 112 --workers 14 \
  --lr 2e-4 --lr-end 3e-5 \
  --ent-coef 0.015 --ent-coef-end 0.004 \
  --eval-every 20 --save-every 20 \
  --eval-episodes 100 --eval-final-episodes 200 \
  --eval-record 10 --no-progress

# Verify any recorded replay transcript deterministically
uv run --offline loz-harness replay recordings/<file>.json

# Launch browser replay viewer (with live 44.1 kHz NES APU audio)
uv run --offline loz-harness view recordings/
```

### Key Source Files
- **Harness & tasks:** [src/loz_harness/task.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_harness/task.py), [src/loz_harness/scenario.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_harness/scenario.py), [src/loz_harness/intent.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_harness/intent.py), [src/loz_harness/obs.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_harness/obs.py), [src/loz_harness/stepper.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_harness/stepper.py), [src/loz_harness/vec_env.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_harness/vec_env.py)
- **Model & PPO:** [src/loz_agent/model.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_agent/model.py), [src/loz_agent/ppo.py](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/src/loz_agent/ppo.py)
- **Diary & Design Spec:** [docs/LAB_NOTEBOOK.md](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/TheLearningOfZelda/docs/LAB_NOTEBOOK.md), [../zelda1_brainstorm_and_harness.md](file:///mnt/1c2a9911-fbb9-4ecd-b022-3ab2b4f1021b/Research/Development/Projects/BindingOfTheAgent/zelda1_brainstorm_and_harness.md)
