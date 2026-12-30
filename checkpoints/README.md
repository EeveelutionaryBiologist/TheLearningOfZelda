# Milestone Model Checkpoints

Tracked **weights-only** dumps of relevant training milestones (`runs/` stays git-ignored).

## Policy

- Commit a weights-only `.pt` file here whenever a relevant milestone is reached (e.g., Goal 0 combat mastery,
  Stage 1a multi-intent navigation, Goal 1 unbroken clears) so trained policies travel cleanly across machines for
  evaluation, replay viewing, and historical comparison.
- **Keep files compact (~3.2 MB at ~804k params):** strip `optimizer_state` from the training checkpoint while keeping
  `format`, `model_state`, `model_cfg`, `ppo_cfg`, `reward_cfg`, `update`, `global_decisions`, `env_describe`, and
  `extra`. `load_checkpoint_policy()` and `loz-train --init-weights ...` load these directly.
- **Naming:** `<milestone>_zobs_v<N>.pt` (e.g. `stage1a_multi_intent_v1_zobs_v1.pt`), paired with a corresponding entry
  in [`docs/LAB_NOTEBOOK.md`](../docs/LAB_NOTEBOOK.md).

### Quick export snippet (from a full `runs/train/.../checkpoints/best.pt`)

```python
import torch

ckpt = torch.load("runs/train/<run>/checkpoints/best.pt", map_location="cpu", weights_only=False)
ckpt.pop("optimizer_state", None)
torch.save(ckpt, "checkpoints/<milestone>_zobs_v1.pt")
```

## Archived Milestones

| Checkpoint | Source Run | Summary Metrics |
| :--- | :--- | :--- |
| `stage1a_multi_intent_v1_zobs_v1.pt` | `runs/train/stage1a_multi_intent_v1` (`u0419`, 5.95M dec) | `nav_l1` **95.5%** (`0.0%` wrong exits, `82.2%` hitless), `l1_combat` **97.0%** (`100%` Aq Bow & Melee), `goal0` **85.5%** (`B3=77.4%`, `B4=82.2%`); **5/10** unbroken power-on Goal 1 on-rails clears (Entry 12) |
| `l2_l3_combat_v1_zobs_v1.pt` | `runs/train/l2_l3_mastery_v1` (`u0838`, 11.92M dec) | `l2_l3_combat` **95.5%** (`63.0%` hitless, `0.97` ½♥; **100%** Dodongo/Moldorm/5-Goriya/Rope/Zol-Keese-Trap-Bubble, **95.5%** Darknuts incl. **90%** 8-Darknuts, **75.9%** Manhandla [`93%` Bomb / `81.2%` Sword]), `goal0` **87.8%** (`B3=95%`, `B4=93%`), `l1_combat` **93.8%**, `nav_l1` **95.5%** (`0.0%` wrong exits) (Entry 13) |
| `stage1b_multi_intent_v1_zobs_v1.pt` | `runs/train/stage1b_push_bomb_v2` (`u0154`, 2.18M dec polish from `v1`) | **Current default Cerebellum:** `push_bomb` **99.2%** (**80/80 = 100%** 4-quadrant × 4-direction push on `1:0x42`), `l2_l3_combat` **96.8%** (Manhandla `88%`, Darknuts `96%`), `nav_l1` **96.2%**, `l1_combat` **94.5%**, `goal0` **89.8%** (`B4=95.8%`); **9/10** autonomous Goal 1 clears with `AlgorithmicCortex`, first full LLM Goal 1 clear with `OllamaCortex` (`gemma4:26b`) (Entries 15–16) |
