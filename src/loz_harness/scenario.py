"""Scenarios and Goal 0 Level 1-3 archetype bucket catalog for loz_harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._native_loader import find_states_dir
from .intent import Intent


@dataclass(frozen=True)
class Scenario:
    """One episode specification passed to ``ZeldaSession.reset``."""

    name: str
    state: str | None = None
    power_on: bool = False
    boot_delay: int = 0
    randomize_rng: bool = True
    health_half: int | None = None
    max_containers: int | None = None
    ram_overrides: dict[str, int] = field(default_factory=dict)
    max_decisions: int = 900  # 60 seconds @ 15 Hz
    no_damage_decisions: int = 0  # optional triforce-style bootstrap truncation (0 = disabled)
    end_on: tuple[str, ...] = ("death", "room_clear", "exited_room")
    initial_intent: Intent = field(default_factory=Intent.combat)
    archetype: str = "custom"
    primary_enemy: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "power_on": self.power_on,
            "boot_delay": self.boot_delay,
            "randomize_rng": self.randomize_rng,
            "health_half": self.health_half,
            "max_containers": self.max_containers,
            "ram_overrides": dict(self.ram_overrides),
            "max_decisions": self.max_decisions,
            "no_damage_decisions": self.no_damage_decisions,
            "end_on": list(self.end_on),
            "initial_intent": self.initial_intent.to_dict(),
            "archetype": self.archetype,
            "primary_enemy": self.primary_enemy,
        }


# ---------------------------------------------------------------------------
# Goal 0 Overworld + Level 1-3 Combat Buckets (zelda1_brainstorm_and_harness.md §4.2)
# Maps bucket -> list of (state_prefix, primary_enemy_label)
# ---------------------------------------------------------------------------
GOAL0_BUCKETS: dict[str, tuple[float, tuple[tuple[str, str], ...]]] = {
    "B0_flyers_swarmers_splitters": (
        0.18,
        (
            ("3_5a", "blue_keese_trap"),
            ("3_49", "keese_zol_bubble"),
            ("1_43", "blue_gel"),
            ("3_7b", "zol_6"),
            ("3_6b", "zol_5"),
            ("3_4c", "zol_trap"),
            ("0_76", "red_tektite"),
            ("0_2c", "red_tektite"),
        ),
    ),
    "B1_walkers_chargers": (
        0.18,
        (
            ("1_63", "stalfos_3"),
            ("1_53", "stalfos_5"),
            ("1_33", "stalfos_3"),
            ("2_7e", "rope_5"),
            ("2_6e", "rope_3"),
            ("2_4e", "rope_5"),
            ("2_2e", "rope_8"),
            ("0_48", "red_leever"),
        ),
    ),
    "B2_shooters_shielding": (
        0.24,
        (
            ("1_44", "red_goriya_3"),
            ("1_23", "red_goriya_3"),
            ("2_5e", "red_goriya_5"),
            ("2_1e", "red_goriya_5"),
            ("0_68", "red_octorok"),
            ("0_58", "mixed_octorok"),
            ("0_38", "octorok_zora"),
            ("0_5c", "red_moblin"),
            ("0_52", "mixed_moblin"),
        ),
    ),
    "B3_red_darknut_bubble": (
        0.24,
        (
            ("3_5b", "red_darknut_3"),
            ("3_5c", "red_darknut_3"),
            ("3_59", "red_darknut_5"),
            ("3_69", "red_darknut_8"),
        ),
    ),
    "B4_bosses_special": (
        0.16,
        (
            ("1_35", "aquamentus"),
            ("2_3e", "moldorm"),
            ("3_4d", "manhandla"),
            ("1_45", "wallmaster"),
        ),
    ),
}


# ---------------------------------------------------------------------------
# Verified Level 1 Combat Roster (HANDOFF_L1_COMBAT.md §3-§4)
# ---------------------------------------------------------------------------
L1_COMBAT_BUCKETS: dict[str, tuple[float, tuple[tuple[str, str], ...]]] = {
    "L1_octorok": (
        0.15,
        (
            ("0_67", "octorok_red4"),
            ("0_57", "octorok_mix4"),
            ("0_37", "octorok_blue1"),
        ),
    ),
    "L1_gel": (
        0.08,
        (
            ("1_43", "blue_gel"),
        ),
    ),
    "L1_stalfos": (
        0.21,
        (
            ("1_63", "stalfos_3"),
            ("1_53", "stalfos_5"),
            ("1_33", "stalfos_3"),
        ),
    ),
    "L1_goriya": (
        0.20,
        (
            ("1_44", "red_goriya_3"),
            ("1_23", "red_goriya_3"),
        ),
    ),
    "L1_aquamentus_bow": (
        0.12,
        (
            ("1_35", "aquamentus_bow"),
        ),
    ),
    "L1_aquamentus_melee": (
        0.12,
        (
            ("1_35", "aquamentus_melee"),
        ),
    ),
    "L1_wallmaster": (
        0.12,
        (
            ("1_45", "wallmaster"),
        ),
    ),
}


def sample_l1_combat_loadout(
    rng: np.random.Generator,
    *,
    archetype: str,
    state_name: str,
    allow_4_containers: bool = False,
) -> tuple[int, int, dict[str, int], Intent]:
    """Sample realistic Level 1 low-HP Wood Sword loadout + Cortex weapon Intent.

    - Stationary eval (`allow_4_containers=False`): strictly 3 containers (6 half-hearts),
      80% sub-full HP (`2..5` half-hearts) + 20% full HP (`6/6`).
    - Training (`allow_4_containers=True`): 75% 3 containers / 25% 4 containers, 80% sub-full.
    - Cortex-gated B-items (zero START-menu swaps):
      * `L1_aquamentus_bow`: Bow + Wooden Arrows (`rupees=20`)
      * `L1_aquamentus_melee`: pure Wood Sword melee
      * Overworld approach (`0_*`): pure Wood Sword
      * `1_44` (Boomerang room): 75% pure Wood Sword / 25% Bombs
      * Other L1 dungeon rooms: 60% pure Wood Sword / 25% Boomerang / 15% Bombs
    """
    max_containers = 4 if (allow_4_containers and rng.random() < 0.25) else 3
    max_half = 2 * max_containers
    if rng.random() < 0.20:
        health_half = max_half
    else:
        health_half = int(rng.integers(2, max_half))

    overrides: dict[str, int] = {
        "sword": 1,
        "magic_boomerang": 0,
        "bomb_max": 8,
    }
    if archetype == "L1_aquamentus_bow":
        overrides.update({"bow": 1, "arrows": 1, "rupees": 20, "bombs": 0, "regular_boomerang": 0})
        intent = Intent.combat(allow_b_item=True, allow_bombs=False, equip_b_item="bow")
    elif archetype == "L1_aquamentus_melee":
        overrides.update({"bow": 0, "arrows": 0, "bombs": 0, "regular_boomerang": 0})
        intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
    elif state_name.startswith("0_"):
        overrides.update({"bombs": 0, "regular_boomerang": 0})
        intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
    elif state_name.startswith("1_44"):
        if rng.random() < 0.75:
            overrides.update({"bombs": 0, "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
        else:
            overrides.update({"bombs": int(rng.integers(2, 5)), "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")
    else:
        uw = float(rng.random())
        if uw < 0.60:
            overrides.update({"bombs": 0, "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
        elif uw < 0.85:
            overrides.update({"bombs": 0, "regular_boomerang": 1})
            intent = Intent.combat(allow_b_item=True, allow_bombs=False, equip_b_item="boomerang")
        else:
            overrides.update({"bombs": int(rng.integers(2, 5)), "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")

    return health_half, max_containers, overrides, intent




def discover_states_for_prefix(prefix: str, states_dir: Path | None = None) -> list[str]:
    """Return sorted ``.state`` stem names matching ``<prefix>*`` (excluding cave states unless asked)."""
    sdir = states_dir if states_dir is not None else find_states_dir()
    matches = sorted(p.stem for p in sdir.glob(f"{prefix}*.state"))
    if "cave" not in prefix:
        matches = [m for m in matches if "cave" not in m]
    return matches


def sample_goal0_loadout(
    rng: np.random.Generator,
    *,
    force_sword: int | None = None,
    state_name: str | None = None,
) -> tuple[int, int, dict[str, int], Intent]:
    """Sample progression-appropriate, 75% beam-deprived Goal 0 loadout + Cortex weapon Intent.

    - Overworld / Level 1: Wood Sword (tier 1), 3-4 containers.
    - Level 2: 50% Wood / 50% White Sword, 4-5 containers.
    - Level 3: White Sword (tier 2), 5-6 containers (matches native Dungeon 3 progression).
    - Always 75% sub-full HP (pure melee + critical survival) / 25% full HP (Sword Beams).
    - Clean Cortex weapon authorization (zero START-menu swaps):
      50% pure sword, 25% Boomerang equipped & allowed, 25% Combat Bombs equipped & allowed.
    """
    level = 1
    if state_name and len(state_name) >= 2 and state_name[0].isdigit() and state_name[1] == "_":
        level = int(state_name[0])

    if force_sword is not None:
        sword_tier = int(force_sword)
        max_containers = 3 if rng.random() < 0.75 else 4
    elif level >= 3:
        sword_tier = 2
        max_containers = 5 if rng.random() < 0.50 else 6
    elif level == 2:
        sword_tier = 1 if rng.random() < 0.50 else 2
        max_containers = 4 if rng.random() < 0.50 else 5
    else:
        sword_tier = 1
        max_containers = 3 if rng.random() < 0.75 else 4

    max_half = 2 * max_containers
    u = rng.random()
    if u < 0.25:
        health_half = max_half  # Full HP -> Sword Beams active
    elif u < 0.75:
        lo = min(4 if level >= 3 else 3, max_half - 1)
        health_half = int(rng.integers(lo, max_half))  # Pure 16px melee
    else:
        hi = min(4 if level >= 3 else 3, max_half)
        lo = 2 if level >= 3 else 1
        health_half = int(rng.integers(lo, max(lo + 1, hi)))  # Critical survival

    # Clean Cortex-controlled B-item loadout & authorization (no mixed-item menu spam)
    uw = rng.random()
    overrides: dict[str, int] = {
        "sword": sword_tier,
        "magic_boomerang": 0,
        "bomb_max": 8,
    }
    if uw < 0.50:
        overrides["regular_boomerang"] = 0
        overrides["bombs"] = 0
        intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
    elif uw < 0.75:
        overrides["regular_boomerang"] = 1
        overrides["bombs"] = 0
        intent = Intent.combat(allow_b_item=True, allow_bombs=False, equip_b_item="boomerang")
    else:
        overrides["regular_boomerang"] = 0
        overrides["bombs"] = int(rng.integers(2, 7))
        intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")

    return health_half, max_containers, overrides, intent


# ---------------------------------------------------------------------------
# Verified Level 2 & Level 3 Combat Roster (18 combat rooms across 7 archetypes)
# ---------------------------------------------------------------------------
L2_L3_COMBAT_BUCKETS: dict[str, tuple[float, tuple[tuple[str, str], ...]]] = {
    "L2_rope": (
        0.10,
        (
            ("2_6e", "rope_3"),
            ("2_7e", "rope_5"),
            ("2_4e", "rope_5"),
            ("2_2e", "rope_8"),
        ),
    ),
    "L2_goriya5": (
        0.12,
        (
            ("2_5e", "red_goriya_5"),
            ("2_1e", "red_goriya_5"),
        ),
    ),
    "L2_moldorm": (
        0.12,
        (
            ("2_3e", "moldorm"),
        ),
    ),
    "L2_dodongo": (
        0.12,
        (
            ("2_0e", "dodongo"),
        ),
    ),
    "L3_zol_keese_trap_bubble": (
        0.14,
        (
            ("3_7b", "zol_6"),
            ("3_6b", "zol_5"),
            ("3_4c", "zol_trap"),
            ("3_5a", "blue_keese_trap"),
            ("3_49", "keese_zol_bubble"),
        ),
    ),
    "L3_darknut": (
        0.24,
        (
            ("3_5b", "red_darknut_3"),
            ("3_5c", "red_darknut_3"),
            ("3_59", "red_darknut_5"),
            ("3_69", "red_darknut_8"),
        ),
    ),
    "L3_manhandla": (
        0.16,
        (
            ("3_4d", "manhandla"),
        ),
    ),
}


def sample_l2_l3_combat_loadout(
    rng: np.random.Generator,
    *,
    archetype: str,
    state_name: str,
) -> tuple[int, int, dict[str, int], Intent]:
    """Sample Level 2 & Level 3 progression loadouts with partial gear upgrades for Level 3.

    - Level 2 (`2_*`): 60% Wood Sword / 40% White Sword, 4-5 heart containers, 75% sub-full HP.
      `L2_dodongo` always carries Combat Bombs (Dodongo is immune to non-bomb weapons).
    - Level 3 (`3_*`): 70% upgraded L3 gear (White Sword + 5-6 containers), 15% lower-HP White Sword
      (4 containers), 15% Wood Sword stress test (5-6 containers); always 75% sub-full HP.
      `L3_manhandla`: 50% Combat Bombs / 50% pure sword.
      `L3_darknut`: 65% pure sword flanking / 15% Boomerang / 20% Combat Bombs.
    """
    is_l3 = state_name.startswith("3_") or archetype.startswith("L3_")
    if is_l3:
        ug = float(rng.random())
        if ug < 0.70:
            sword_tier = 2
            max_containers = 5 if rng.random() < 0.45 else 6
        elif ug < 0.85:
            sword_tier = 2
            max_containers = 4
        else:
            sword_tier = 1
            max_containers = 5 if rng.random() < 0.50 else 6
    else:
        sword_tier = 1 if rng.random() < 0.60 else 2
        max_containers = 4 if rng.random() < 0.55 else 5

    max_half = 2 * max_containers
    if rng.random() < 0.25:
        health_half = max_half
    else:
        lo = 4 if (is_l3 and max_containers >= 5) else 3
        health_half = int(rng.integers(lo, max_half))

    overrides: dict[str, int] = {
        "sword": sword_tier,
        "magic_boomerang": 0,
        "bomb_max": 8,
    }
    if archetype == "L2_dodongo":
        overrides.update({"bombs": 8, "regular_boomerang": 0})
        intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")
    elif archetype == "L3_manhandla":
        if rng.random() < 0.50:
            overrides.update({"bombs": int(rng.integers(5, 9)), "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")
        else:
            overrides.update({"bombs": 0, "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
    elif archetype == "L3_darknut":
        uw = float(rng.random())
        if uw < 0.65:
            overrides.update({"bombs": 0, "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
        elif uw < 0.80:
            overrides.update({"bombs": 0, "regular_boomerang": 1})
            intent = Intent.combat(allow_b_item=True, allow_bombs=False, equip_b_item="boomerang")
        else:
            overrides.update({"bombs": int(rng.integers(3, 6)), "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")
    else:
        uw = float(rng.random())
        if uw < 0.58:
            overrides.update({"bombs": 0, "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=False, equip_b_item=None)
        elif uw < 0.83:
            overrides.update({"bombs": 0, "regular_boomerang": 1})
            intent = Intent.combat(allow_b_item=True, allow_bombs=False, equip_b_item="boomerang")
        else:
            overrides.update({"bombs": int(rng.integers(3, 7)), "regular_boomerang": 0})
            intent = Intent.combat(allow_b_item=False, allow_bombs=True, equip_b_item="bomb")

    return health_half, max_containers, overrides, intent


def goal0_sanity_scenario(
    state: str = "1_53s_0",
    *,
    health_half: int = 4,
    max_containers: int = 3,
    max_decisions: int = 900,
) -> Scenario:
    """Single-room Stage 0a melee sanity scenario (e.g., 1:0x53 Stalfos or 1:0x44 Red Goriyas)."""
    return Scenario(
        name=f"sanity_{state}",
        state=state,
        health_half=health_half,
        max_containers=max_containers,
        ram_overrides={"sword": 1, "bombs": 0, "regular_boomerang": 0, "magic_boomerang": 0},
        max_decisions=max_decisions,
        end_on=("death", "room_clear", "exited_room"),
        archetype="sanity",
        primary_enemy="stalfos" if state.startswith(("1_53", "1_63", "1_33")) else "red_goriya",
    )


def goal1_power_on_scenario(boot_delay: int = 0, max_decisions: int = 18000) -> Scenario:
    """Goal 1 full unbroken run from console power-on (0:0x77 -> Sword -> Level 1 -> Triforce -> 0:0x77)."""
    return Scenario(
        name=f"goal1_poweron_d{boot_delay}",
        power_on=True,
        boot_delay=boot_delay,
        max_decisions=max_decisions,
        end_on=("death", "triforce"),
        archetype="goal1_power_on",
        primary_enemy="level1_full",
    )
