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
            ("3_5a", "blue_keese"),
            ("3_49", "blue_keese_zol"),
            ("1_43", "blue_gel"),
            ("3_7b", "zol"),
            ("3_6b", "zol"),
            ("3_4c", "zol"),
            ("0_67", "tektite"),
            ("0_58", "tektite"),
        ),
    ),
    "B1_walkers_chargers": (
        0.17,
        (
            ("1_63", "stalfos"),
            ("1_53", "stalfos"),
            ("1_33", "stalfos"),
            ("2_7e", "rope"),
            ("2_6e", "rope"),
            ("2_4e", "rope"),
            ("2_2e", "rope"),
            ("0_48", "leever"),
        ),
    ),
    "B2_shooters_shielding": (
        0.22,
        (
            ("1_44", "red_goriya"),
            ("1_23", "red_goriya"),
            ("2_5e", "red_goriya"),
            ("2_1e", "red_goriya"),
            ("0_68", "octorok_moblin"),
            ("0_58", "octorok_moblin"),
            ("0_38", "zora"),
        ),
    ),
    "B3_red_darknut_bubble": (
        0.25,
        (
            ("3_5b", "red_darknut"),
            ("3_5c", "red_darknut"),
            ("3_59", "red_darknut_5"),
            ("3_69", "red_darknut_8"),
        ),
    ),
    "B4_traps_wallmaster_boss": (
        0.18,
        (
            ("1_45", "wallmaster"),
            ("1_22e", "blade_trap"),
            ("1_35", "aquamentus"),
            ("3_4d", "manhandla"),
        ),
    ),
}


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
    force_sword: int = 1,
) -> tuple[int, int, dict[str, int]]:
    """Sample §4.2 beam-deprived Goal 0 loadout (75% sub-full HP, Wood Sword, optional boomerang/bombs)."""
    max_containers = 3 if rng.random() < 0.75 else 4
    max_half = 2 * max_containers

    u = rng.random()
    if u < 0.25:
        health_half = max_half  # Full HP -> Sword Beams active
    elif u < 0.75:
        health_half = int(rng.integers(3, max_half))  # Pure 16px melee
    else:
        health_half = int(rng.integers(1, 3))  # Critical survival (0.5 - 1.0 heart)

    overrides: dict[str, int] = {
        "sword": force_sword,
        "regular_boomerang": 1 if rng.random() < 0.40 else 0,
        "magic_boomerang": 0,
    }
    ub = rng.random()
    if ub < 0.55:
        overrides["bombs"] = 0
    elif ub < 0.90:
        overrides["bombs"] = int(rng.integers(1, 5))
    else:
        overrides["bombs"] = 8
    overrides["bomb_max"] = 8
    return health_half, max_containers, overrides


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
