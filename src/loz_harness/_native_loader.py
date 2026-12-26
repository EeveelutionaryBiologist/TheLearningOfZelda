"""Locate and import ``triforce._native`` without modifying the ``triforce`` checkout."""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
from pathlib import Path
from typing import Any

_CACHED_NATIVE: Any = None
# Expected 128 KiB PRG payload SHA-1 for The Legend of Zelda (USA) Rev 0 (PRG0),
# matching triforce/crates/zcore/src/machine.rs::ZELDA_PAYLOAD_SHA1 and all 1,306 .state files.
ZELDA_PRG0_PAYLOAD_SHA1 = "a12d74c73a0481599a5d832361d168f4737bbcf6"


def _prg_payload_sha1(rom_path: Path) -> str | None:
    try:
        data = rom_path.read_bytes()
    except OSError:
        return None
    if len(data) <= 16 or data[:4] != b"NES\x1a":
        return None
    return hashlib.sha1(data[16:]).hexdigest()


def find_triforce_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the sibling ``triforce`` checkout directory."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_root = os.environ.get("LOZ_TRIFORCE_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    here = Path(__file__).resolve()
    # TheLearningOfZelda/src/loz_harness/_native_loader.py -> workspace root -> triforce
    for parent in here.parents:
        cand = parent / "triforce"
        if (cand / "triforce" / "__init__.py").is_file():
            candidates.append(cand)
            break
    for cand in candidates:
        if (cand / "triforce" / "__init__.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate sibling `triforce` repository. Set LOZ_TRIFORCE_ROOT to its path."
    )


def find_states_dir(triforce_root: Path | None = None) -> Path:
    env_dir = os.environ.get("TRIFORCE_STATES_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p.resolve()
    root = find_triforce_root(triforce_root)
    states = root / "triforce" / "states"
    if not states.is_dir():
        raise FileNotFoundError(f"triforce states directory not found at {states}")
    return states.resolve()


def ensure_rom_env(triforce_root: Path | None = None) -> Path:
    """Ensure ``TRIFORCE_ROM`` points to a valid Zelda 1 (USA, Rev 0 / PRG0) ROM."""
    explicit = os.environ.get("TRIFORCE_ROM", "").strip()
    if explicit and Path(explicit).is_file():
        return Path(explicit).resolve()
    root = find_triforce_root(triforce_root)
    candidates: list[Path] = [
        root / "roms" / "zelda.nes",
        Path.home() / "triforce-shared" / "rom" / "zelda.nes",
    ]
    rom_dir = root.parent / "Rom"
    if rom_dir.is_dir():
        candidates.extend(sorted(rom_dir.glob("*.nes")))

    existing = [c.resolve() for c in candidates if c.is_file()]
    for cand in existing:
        if _prg_payload_sha1(cand) == ZELDA_PRG0_PAYLOAD_SHA1:
            os.environ["TRIFORCE_ROM"] = str(cand)
            return cand
    if existing:
        # Fall back to first existing ROM so triforce._native reports the exact SHA-1 mismatch
        os.environ["TRIFORCE_ROM"] = str(existing[0])
        return existing[0]
    raise FileNotFoundError(
        "Zelda 1 NES ROM (USA Rev 0 / PRG0) not found. Checked: "
        + ", ".join(str(c) for c in candidates)
    )


def load_native(triforce_root: str | os.PathLike[str] | None = None) -> Any:
    """Import and return ``triforce._native``."""
    global _CACHED_NATIVE
    if _CACHED_NATIVE is not None:
        return _CACHED_NATIVE
    root = find_triforce_root(triforce_root)
    ensure_rom_env(root)
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    _CACHED_NATIVE = importlib.import_module("triforce._native")
    return _CACHED_NATIVE
