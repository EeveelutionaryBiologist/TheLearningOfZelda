"""Unit & live-emulator tests for Cortex v2 (OllamaCortex), decision outcomes, and geometry landmarks."""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

from loz_agent.cortex import AlgorithmicCortex
from loz_agent.cortex_bench import build_offline_cases, run_offline_suite
from loz_agent.hippocampus import Hippocampus, WakeTrigger, summarize_stalls
from loz_agent.llm_cortex import (
    CortexValidationError,
    OllamaChatResult,
    OllamaConfig,
    OllamaCortex,
    build_response_schema,
    build_system_prompt,
    build_user_prompt,
    parse_cortex_response,
    resolve_ollama_config,
)
from loz_harness.intent import Intent, IntentMode
from loz_harness.stepper import ZeldaSession


class _MockTransport:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        format_schema: Mapping[str, Any] | None = None,
        options: Mapping[str, Any] | None = None,
        think: bool | None = None,
        keep_alive: str | None = None,
        timeout_s: float = 30.0,
    ) -> OllamaChatResult:
        self.calls.append({
            "model": model,
            "messages": [dict(m) for m in messages],
            "schema": format_schema,
            "think": think,
        })
        txt = self._responses.pop(0) if self._responses else '{"reason":"done","action":"combat"}'
        return OllamaChatResult(content=txt, prompt_tokens=120, completion_tokens=18, latency_ms=12.5)


def test_geometry_landmarks_on_live_overworld_screens() -> None:
    """Pure-geometry landmarks accurately detect bridge_W on 0_38 and island+bridge_E+cave on 0_37."""
    sess = ZeldaSession(seed=0)
    out_start = sess.reset(power_on=True, seed=0)
    hip = Hippocampus()
    hip.observe(out_start.obs)
    lm_start = hip.snapshot().current_room_mem.landmarks
    assert "cave_mouth" in lm_start
    assert "island" not in lm_start

    out_38 = sess.reset(state="0_38s_0", seed=0)
    hip.reset()
    hip.observe(out_38.obs)
    lm_38 = hip.snapshot().current_room_mem.landmarks
    assert "water_lake" in lm_38
    assert "bridge_W" in lm_38
    assert "island" not in lm_38  # western shoreline, NOT an island!

    out_37 = sess.reset(state="0_37e_0", seed=0)
    hip.reset()
    hip.observe(out_37.obs)
    lm_37 = hip.snapshot().current_room_mem.landmarks
    assert "island" in lm_37
    assert "bridge_E" in lm_37
    assert "cave_mouth" in lm_37


def test_hippocampus_closes_decision_outcomes_and_items_gained() -> None:
    """Hippocampus closes each DecisionRecord with outcome, dmg_delta, and items_gained before next wake."""
    cases = {c.name: c for c in build_offline_cases()}
    # Case 03 already ran: start -> enter_cave -> pickup_sword -> sword acquired!
    snap_03 = cases["03_cave_exit_after_sword"].snapshot
    assert len(snap_03.recent_history) == 2
    rec0, rec1 = snap_03.recent_history
    assert rec0.outcome == "entered_cave(7,7)"
    assert rec1.outcome == "collected:+wood_sword"
    assert "+wood_sword" in rec1.items_gained
    assert rec1.hp_after == 6

    # Case 10 ran a Triforce warp back to Overworld island (7,3)
    snap_10 = cases["10_post_triforce_return_east"].snapshot
    assert snap_10.recent_history[-1].outcome == "triforce_warp->(7,3)"
    assert "+triforce" in snap_10.recent_history[-1].items_gained


def test_prompt_presets_and_context_modes_ablation_plumbing() -> None:
    """Guided prompt uses landmark wording with zero hex coords; context modes differ cleanly."""
    p_vague = build_system_prompt("vague")
    p_guided = build_system_prompt("guided")
    assert "bridge_W" not in p_vague
    assert "bridge_W" in p_guided
    assert "0x37" not in p_guided and "0x77" not in p_guided

    snap = build_offline_cases()[9].snapshot  # post-triforce snapshot with rich history
    u_struct = build_user_prompt(snap, WakeTrigger.ROOM_ENTERED, context_mode="structured")
    u_min = build_user_prompt(snap, WakeTrigger.ROOM_ENTERED, context_mode="minimal")
    u_no_out = build_user_prompt(snap, WakeTrigger.ROOM_ENTERED, context_mode="no_outcomes")

    assert '"macro":' in u_struct
    assert '"outcome":' in u_struct
    assert '"macro":' not in u_min
    assert '"outcome":' not in u_min
    assert '"macro":' in u_no_out
    assert '"outcome":' not in u_no_out
    assert summarize_stalls(["EXIT:N", "EXIT:N", "EXIT:E"]) == ["EXIT:N (x2)", "EXIT:E"]


def test_ollama_cortex_validation_retry_and_fallback() -> None:
    """OllamaCortex retries illegal actions with validation error feedback and compiles valid intents."""
    case = build_offline_cases()[3]  # Overworld (8,3) with N/S/W passable (E blocked!)
    schema = build_response_schema(include_notes=True)
    assert "oneOf" in schema and len(schema["oneOf"]) == 7

    # Attempt 1 picks illegal E; Attempt 2 fixes to legal W
    mock = _MockTransport([
        json.dumps({"reason": "try east", "action": "exit_edge", "dir": "E"}),
        json.dumps({"reason": "cross bridge west", "action": "exit_edge", "dir": "W", "notes": "crossing to island"}),
    ])
    cfg = OllamaConfig(model="gemma4:26b", max_retries=1, prompt_preset="guided")
    cortex = OllamaCortex(cfg, client=mock)
    dec = cortex.plan(case.snapshot, case.trigger)

    assert dec.intent.mode == IntentMode.EXIT_EDGE
    assert dec.intent.direction == "W"
    assert dec.notes == "crossing to island"
    assert cortex.stats.calls == 2
    assert cortex.stats.retries == 1
    assert cortex.stats.schema_errors == 1
    assert cortex.stats.fallbacks == 0
    assert dec.llm is not None and dec.llm["fallback"] is False

    # Rejects unowned b_item in combat
    with pytest.raises(CortexValidationError):
        parse_cortex_response('{"reason":"shoot","action":"combat","b_item":"boomerang"}', case.snapshot)

    # Registry resolution pins Cerebellum to CPU by default
    rcfg, cer_dev = resolve_ollama_config("gemma4-26b-a4b")
    assert rcfg.model == "gemma4:26b"
    assert cer_dev == "cpu"


def test_algorithmic_cortex_passes_all_offline_cases() -> None:
    algo = AlgorithmicCortex(overworld_dungeon_hint=(7, 3), return_to_start=True)
    res = run_offline_suite(algo, verbose=False)
    assert res["passed"] == res["total"] == 10


def test_cortex_vision_switch_modes_png_encoding_and_model_guard() -> None:
    """Verify --cortex-vision PNG encoding, trigger gating (off/on_enter/always), and non-vision guard."""
    import base64
    from dataclasses import replace

    from loz_agent.cortex import TwoLayerPolicy
    from loz_agent.cortex_bench import _parse_bool_flag, _resolve_vision_mode
    from loz_agent.llm_cortex import encode_rgb_png_b64
    from loz_agent.model import ControlNet, ModelConfig

    # 1. Pure-stdlib PNG encoding (1x, 2x, playfield crop)
    rgb = np.zeros((240, 256, 3), dtype=np.uint8)
    rgb[100:120, 100:120, 1] = 200
    raw1 = base64.b64decode(encode_rgb_png_b64(rgb, scale=1))
    raw2 = base64.b64decode(encode_rgb_png_b64(rgb, scale=2))
    raw_crop = base64.b64decode(encode_rgb_png_b64(rgb, scale=1, crop_playfield=True))
    assert raw1.startswith(b"\x89PNG\r\n\x1a\n")
    assert raw2.startswith(b"\x89PNG\r\n\x1a\n")
    assert raw_crop.startswith(b"\x89PNG\r\n\x1a\n")
    # IHDR width/height bytes at offsets 16..24
    assert int.from_bytes(raw1[16:20], "big") == 256 and int.from_bytes(raw1[20:24], "big") == 240
    assert int.from_bytes(raw2[16:20], "big") == 512 and int.from_bytes(raw2[20:24], "big") == 480
    assert int.from_bytes(raw_crop[16:20], "big") == 256 and int.from_bytes(raw_crop[20:24], "big") == 176

    # 2. Trigger gating: off vs on_enter vs always
    base_case = build_offline_cases()[3]
    snap_with_img = replace(base_case.snapshot, screen_rgb=rgb)

    mock_off = _MockTransport(['{"reason":"go west","action":"exit_edge","dir":"W"}'])
    c_off = OllamaCortex(OllamaConfig(model="gemma4:26b", vision_mode="off"), client=mock_off)
    assert c_off.wants_vision is False
    dec_off = c_off.plan(snap_with_img, WakeTrigger.ROOM_ENTERED)
    assert "images" not in mock_off.calls[0]["messages"][-1]
    assert c_off.stats.images_sent == 0
    assert dec_off.llm is not None and dec_off.llm["has_image"] is False

    mock_ent = _MockTransport([
        '{"reason":"enter room","action":"exit_edge","dir":"W"}',
        '{"reason":"cleared room","action":"exit_edge","dir":"W"}',
    ])
    c_ent = OllamaCortex(OllamaConfig(model="gemma4:26b", vision_mode="on_enter"), client=mock_ent)
    assert c_ent.wants_vision is True
    dec_enter = c_ent.plan(snap_with_img, WakeTrigger.ROOM_ENTERED)
    dec_clear = c_ent.plan(snap_with_img, WakeTrigger.ROOM_CLEARED)
    assert "images" in mock_ent.calls[0]["messages"][-1]
    assert "IMAGE_ATTACHED:" in mock_ent.calls[0]["messages"][-1]["content"]
    assert "images" not in mock_ent.calls[1]["messages"][-1]
    assert c_ent.stats.images_sent == 1
    assert dec_enter.llm is not None and dec_enter.llm["has_image"] is True
    assert dec_clear.llm is not None and dec_clear.llm["has_image"] is False

    # 3. Guard rejects vision on non-vision models from cortex_models.yaml
    with pytest.raises(ValueError, match="supports_vision=false"):
        resolve_ollama_config("glm-4.7-flash", overrides={"vision_mode": "on_enter"})

    # 4. CLI flag helpers
    assert _parse_bool_flag("true") is True
    assert _parse_bool_flag("false") is False
    assert _resolve_vision_mode(False, None) == "off"
    assert _resolve_vision_mode(True, None) == "on_enter"
    assert _resolve_vision_mode(False, "always") == "always"

    # 5. Live TwoLayerPolicy + ZeldaSession(render=True) feeds screen_rgb cleanly to OllamaCortex
    sess = ZeldaSession(seed=0, render=True)
    out0 = sess.reset(power_on=True, seed=0)
    mock_live = _MockTransport(['{"reason":"enter cave","action":"enter_cave"}'])
    c_live = OllamaCortex(OllamaConfig(model="gemma4:26b", vision_mode="on_enter"), client=mock_live)
    pol = TwoLayerPolicy(ControlNet(ModelConfig()), c_live, device="cpu")
    pol.reset(seed=0)
    pol.act(out0.obs, session=sess, frame=0, decision_idx=0)
    assert c_live.stats.images_sent == 1
    assert len(mock_live.calls[0]["messages"][-1]["images"]) == 1
