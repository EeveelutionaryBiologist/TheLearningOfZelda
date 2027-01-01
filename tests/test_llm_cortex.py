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
    def __init__(self, responses: list[str], thinkings: list[str] | None = None) -> None:
        self._responses = list(responses)
        self._thinkings = list(thinkings) if thinkings is not None else []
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
            "options": dict(options or {}),
            "think": think,
        })
        txt = self._responses.pop(0) if self._responses else '{"reason":"done","action":"combat"}'
        thk = self._thinkings.pop(0) if self._thinkings else ""
        return OllamaChatResult(content=txt, thinking=thk, prompt_tokens=120, completion_tokens=18, latency_ms=12.5, done_reason="stop")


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


def test_dynamic_fair_schema_masking_and_room_incident_memory() -> None:
    """Dynamic schema prunes illegal doors/pickups/actions; Hippocampus tracks Wallmaster warps & damage."""
    from loz_agent.cortex_bench import _make_obs
    from loz_agent.llm_cortex import build_response_schema_for_snapshot

    # 1. Dynamic schema on Overworld (8,3): passable doors are N/S/W (NOT E), 0 bombs, no pickups, no cave
    case_bridge = build_offline_cases()[3]
    schema = build_response_schema_for_snapshot(case_bridge.snapshot)
    variants = {v["properties"]["action"]["const"]: v for v in schema["oneOf"]}
    assert variants["exit_edge"]["properties"]["dir"]["enum"] == ["N", "S", "W"]
    assert variants["combat"]["properties"]["b_item"]["enum"] == ["none"]
    assert "pickup" not in variants
    assert "enter_cave" not in variants
    assert "push_block" not in variants
    assert "bomb_wall" not in variants

    # 2. Room with NO passable doors (only closed shutter) omits exit_edge cleanly
    hip = Hippocampus()
    hip.observe(_make_obs(
        is_ow=0, col=3, row=7, sword_tier=1,
        doors={"N": (True, False, False, True)},
        enemies=[],
    ))
    snap_locked = hip.snapshot()
    variants_locked = {
        v["properties"]["action"]["const"]: v
        for v in build_response_schema_for_snapshot(snap_locked)["oneOf"]
    }
    assert "exit_edge" not in variants_locked
    assert "combat" in variants_locked and "goto_tile" in variants_locked

    # 3. Wallmaster non-adjacent warp back to entrance + damage tracking surfaced in DOORS_HERE & macro
    hip = Hippocampus()
    # Enter dungeon at (3,7), move to (4,4) -> (5,4), take 2 half-hearts dmg, then get warped to (3,7)
    hip.observe(_make_obs(
        is_ow=0, col=3, row=7, hp_half=6, max_hp_half=6,
        doors={"N": (True, True, False, False)},
    ))
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.EPISODE_START)
    hip.observe(_make_obs(
        is_ow=0, col=4, row=4, hp_half=6, max_hp_half=6,
        doors={"E": (True, True, False, False), "W": (True, True, False, False)},
    ))
    hip.record_plan(Intent.exit_edge("E"), WakeTrigger.ROOM_ENTERED)
    hip.observe(_make_obs(
        is_ow=0, col=5, row=4, hp_half=6, max_hp_half=6,
        doors={"W": (True, True, False, False)},
    ))
    hip.record_plan(Intent.combat(), WakeTrigger.ROOM_ENTERED)
    # Take 2 half-hearts damage in (5,4) -> wakes DAMAGE_SPIKE, Cortex continues combat
    tr_dmg = hip.observe(_make_obs(
        is_ow=0, col=5, row=4, hp_half=4, max_hp_half=6, fresh_room=False,
        doors={"W": (True, True, False, False)},
    ))
    assert tr_dmg == WakeTrigger.DAMAGE_SPIKE
    hip.record_plan(Intent.combat(), tr_dmg)
    # Wallmaster warps Link non-adjacently back to dungeon entrance (3,7)
    hip.observe(_make_obs(
        is_ow=0, col=3, row=7, hp_half=4, max_hp_half=6, fresh_room=True,
        doors={"N": (True, True, False, False)},
    ))
    snap_after_warp = hip.snapshot()
    assert snap_after_warp.recent_history[-1].outcome == "warped_to_entrance(3,7)"
    rm_54 = snap_after_warp.rooms[("dungeon@start", 5, 4, "main")]
    assert rm_54.warped_to_entrance_count == 1
    assert rm_54.dmg_taken_total == 2
    assert any("(5,4)" in h and "warped_to_entrance=1x" in h for h in snap_after_warp.macro_summary.get("hazard_rooms", []))

    # Return to (4,4) and verify DOORS_HERE warns about E -> (5,4) incident history
    hip.record_plan(Intent.exit_edge("N"), WakeTrigger.ROOM_ENTERED)
    hip.observe(_make_obs(
        is_ow=0, col=4, row=4, hp_half=4, max_hp_half=6, fresh_room=True,
        doors={"E": (True, True, False, False), "W": (True, True, False, False)},
    ))
    prompt = build_user_prompt(hip.snapshot(), WakeTrigger.ROOM_ENTERED)
    assert "DOORS_HERE (PASSABLE: W, E):" in prompt
    assert "warped_to_entrance=1x" in prompt
    assert "dmg=2" in prompt


def test_milestone_rethink_trigger_prompt_schema_and_thinking() -> None:
    """Milestone Rethink fires on progression/layer/warp transitions with generic reflection cue & required notes."""
    cases = {c.name: c for c in build_offline_cases()}

    # Case 03: just picked up Wood Sword -> milestone_events contains gained:+wood_sword
    snap_sword = cases["03_cave_exit_after_sword"].snapshot
    assert "gained:+wood_sword" in snap_sword.milestone_events

    # Case 10: just Triforce-warped back to Overworld (7,3) -> triforce_warp + gained:+triforce
    snap_tri = cases["10_post_triforce_return_east"].snapshot
    assert "triforce_warp" in snap_tri.milestone_events
    assert "gained:+triforce" in snap_tri.milestone_events

    # Case 04: ordinary Overworld step (8,4)->(8,3) -> NO milestone events
    snap_norm = cases["04_overworld_bridge_west"].snapshot
    assert snap_norm.milestone_events == ()

    # With rethink_on_milestone=True + rethink_use_think=True:
    # - Milestone turn sets think=True, requires `notes`, injects generic MILESTONE_RETHINK cue
    # - Normal turn keeps think=False, notes optional, no MILESTONE_RETHINK cue
    mock = _MockTransport(
        [
            json.dumps({
                "reason": "leave island east",
                "objective": "Return to START (7,7) - done when at (7,7)",
                "notes": "Triforce retrieved; return south to start (7,7).",
                "action": "exit_edge",
                "dir": "E",
            }),
            json.dumps({"reason": "cross bridge west", "action": "exit_edge", "dir": "W"}),
        ],
        thinkings=["Triforce claimed; switch macro goal to returning south to (7,7).", ""],
    )
    cfg = OllamaConfig(
        model="gemma4:26b",
        think=False,
        rethink_on_milestone=True,
        rethink_use_think=True,
        prompt_preset="guided",
    )
    cortex = OllamaCortex(cfg, client=mock)

    dec_tri = cortex.plan(snap_tri, WakeTrigger.ROOM_ENTERED)
    dec_norm = cortex.plan(snap_norm, WakeTrigger.ROOM_ENTERED)

    assert dec_tri.intent.mode == IntentMode.EXIT_EDGE and dec_tri.intent.direction == "E"
    assert dec_tri.objective == "Return to START (7,7) - done when at (7,7)"
    assert dec_norm.intent.mode == IntentMode.EXIT_EDGE and dec_norm.intent.direction == "W"
    assert cortex.stats.milestone_rethinks == 1
    assert dec_tri.llm is not None and "triforce_warp" in dec_tri.llm["milestone_rethink"]
    assert dec_tri.llm["requested_think"] is True
    assert dec_tri.llm["used_think"] is True
    assert dec_norm.llm is not None and "milestone_rethink" not in dec_norm.llm
    assert dec_norm.llm["requested_think"] is False
    assert dec_norm.llm["used_think"] is False

    # Inspect call 0 (milestone) vs call 1 (normal) sent to transport
    call_tri, call_norm = mock.calls[0], mock.calls[1]
    assert call_tri["think"] is True
    assert "MILESTONE_RETHINK" in call_tri["messages"][-1]["content"]
    assert "OBJECTIVE:" in call_tri["messages"][-1]["content"]
    assert "0x77" not in call_tri["messages"][-1]["content"]  # strictly game-agnostic, no Zelda hex rails
    assert all("notes" in v["required"] and "objective" in v["required"] for v in call_tri["schema"]["oneOf"])
    # On MILESTONE_RETHINK, objective & notes precede action in schema property order
    for v in call_tri["schema"]["oneOf"]:
        keys = list(v["properties"].keys())
        assert keys.index("objective") < keys.index("action")
        assert keys.index("notes") < keys.index("action")

    assert call_norm["think"] is False
    assert "MILESTONE_RETHINK" not in call_norm["messages"][-1]["content"]
    assert all("notes" not in v["required"] and "objective" not in v["properties"] for v in call_norm["schema"]["oneOf"])

    # With rethink_use_think=False: still injects MILESTONE_RETHINK & requires objective/notes, but keeps think=False
    mock_nothink = _MockTransport([
        json.dumps({
            "reason": "leave island east",
            "objective": "Return to START - done when at (7,7)",
            "notes": "return to start",
            "action": "exit_edge",
            "dir": "E",
        }),
    ])
    cortex_nt = OllamaCortex(
        OllamaConfig(model="gemma4:26b", think=False, rethink_on_milestone=True, rethink_use_think=False),
        client=mock_nothink,
    )
    dec_nt = cortex_nt.plan(snap_tri, WakeTrigger.ROOM_ENTERED)
    assert mock_nothink.calls[0]["think"] is False
    assert "MILESTONE_RETHINK" in mock_nothink.calls[0]["messages"][-1]["content"]
    assert dec_nt.llm is not None and dec_nt.llm["used_think"] is False
    assert cortex_nt.stats.milestone_rethinks == 1


def test_gemini_client_dotenv_schema_images_and_thinking(tmp_path: Any) -> None:
    """GeminiClient loads .env cleanly, formats text/images/JSON schema/thinkingConfig, and never leaks secrets."""
    from loz_agent.llm_cortex import GeminiClient, load_dotenv_secret

    dotenv = tmp_path / ".env"
    dotenv.write_text("# comment\nGEMINI_API_KEY=\"fake-unit-test-secret\"\n", encoding="utf-8")
    assert load_dotenv_secret(env_paths=[dotenv]) == "fake-unit-test-secret"

    # Registry resolution for gemini-helium
    cfg, cer_dev = resolve_ollama_config("gemini-helium")
    assert cfg.backend == "gemini"
    assert cfg.model == "gemini-helium"
    assert cfg.supports_vision is True
    assert cfg.thinking_level == "MINIMAL"
    assert cfg.rethink_thinking_level == "HIGH"
    assert cer_dev == "cpu"
    assert "fake-unit-test-secret" not in json.dumps(cfg.to_dict())

    # Capture outgoing Gemini payload via monkeypatched _request_json
    sent: list[dict[str, Any]] = []
    client = GeminiClient(env_paths=[dotenv])

    def _fake_request(path: str, payload: Mapping[str, Any] | None = None, *, timeout_s: float = 60.0) -> dict[str, Any]:
        sent.append({"path": path, "payload": payload, "timeout_s": timeout_s})
        return {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Evaluating bridge west route...", "thought": True},
                            {"text": '{"reason":"cross bridge west","action":"exit_edge","dir":"W"}'},
                        ],
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 310,
                "candidatesTokenCount": 24,
                "thoughtsTokenCount": 40,
            },
        }

    client._request_json = _fake_request  # type: ignore[method-assign]
    res = client.chat(
        model="gemini-helium",
        messages=[
            {"role": "system", "content": "You are Cortex."},
            {"role": "user", "content": "Choose action.", "images": ["AAAA"]},
        ],
        format_schema=build_response_schema(include_notes=True),
        options={"temperature": 0.0, "num_predict": 512, "thinking_level": "HIGH"},
        think=True,
    )
    assert res.content == '{"reason":"cross bridge west","action":"exit_edge","dir":"W"}'
    assert res.thinking == "Evaluating bridge west route..."
    assert res.prompt_tokens == 310
    assert res.completion_tokens == 64

    req_path = sent[0]["path"]
    req_body = sent[0]["payload"]
    assert req_path == "/v1beta/models/gemini-helium:generateContent"
    assert req_body["systemInstruction"]["parts"][0]["text"] == "You are Cortex."
    user_parts = req_body["contents"][0]["parts"]
    assert user_parts[0] == {"text": "Choose action."}
    assert user_parts[1] == {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}
    gcfg = req_body["generationConfig"]
    assert gcfg["responseMimeType"] == "application/json"
    assert "anyOf" in gcfg["responseJsonSchema"]
    assert gcfg["thinkingConfig"] == {"thinkingLevel": "HIGH", "includeThoughts": True}

    # Transient HTTP 503 backoff retry succeeds cleanly
    import io
    import urllib.error
    import urllib.request

    calls_n = {"n": 0}
    orig_urlopen = urllib.request.urlopen

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self
        def __exit__(self, *a: Any) -> None:
            return None
        def read(self) -> bytes:
            return b'{"candidates":[{"content":{"parts":[{"text":"{\\"ok\\":true}"}]}}]}'

    def _flaky_urlopen(req: Any, timeout: float = 0.0) -> Any:
        calls_n["n"] += 1
        if calls_n["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b"busy"))
        return _FakeResp()

    urllib.request.urlopen = _flaky_urlopen  # type: ignore[assignment]
    try:
        rc = GeminiClient(api_key="k", max_http_retries=2, retry_backoff_s=0.0)
        parsed = rc._request_json("/v1beta/models/gemini-helium:generateContent", {"contents": []})
        assert calls_n["n"] == 2
        assert "candidates" in parsed
    finally:
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]


def test_deepseek_openai_compat_client_and_qwen4_preset(tmp_path: Any) -> None:
    """OpenAICompatClient handles DeepSeek Flash 4.1 thinking/JSON/vision-guard; qwen4-35b-a3b resolves cleanly."""
    from loz_agent.llm_cortex import OllamaClient, OpenAICompatClient

    # 1. Preset resolution & text-only guard for deepseek-flash
    dcfg, cer_dev = resolve_ollama_config("deepseek-flash")
    assert dcfg.backend == "deepseek"
    assert dcfg.model == "deepseek-flash"
    assert dcfg.supports_vision is False
    assert dcfg.api_key_env == "DEEPSEEK_API_KEY"
    assert cer_dev == "cpu"
    with pytest.raises(ValueError, match="supports_vision=false"):
        resolve_ollama_config("deepseek-flash", overrides={"vision_mode": "on_enter"})

    # 2. Preset resolution for qwen4-35b-a3b
    qcfg, qdev = resolve_ollama_config("qwen4-35b-a3b")
    assert qcfg.backend == "ollama"
    assert qcfg.model == "qwen4:35b-a3b"
    assert qcfg.supports_vision is True
    assert qdev == "cpu"

    # 3. OpenAICompatClient payload formatting (thinking disabled vs enabled + reasoning_content)
    dotenv = tmp_path / ".env"
    dotenv.write_text("DEEPSEEK_API_KEY=fake-ds-secret\n", encoding="utf-8")
    sent: list[dict[str, Any]] = []
    client = OpenAICompatClient(api_key_env="DEEPSEEK_API_KEY", env_paths=[dotenv])

    def _fake_req(path: str, payload: Mapping[str, Any] | None = None, *, timeout_s: float = 90.0) -> dict[str, Any]:
        sent.append({"path": path, "payload": payload})
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Rethinking post-triforce return path...",
                        "content": '{"reason":"return east","action":"exit_edge","dir":"E","notes":"head south to (7,7)"}',
                    }
                }
            ],
            "usage": {"prompt_tokens": 220, "completion_tokens": 55},
        }

    client._request_json = _fake_req  # type: ignore[method-assign]
    r_fast = client.chat(
        model="deepseek-flash",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
        format_schema=build_response_schema(include_notes=True),
        options={"temperature": 0.0, "num_predict": 512},
        think=False,
    )
    r_think = client.chat(
        model="deepseek-flash",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "rethink"}],
        format_schema=build_response_schema(include_notes=True),
        options={"temperature": 0.0, "num_predict": 4096, "thinking_level": "high"},
        think=True,
    )
    assert sent[0]["path"] == "/chat/completions"
    assert sent[0]["payload"]["thinking"] == {"type": "disabled"}
    assert sent[0]["payload"]["response_format"] == {"type": "json_object"}
    assert sent[1]["payload"]["thinking"] == {"type": "enabled"}
    assert sent[1]["payload"]["reasoning_effort"] == "high"
    assert r_think.thinking == "Rethinking post-triforce return path..."
    assert r_fast.prompt_tokens == 220 and r_fast.completion_tokens == 55

    # 4. Routine think=True with thinking_level="low" vs Milestone Rethink rethink_thinking_level="high"
    cases = {c.name: c for c in build_offline_cases()}
    cap_opts: list[dict[str, Any]] = []

    resps = [
        '{"reason":"ok","action":"exit_edge","dir":"W","notes":"plan"}',
        '{"reason":"ok","objective":"Return to START - done when at (7,7)","notes":"plan","action":"exit_edge","dir":"E"}',
    ]

    class _CapTransport:
        def chat(self, **kw: Any) -> OllamaChatResult:
            cap_opts.append({"think": kw.get("think"), "options": dict(kw.get("options") or {})})
            return OllamaChatResult(content=resps.pop(0), latency_ms=10.0)

    cx = OllamaCortex(
        OllamaConfig(
            backend="deepseek",
            model="deepseek-flash",
            think=True,
            thinking_level="low",
            rethink_thinking_level="high",
            rethink_on_milestone=True,
            rethink_use_think=True,
        ),
        client=_CapTransport(),
    )
    cx.plan(cases["04_overworld_bridge_west"].snapshot, WakeTrigger.ROOM_ENTERED)
    cx.plan(cases["10_post_triforce_return_east"].snapshot, WakeTrigger.ROOM_ENTERED)
    assert cap_opts[0]["think"] is True and cap_opts[0]["options"]["thinking_level"] == "low"
    assert cap_opts[1]["think"] is True and cap_opts[1]["options"]["thinking_level"] == "high"

    # 5. OllamaClient forwards string thinking levels ("low"/"high") and strips thinking_level from options
    oc = OllamaClient("http://localhost:11434")
    oc_sent: list[dict[str, Any]] = []

    def _fake_oc_req(path: str, payload: Mapping[str, Any] | None = None, *, timeout_s: float = 30.0) -> dict[str, Any]:
        oc_sent.append(dict(payload or {}))
        return {"message": {"content": '{"reason":"ok","action":"combat"}', "thinking": "short thought"}, "prompt_eval_count": 50, "eval_count": 20}

    oc._request_json = _fake_oc_req  # type: ignore[method-assign]
    ores = oc.chat(
        model="qwen4:35b-a3b",
        messages=[{"role": "user", "content": "hi"}],
        options={"temperature": 0.0, "thinking_level": "low"},
        think=True,
    )
    assert oc_sent[0]["think"] == "low"
    assert "thinking_level" not in oc_sent[0].get("options", {})
    assert ores.thinking == "short thought"


def test_fair_environment_grounding_bridges_cave_contents_and_bearings() -> None:
    """Verify lake_bridge vs river_bridge, observed cave contents memory, and fair relative bearings."""
    from loz_harness.constants import ADDR_MODE, MODE_CAVE, MOVE_N, MOVE_W, WEAPON_NONE

    sess = ZeldaSession(seed=0)
    hip = Hippocampus()

    # 1. Pure-geometry bridge distinction: 0_65 (5,6) is river_bridge; 0_38 (8,3) is lake_bridge; 0_37 (7,3) is island_bridge
    out_65 = sess.reset(state="0_65e_0", seed=0)
    hip.reset()
    hip.observe(out_65.obs)
    snap_65 = hip.snapshot()
    assert "river_bridge" in snap_65.current_room_mem.landmarks
    assert "lake_bridge" not in snap_65.current_room_mem.landmarks
    p_65 = build_user_prompt(snap_65, WakeTrigger.ROOM_ENTERED)
    assert "[RIVER_BRIDGE]" in p_65

    out_38 = sess.reset(state="0_38s_0", seed=0)
    hip.reset()
    hip.observe(out_38.obs)
    snap_38 = hip.snapshot()
    assert "lake_bridge" in snap_38.current_room_mem.landmarks
    assert "river_bridge" not in snap_38.current_room_mem.landmarks
    p_38 = build_user_prompt(snap_38, WakeTrigger.ROOM_ENTERED)
    assert "[LAKE_BRIDGE]" in p_38

    out_37 = sess.reset(state="0_37e_0", seed=0)
    hip.reset()
    hip.observe(out_37.obs)
    snap_37 = hip.snapshot()
    assert "island_bridge" in snap_37.current_room_mem.landmarks
    p_37 = build_user_prompt(snap_37, WakeTrigger.ROOM_ENTERED)
    assert "[ISLAND_BRIDGE]" in p_37

    # 2. Observed cave contents memory on live (6,6) shop cave (0_66e_0)
    out_66 = sess.reset(state="0_66e_0", seed=0)
    hip.reset()
    hip.observe(out_66.obs)
    for _ in range(90):
        ram = sess.game.ram()
        lx = int(ram[0x70])
        mv = MOVE_W if lx > 114 else MOVE_N
        out_step = sess.step_15hz(mv, WEAPON_NONE)
        hip.observe(out_step.obs)
        if int(sess.game.ram()[ADDR_MODE]) == MODE_CAVE:
            break
    parent_66 = hip.rooms[("overworld", 6, 6, "main")]
    assert parent_66.cave_visited is True
    assert parent_66.cave_kind == "shop"
    assert any("blue_candle:60r" in item for item in parent_66.cave_contents)

    # 3. Fair relative bearings on structured prompts (and omitted on minimal)
    cases = {c.name: c for c in build_offline_cases()}
    p_tri = build_user_prompt(cases["10_post_triforce_return_east"].snapshot, WakeTrigger.ROOM_ENTERED, context_mode="structured")
    assert "BEARINGS (from here):" in p_tri
    assert "START(7,7) is 4S" in p_tri
    p_tri_min = build_user_prompt(cases["10_post_triforce_return_east"].snapshot, WakeTrigger.ROOM_ENTERED, context_mode="minimal")
    assert "BEARINGS (from here):" not in p_tri_min

    p_dg = build_user_prompt(cases["08_dungeon_unlock_north_not_exit_south"].snapshot, WakeTrigger.EPISODE_START, context_mode="structured")
    assert "TRIFORCE(6,3) is 3E, 4N" in p_dg


def test_thinking_stream_persisted_in_decision_log_and_mistral_preset() -> None:
    """TwoLayerPolicy persists full thinking stream into decision_log; mistral-5-nano & OllamaClient fallbacks work."""
    from loz_agent.cortex import TwoLayerPolicy
    from loz_agent.llm_cortex import OllamaClient, OllamaError
    from loz_agent.model import ControlNet, ModelConfig

    # 1. Preset check for mistral-5-nano
    mcfg, mdev = resolve_ollama_config("mistral-5-nano")
    assert mcfg.backend == "ollama"
    assert mcfg.model == "mistral-5-nano:latest"
    assert mcfg.supports_vision is False
    assert mcfg.think is True
    assert mcfg.thinking_level == "low"
    assert mcfg.rethink_thinking_level == "high"
    assert mcfg.use_format_schema is False
    assert mcfg.can_disable_think is False
    assert mcfg.think_num_predict >= 4096
    assert mdev == "cpu"

    # 2. OllamaClient caches bool-only (gemma4) and no-false (mistral-5-nano) think fallbacks
    oc = OllamaClient("http://localhost:11434")
    seen_think: list[Any] = []

    def _fake_gemma(path: str, payload: Mapping[str, Any] | None = None, *, timeout_s: float = 30.0) -> dict[str, Any]:
        t_val = (payload or {}).get("think")
        seen_think.append(t_val)
        if isinstance(t_val, str):
            raise OllamaError("Ollama HTTP 400: invalid think value")
        return {"message": {"content": '{"reason":"ok","action":"combat"}', "thinking": "gemma thought"}}

    oc._request_json = _fake_gemma  # type: ignore[method-assign]
    oc.chat(model="gemma4:26b", messages=[{"role": "user", "content": "a"}], options={"thinking_level": "low"}, think=True)
    oc.chat(model="gemma4:26b", messages=[{"role": "user", "content": "b"}], options={"thinking_level": "low"}, think=True)
    # First call tried "low" -> fell back to True; second call went straight to True (cached!)
    assert seen_think == ["low", True, True]

    seen_m: list[Any] = []

    def _fake_mistral(path: str, payload: Mapping[str, Any] | None = None, *, timeout_s: float = 30.0) -> dict[str, Any]:
        t_val = (payload or {}).get("think")
        seen_m.append(t_val)
        if t_val is False:
            raise OllamaError("Ollama HTTP 400: think cannot be false")
        return {"message": {"content": '{"reason":"ok","action":"combat"}', "thinking": "mistral thought"}}

    oc._request_json = _fake_mistral  # type: ignore[method-assign]
    oc.chat(model="mistral-5-nano:latest", messages=[{"role": "user", "content": "a"}], think=False)
    oc.chat(model="mistral-5-nano:latest", messages=[{"role": "user", "content": "b"}], think=False)
    assert seen_m == [False, "low", "low"]

    # 3. TwoLayerPolicy persists thinking & thinking_chars into decision_log (written to cortex_decisions.jsonl)
    class _ThinkMock:
        def chat(self, **kw: Any) -> OllamaChatResult:
            return OllamaChatResult(
                content='{"reason":"enter cave","action":"enter_cave"}',
                thinking="Step 1: sword_tier is 0. Step 2: cave mouth visible on start screen.",
                prompt_tokens=100,
                completion_tokens=40,
                latency_ms=15.0,
            )

    sess = ZeldaSession(seed=0)
    out0 = sess.reset(power_on=True, seed=0)
    cx = OllamaCortex(OllamaConfig(model="qwen4:35b-a3b", think=True, thinking_level="low"), client=_ThinkMock())
    pol = TwoLayerPolicy(ControlNet(ModelConfig()), cx, device="cpu")
    pol.reset(seed=0)
    pol.act(out0.obs, session=sess, frame=0, decision_idx=0)
    assert len(pol.decision_log) == 1
    row = pol.decision_log[0]
    assert row["thinking"] == "Step 1: sword_tier is 0. Step 2: cave mouth visible on start screen."
    assert row["thinking_chars"] == len(row["thinking"])


def test_mistral_no_schema_honest_used_think_and_truncation_retry_budget() -> None:
    """Verify honest used_think, format_schema=None for mistral-5-nano, and full retry budget on length truncation."""
    cases = {c.name: c for c in build_offline_cases()}
    snap_tri = cases["10_post_triforce_return_east"].snapshot

    # 1. Honest used_think: requested_think=True but empty thinking -> used_think MUST be False
    mock_empty_thk = _MockTransport(
        ['{"reason":"go east","action":"exit_edge","dir":"E","notes":"head home"}'],
        thinkings=[""],
    )
    cx_honest = OllamaCortex(
        OllamaConfig(model="gemma4:26b", think=True, prompt_preset="guided"),
        client=mock_empty_thk,
    )
    dec_h = cx_honest.plan(snap_tri, WakeTrigger.ROOM_ENTERED)
    assert dec_h.llm is not None
    assert dec_h.llm["requested_think"] is True
    assert dec_h.llm["used_think"] is False
    assert dec_h.llm["done_reason"] == "stop"

    # 2. Mistral-5-nano: format_schema=None, can_disable_think=False, truncation retry keeps 4096 budget & downgrades high->low
    captured: list[dict[str, Any]] = []
    scripted = [
        OllamaChatResult(content="", thinking="very long high reasoning that hit cap...", done_reason="length", latency_ms=50.0),
        OllamaChatResult(
            content='{"reason":"leave island east","objective":"Return to START (7,7) - done when at (7,7)","notes":"return to (7,7)","action":"exit_edge","dir":"E"}',
            thinking="concise low reasoning",
            done_reason="stop",
            latency_ms=20.0,
        ),
    ]

    class _CapRetry:
        def chat(self, **kw: Any) -> OllamaChatResult:
            captured.append({
                "schema": kw.get("format_schema"),
                "think": kw.get("think"),
                "options": dict(kw.get("options") or {}),
                "last_user": kw["messages"][-1]["content"],
            })
            return scripted.pop(0)

    mcfg, _ = resolve_ollama_config(
        "mistral-5-nano",
        overrides={"rethink_on_milestone": True, "prompt_preset": "guided"},
    )
    cx_m = OllamaCortex(mcfg, client=_CapRetry())
    dec_m = cx_m.plan(snap_tri, WakeTrigger.ROOM_ENTERED)
    assert dec_m.intent.mode == IntentMode.EXIT_EDGE and dec_m.intent.direction == "E"
    assert len(captured) == 2
    # Both attempts omit Ollama format schema
    assert captured[0]["schema"] is None and captured[1]["schema"] is None
    # Attempt 1: high rethink at 4096; Attempt 2: downgraded to low (NOT False!) and STILL 4096 (NOT 512!)
    assert captured[0]["think"] is True and captured[0]["options"]["thinking_level"] == "high"
    assert captured[0]["options"]["num_predict"] == 4096
    assert captured[1]["think"] is True and captured[1]["options"]["thinking_level"] == "low"
    assert captured[1]["options"]["num_predict"] == 4096
    assert "ran out of tokens" in captured[1]["last_user"]
    assert dec_m.llm is not None
    assert dec_m.llm["used_think"] is True
    assert dec_m.llm["done_reason"] == "stop"
    assert len(dec_m.llm["attempt_thinkings"]) == 2

    # 3. System prompt audit invariants (all 6 fixes)
    p = build_system_prompt("guided")
    assert "stairs_unreachable" not in p
    assert 'BLOCKED by blocks' in p
    assert "NEVER duplicate coords" not in p
    assert "Each call starts fresh" in p
    assert "bridge_<dir>` = a bridge at THIS screen's `<dir>` border" in p
    assert "every passable exit has already stalled" in p
    assert "blocked/low HP" not in p
    for trig in WakeTrigger:
        assert f"`{trig.value}`" in p


def test_state_prompt_sanitizes_unowned_equipped_b_and_decimal_world_map_cols() -> None:
    """STATE_JSON hides unowned equipped_b (e.g. NES default boomerang); WORLD_MAP uses decimal cols >= 10."""
    from dataclasses import replace

    from loz_agent.hippocampus import RoomMemory, render_world_ascii

    # 1. Unowned equipped_b="boomerang" -> prompt shows "none", while snapshot.player stays intact
    base_snap = build_offline_cases()[0].snapshot
    p_unowned = dict(base_snap.player)
    p_unowned["equipped_b"] = "boomerang"
    p_unowned["boomerang_tier"] = 0
    snap_unowned = replace(base_snap, player=p_unowned)
    prompt_unowned = build_user_prompt(snap_unowned, WakeTrigger.EPISODE_START)
    assert '"equipped_b":"none"' in prompt_unowned
    assert snap_unowned.player["equipped_b"] == "boomerang"

    p_owned = dict(p_unowned)
    p_owned["boomerang_tier"] = 1
    snap_owned = replace(base_snap, player=p_owned)
    prompt_owned = build_user_prompt(snap_owned, WakeTrigger.EPISODE_START)
    assert '"equipped_b":"boomerang"' in prompt_owned

    # 2. WORLD_MAP renders decimal cols 8..12 without hex a/b/c, keeping symbols aligned under headers
    rooms: dict[Any, RoomMemory] = {}
    for c in range(8, 13):
        rm = RoomMemory(
            loc=("overworld", c, 7, "main"),
            state="visited",
            cleared_all_enemies=True,
            cave_xy=(120.0, 96.0) if c == 12 else None,
            cave_visited=(c == 12),
        )
        if c < 12:
            rm.doors["E"] = {"present": True, "open": True}
        if c > 8:
            rm.doors["W"] = {"present": True, "open": True}
        rooms[rm.loc] = rm
    ascii_map = render_world_ascii(rooms, ("overworld", 8, 7, "main"))
    map_lines = ascii_map.splitlines()
    assert map_lines[0] == "[overworld] col=8..12 row=7..7"
    assert "col(hex)" not in ascii_map
    assert map_lines[1] == "    8  9  10 11 12"
    assert map_lines[2] == " 7: @--.--.--.--c"
    # Verify exact column alignment of '@' under '8' and 'c' (visited cave) under '12'
    assert map_lines[1].index("8") == map_lines[2].index("@")
    assert map_lines[1].index("12") == map_lines[2].index("c")


def test_editable_objective_lifecycle_lock_and_fallback_carryover() -> None:
    """Verify episode_start triggers rethink, OBJECTIVE locks on routine turns, and fallback carries milestone over."""
    from loz_agent.cortex_bench import _make_obs

    hip = Hippocampus()
    tr0 = hip.observe(_make_obs(is_ow=1, col=7, row=7, sword_tier=0, doors={"N": (True, True, False, False)}))
    assert tr0 == WakeTrigger.EPISODE_START
    snap0 = hip.snapshot()
    assert "episode_start" in snap0.milestone_events
    assert snap0.objective == ""

    # Fallback preserves pending milestone once so rethink isn't lost
    hip.record_plan(
        Intent.exit_edge("N"),
        tr0,
        objective="",
        allow_objective_update=True,
        preserve_milestones=True,
    )
    assert "episode_start" in hip.snapshot().milestone_events

    # Successful rethink writes OBJECTIVE and clears pending milestone
    hip.record_plan(
        Intent.exit_edge("N"),
        tr0,
        objective="Claim the Sword - done when sword_tier >= 1",
        notes="Enter cave at (7,7) first.",
        allow_objective_update=True,
        preserve_milestones=False,
    )
    snap1 = hip.snapshot()
    assert snap1.milestone_events == ()
    assert snap1.objective == "Claim the Sword - done when sword_tier >= 1"

    # Routine turn cannot overwrite OBJECTIVE (even if schema-free model emits one)
    hip.record_plan(
        Intent.exit_edge("N"),
        WakeTrigger.ROOM_ENTERED,
        objective="Drifted routine objective",
        allow_objective_update=False,
    )
    assert hip.snapshot().objective == "Claim the Sword - done when sword_tier >= 1"

    # Prompt places OBJECTIVE and NOTES at top and removes duplicate from STATE_JSON
    up = build_user_prompt(hip.snapshot(), WakeTrigger.ROOM_ENTERED)
    assert up.startswith("OBJECTIVE: Claim the Sword - done when sword_tier >= 1\nNOTES: Enter cave at (7,7) first.")
    state_obj = json.loads(up.split("STATE_JSON:\n", 1)[1])
    assert "objective" not in state_obj
    assert "notes" not in state_obj


def test_overworld_bank_reachability_and_zora_wake_suppression() -> None:
    """Verify fair BFS reachability marks (5,5) West exit unreachable from East bank & stops Zora wake spam."""
    from loz_agent.cortex_bench import _make_obs

    # 1. Live Overworld (5,5) from East bank (0_55s_0): river bisects screen -> W is UNREACHABLE, S drops (4,9)
    sess = ZeldaSession(seed=0)
    out_55 = sess.reset(state="0_55s_0", seed=0)
    hip = Hippocampus()
    hip.observe(out_55.obs)
    snap_55 = hip.snapshot()
    assert snap_55.current_doors["W"]["open"] is False
    assert snap_55.current_doors["W"].get("unreachable") is True
    assert snap_55.current_doors["E"]["open"] is True
    assert snap_55.current_doors["S"]["open"] is True
    assert (4, 9) not in snap_55.current_doors["S"]["spans"]
    p55 = build_user_prompt(snap_55, WakeTrigger.ROOM_ENTERED)
    assert "DOORS_HERE (PASSABLE: S, E):" in p55
    assert "BLOCKED (UNREACHABLE from current bank" in p55

    # 2. Overworld Zora dive/resurface while EXIT_EDGE is active must not spam ROOM_CLEARED or repeated THREAT_APPEARED
    hip2 = Hippocampus(clear_settle_decisions=1)
    ow_doors = {"E": (True, True, False, False)}
    tr0 = hip2.observe(_make_obs(is_ow=1, col=5, row=5, sword_tier=1, doors=ow_doors, enemies=[]))
    assert tr0 == WakeTrigger.EPISODE_START
    hip2.record_plan(Intent.exit_edge("E"), tr0)
    # Zora surfaces -> allowed once
    tr1 = hip2.observe(_make_obs(is_ow=1, col=5, row=5, sword_tier=1, fresh_room=False, doors=ow_doors, enemies=[(17, 100.0, 100.0)]))
    assert tr1 == WakeTrigger.THREAT_APPEARED
    hip2.record_plan(Intent.exit_edge("E"), tr1)
    # Zora dives underwater -> must NOT wake ROOM_CLEARED during Overworld EXIT_EDGE
    tr2 = hip2.observe(_make_obs(is_ow=1, col=5, row=5, sword_tier=1, fresh_room=False, doors=ow_doors, enemies=[]))
    tr3 = hip2.observe(_make_obs(is_ow=1, col=5, row=5, sword_tier=1, fresh_room=False, doors=ow_doors, enemies=[]))
    assert tr2 is None and tr3 is None
    # Zora resurfaces a second time -> must NOT wake THREAT_APPEARED again in same screen visit
    tr4 = hip2.observe(_make_obs(is_ow=1, col=5, row=5, sword_tier=1, fresh_room=False, doors=ow_doors, enemies=[(17, 100.0, 100.0)]))
    assert tr4 is None
