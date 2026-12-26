"""Unit and integration tests for transcript recording, deterministic verification, and the HTTP viewer."""
from __future__ import annotations

import io
import json
from pathlib import Path
import threading
import urllib.request
import wave
import zlib

import numpy as np
import pytest

from loz_harness._native_loader import load_native
from loz_harness.baselines import make_baseline
from loz_harness.constants import FRAME_HEIGHT, FRAME_WIDTH, MOVE_E, MOVE_N, WEAPON_NONE, WEAPON_SWORD_A
from loz_harness.env import LozEnv
from loz_harness.intent import Intent
from loz_harness.replay import (
    TelemetryRecorder,
    load_transcript,
    replay_transcript,
    save_transcript,
    verify,
)
from loz_harness.scenario import goal0_sanity_scenario
from loz_harness.task import ScenarioTask
from loz_harness.vec_env import LozVecEnv
from loz_harness.viewer import compile_playback, start_viewer_server


def _require_valid_rom() -> None:
    try:
        native = load_native()
        native.Game(seed=0, render=False, look_ahead=False, route=None)
    except Exception as exc:
        pytest.skip(f"Live NES ROM unavailable: {exc}")


def test_telemetry_recorder_emits_viewer_compatible_cortex_and_hippocampus_events() -> None:
    rec = TelemetryRecorder(cortex_name="gemma4:26b", cerebellum_name="controlnet_v1")
    rec.record_hippocampus(
        frame=0,
        decision=0,
        op="room_entered",
        level=1,
        room=(3, 5),
        summary="Entered L1 0x53 (5 Stalfos, uncleared)",
        data={"cleared": False},
    )
    rec.record_cortex(
        frame=0,
        decision=0,
        trigger="ROOM_ENTERED",
        level=1,
        room=(3, 5),
        intent=Intent.combat(),
        label="Clear 5 Stalfos for hidden key",
        reason="1:0x53 drops a key only after all enemies die",
        thinking="Doors W/E are open, but skipping 0x53 starves us of keys later.",
        notes="Clear all L1 Stalfos rooms first before opening locked doors.",
        raw='{"action":"combat","reason":"need key drop"}',
        llm={"model": "gemma4:26b", "latency_ms": 380, "completion_tokens": 42},
    )
    rec.record_cortex(
        frame=120,
        decision=30,
        trigger="ROOM_CLEARED",
        level=1,
        room=(3, 5),
        intent=Intent.exit_edge("W"),
        label="Exit West to 1:0x52",
        reason="Key collected; advance west",
    )

    tel = rec.to_dict()
    assert tel is not None
    assert tel["cortex"] == "gemma4:26b"
    assert tel["cerebellum"] == "controlnet_v1"
    assert len(tel["events"]) == 3
    assert tel["events"][0]["source"] == "hippocampus"
    assert tel["events"][1]["source"] == "cortex"
    assert tel["events"][1]["thinking"].startswith("Doors W/E")
    assert tel["events"][1]["notes"].startswith("Clear all L1")
    assert tel["events"][2]["intent"]["mode"] == "EXIT_EDGE"
    assert tel["events"][2]["intent"]["direction"] == "W"


@pytest.mark.integration
def test_record_save_and_deterministically_verify_single_and_vec_envs(tmp_path: Path) -> None:
    _require_valid_rom()

    # 1. Single LozEnv recording with attached Cortex/Hippocampus telemetry
    sc = goal0_sanity_scenario("1_53s_0", max_decisions=20)
    env = LozEnv(ScenarioTask(sc), record=True)
    rec = TelemetryRecorder(cortex_name="demo_cortex", cerebellum_name="scripted")
    try:
        obs, _ = env.reset(seed=77)
        rec.record_hippocampus(frame=0, decision=0, op="room_entered", level=1, room=(3, 5), summary="Entered 1:0x53")
        rec.record_cortex(
            frame=0,
            decision=0,
            trigger="EPISODE_START",
            level=1,
            room=(3, 5),
            intent=Intent.combat(),
            label="Engage Stalfos",
            reason="Clear room",
            thinking="Walk North out of South doorway, then swing sword.",
        )
        for step_idx in range(25):
            act = [MOVE_N, WEAPON_NONE] if step_idx < 4 else [MOVE_E, WEAPON_SWORD_A]
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                break
        saved_path = env.save_transcript(tmp_path / "single.json", policy_name="test_script", telemetry=rec.to_dict())
    finally:
        env.close()

    loaded = load_transcript(saved_path)
    assert loaded["format"] == 1
    assert loaded["telemetry"]["cortex"] == "demo_cortex"
    assert len(loaded["telemetry"]["events"]) == 2
    verdict = verify(saved_path)
    assert verdict["ok"] is True
    assert verdict["signature"] == loaded["signature"]

    # 2. Multi-worker LozVecEnv recording -> deterministic verify
    vec = LozVecEnv(num_envs=2, task=ScenarioTask(goal0_sanity_scenario("1_53s_0", max_decisions=12)), workers=2, record=True, seed=55)
    pol = make_baseline("uniform")
    pol.reset(2, seed=55)
    try:
        obs, _ = vec.reset(seed=55)
        for _ in range(15):
            obs, _, term, trunc, info = vec.step(pol.act(obs))
            if np.any(info["_result"]):
                idx = int(np.flatnonzero(info["_result"])[0])
                vec_path = vec.save_transcript(idx, tmp_path / "vec.json", policy_name="uniform")
                break
    finally:
        vec.close()

    vec_verdict = verify(vec_path)
    assert vec_verdict["ok"] is True


@pytest.mark.integration
def test_compile_playback_is_pixel_lossless_and_viewer_http_api_serves_it(tmp_path: Path) -> None:
    _require_valid_rom()

    sc = goal0_sanity_scenario("1_53s_0", max_decisions=8)
    env = LozEnv(ScenarioTask(sc), record=True)
    rec = TelemetryRecorder(cortex_name="demo_cortex", cerebellum_name="demo_cereb")
    rec.record_cortex(
        frame=0,
        decision=0,
        trigger="ROOM_ENTERED",
        level=1,
        room=(3, 5),
        intent=Intent.goto_point(128.0, 120.0),
        label="Center of 1:0x53",
        reason="Move out of doorway",
        thinking="Stepping north out of doorway band.",
    )
    try:
        env.reset(seed=19)
        for i in range(8):
            _, _, term, trunc, _ = env.step([MOVE_N, WEAPON_NONE if i < 4 else WEAPON_SWORD_A])
            if term or trunc:
                break
        t_path = env.save_transcript(tmp_path / "replay_demo.json", policy_name="demo", telemetry=rec.to_dict())
    finally:
        env.close()

    transcript = load_transcript(t_path)

    # Capture ground-truth rendered frames and compare against decoded palette-XOR-zlib playback
    truth_frames: list[np.ndarray] = []
    replay_transcript(transcript, render=True, on_frame=lambda rgb, _m: truth_frames.append(rgb.copy()) if rgb is not None else None)
    pb = compile_playback(transcript)
    assert pb.verdict["ok"] is True
    assert pb.num_frames == len(truth_frames)
    assert pb.audio_wav is not None and pb.audio_wav[:4] == b"RIFF"
    with wave.open(io.BytesIO(pb.audio_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        assert pcm.size > 0 and int(np.abs(pcm).max()) > 100  # non-silent authentic NES APU audio!

    # Decode palette-XOR-zlib exactly as viewer.js does
    raw_idx = np.frombuffer(zlib.decompress(pb.frames_zlib), dtype=np.uint8).reshape(pb.num_frames, FRAME_HEIGHT, FRAME_WIDTH).copy()
    for f in range(1, pb.num_frames):
        raw_idx[f] ^= raw_idx[f - 1]
    pal = np.array(pb.palette, dtype=np.uint8).reshape(-1, 3)
    decoded_rgb = pal[raw_idx]
    np.testing.assert_array_equal(decoded_rgb, np.stack(truth_frames, axis=0))

    # Exercise live HTTP server endpoints
    srv, port = start_viewer_server([tmp_path], host="127.0.0.1", port=18765)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "The Learning of Zelda" in html
            assert "trace-feed" in html

        with urllib.request.urlopen(f"{base}/api/info") as r:
            info = json.loads(r.read().decode("utf-8"))
        assert len(info["transcripts"]) == 1
        tid = info["transcripts"][0]["id"]
        assert info["transcripts"][0]["hasTelemetry"] is True

        with urllib.request.urlopen(f"{base}/api/transcripts/{tid}/playback") as r:
            pb_json = json.loads(r.read().decode("utf-8"))
        assert pb_json["num_frames"] == pb.num_frames
        assert pb_json["verdict"]["ok"] is True
        assert pb_json["has_audio"] is True

        with urllib.request.urlopen(f"{base}/api/playback/{pb_json['playback_id']}/frames.zlib") as r:
            blob = r.read()
        assert blob == pb.frames_zlib

        with urllib.request.urlopen(f"{base}/api/playback/{pb_json['playback_id']}/audio.wav") as r:
            assert r.headers.get("Content-Type") == "audio/wav"
            wav_blob = r.read()
        assert wav_blob == pb.audio_wav

        # Also test POST /api/playback (drag-and-drop flow)
        req = urllib.request.Request(
            f"{base}/api/playback",
            data=t_path.read_bytes(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            post_pb = json.loads(r.read().decode("utf-8"))
        assert post_pb["num_frames"] == pb.num_frames
        assert post_pb["verdict"]["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)
