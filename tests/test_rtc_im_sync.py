"""Tests for client-side IM sequence/dedup reconciliation and real-time Voice & Video QoS."""
from __future__ import annotations

import pytest

from entity_embed_eval.rtc_im_sync import (
    ImMessage,
    ImSyncStorageError,
    RtcCallTelemetry,
    evaluate_rtc_qos,
    reconcile_im_and_rtc,
    run_im_rtc_eval_benchmark,
)


def test_reconciles_out_of_order_and_duplicate_im_frames_cleanly() -> None:
    saved: dict[str, tuple[ImMessage, ...]] = {}

    def writer(cid: str, msgs: tuple[ImMessage, ...]) -> bool:
        saved[cid] = msgs
        return True

    report, ordered = reconcile_im_and_rtc(
        "conv-chat-1",
        [ImMessage("conv-chat-1", "m3", 3, 128), ImMessage("conv-chat-1", "m1", 1, 64), ImMessage("conv-chat-1", "m2", 2, 96)],
        [ImMessage("conv-chat-1", "m1", 1, 64)],
        RtcCallTelemetry("call-1", "audio_video", rtt_ms=95.0, jitter_ms=12.0, packet_loss_pct=0.5),
        writer,
    )
    assert report.persisted is True
    assert report.committed_count == 3
    assert report.deduplicated_count == 1
    assert report.reordered_count == 1
    assert report.committed_seqs == (1, 2, 3)
    assert report.recommended_rtc_mode == "audio_video"
    assert report.rtc_degraded is False
    assert [m.client_msg_id for m in saved["conv-chat-1"]] == ["m1", "m2", "m3"]


def test_rejects_empty_and_malformed_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        reconcile_im_and_rtc("conv-1", [], [], RtcCallTelemetry("s1", "audio_only", 50, 5, 0.0), lambda _c, _m: True)

    with pytest.raises(ValueError, match="Malformed"):
        reconcile_im_and_rtc(
            "conv-1",
            [ImMessage("other-conv", "m1", 1, 64)],
            [],
            RtcCallTelemetry("s1", "audio_only", 50, 5, 0.0),
            lambda _c, _m: True,
        )

    with pytest.raises(ValueError, match="Unsupported media_mode"):
        evaluate_rtc_qos(RtcCallTelemetry("s1", "hologram", 50, 5, 0.0))


def test_enforces_exact_rtc_rtt_jitter_and_loss_boundaries() -> None:
    mode_ok, deg_ok = evaluate_rtc_qos(RtcCallTelemetry("s-bound", "audio_video", rtt_ms=220.0, jitter_ms=30.0, packet_loss_pct=5.0))
    assert (mode_ok, deg_ok) == ("audio_video", False)

    mode_rtt, deg_rtt = evaluate_rtc_qos(RtcCallTelemetry("s-rtt", "audio_video", rtt_ms=220.1, jitter_ms=10.0, packet_loss_pct=0.0))
    assert (mode_rtt, deg_rtt) == ("audio_only", True)

    mode_jit, deg_jit = evaluate_rtc_qos(RtcCallTelemetry("s-jit", "audio_only", rtt_ms=80.0, jitter_ms=30.1, packet_loss_pct=0.0))
    assert (mode_jit, deg_jit) == ("audio_only", True)


def test_fails_loudly_when_on_device_storage_fails_or_rejects() -> None:
    frames = [ImMessage("conv-err", "m1", 1, 64)]
    rtc = RtcCallTelemetry("s-err", "audio_only", 50, 5, 0.0)

    def broken_sqlite(_cid: str, _msgs: tuple[ImMessage, ...]) -> bool:
        raise OSError("sqlite disk I/O error")

    with pytest.raises(ImSyncStorageError, match="sqlite disk I/O error"):
        reconcile_im_and_rtc("conv-err", frames, [], rtc, broken_sqlite)

    with pytest.raises(ImSyncStorageError, match="rejected write"):
        reconcile_im_and_rtc("conv-err", frames, [], rtc, lambda _c, _m: False)


def test_committed_messages_invariant_strictly_sorted_and_unique() -> None:
    frames = [
        ImMessage("conv-inv", "a", 10, 32),
        ImMessage("conv-inv", "b", 2, 32),
        ImMessage("conv-inv", "a", 10, 32),
        ImMessage("conv-inv", "c", 7, 32),
    ]
    report, ordered = reconcile_im_and_rtc(
        "conv-inv", frames, [], RtcCallTelemetry("s-inv", "audio_video", 60, 8, 0.1), lambda _c, _m: True
    )
    seqs = [m.server_seq for m in ordered]
    cids = [m.client_msg_id for m in ordered]
    assert seqs == sorted(seqs)
    assert len(cids) == len(set(cids))
    assert report.committed_seqs == (2, 7, 10)


def test_im_rtc_eval_benchmark_lifts_baseline_to_full_pass() -> None:
    summary = run_im_rtc_eval_benchmark()
    assert summary.total_cases == 12
    assert summary.baseline_passed == 2
    assert summary.guarded_passed == 12
    assert summary.guarded_accuracy == 1.0
