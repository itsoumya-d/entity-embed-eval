"""Client-side IM sequence/dedup reconciliation and real-time Voice & Video Call QoS evaluator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

MAX_AUDIO_JITTER_MS = 30.0
MAX_VIDEO_RTT_MS = 220.0
MAX_PACKET_LOSS_PCT = 5.0


class ImSyncStorageError(RuntimeError):
    """Raised when local on-device IM persistence fails or returns an invalid result."""


@dataclass(frozen=True)
class ImMessage:
    conversation_id: str
    client_msg_id: str
    server_seq: int
    payload_bytes: int
    edited: bool = False


@dataclass(frozen=True)
class RtcCallTelemetry:
    session_id: str
    media_mode: str  # "audio_only" | "audio_video"
    rtt_ms: float
    jitter_ms: float
    packet_loss_pct: float


@dataclass(frozen=True)
class ClientSyncReport:
    conversation_id: str
    committed_count: int
    deduplicated_count: int
    reordered_count: int
    recommended_rtc_mode: str
    rtc_degraded: bool
    persisted: bool
    committed_seqs: Tuple[int, ...]


@dataclass(frozen=True)
class ImRtcEvalSummary:
    total_cases: int
    baseline_passed: int
    guarded_passed: int
    baseline_accuracy: float
    guarded_accuracy: float


def evaluate_rtc_qos(sample: RtcCallTelemetry) -> Tuple[str, bool]:
    """Select sustainable Voice/Video mode under jitter, RTT, and packet loss bounds."""
    if not isinstance(sample, RtcCallTelemetry):
        raise TypeError("sample must be an RtcCallTelemetry")
    if not sample.session_id.strip():
        raise ValueError("session_id must be non-empty")
    if sample.media_mode not in ("audio_only", "audio_video"):
        raise ValueError(f"Unsupported media_mode: {sample.media_mode!r}")
    if sample.rtt_ms < 0 or sample.jitter_ms < 0 or not (0.0 <= sample.packet_loss_pct <= 100.0):
        raise ValueError("RTT/jitter must be >= 0 and packet_loss_pct must lie in [0, 100]")

    severe_congestion = sample.jitter_ms > MAX_AUDIO_JITTER_MS or sample.packet_loss_pct > MAX_PACKET_LOSS_PCT
    video_over_budget = sample.rtt_ms > MAX_VIDEO_RTT_MS or severe_congestion
    if sample.media_mode == "audio_video" and video_over_budget:
        return "audio_only", True
    if severe_congestion:
        return "audio_only", True
    return sample.media_mode, False


def reconcile_im_and_rtc(
    conversation_id: str,
    incoming_frames: Sequence[ImMessage],
    existing_store: Sequence[ImMessage],
    rtc_sample: RtcCallTelemetry,
    store_writer: Callable[[str, Tuple[ImMessage, ...]], bool],
) -> Tuple[ClientSyncReport, Tuple[ImMessage, ...]]:
    """Reconcile out-of-order/duplicate IM messages atomically with on-device store and evaluate RTC QoS."""
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        raise ValueError("conversation_id must be a non-empty string")
    if not incoming_frames:
        raise ValueError("incoming_frames must be non-empty")
    if not callable(store_writer):
        raise TypeError("store_writer must be callable")

    by_client_id: Dict[str, ImMessage] = {}
    for msg in existing_store:
        if msg.conversation_id != conversation_id:
            raise ValueError(f"Mismatched conversation_id in existing_store: {msg.conversation_id!r}")
        by_client_id[msg.client_msg_id] = msg

    deduplicated = 0
    seen_seqs: List[int] = [m.server_seq for m in existing_store]
    reordered = 0
    last_seq = max(seen_seqs) if seen_seqs else 0

    for frame in incoming_frames:
        if frame.conversation_id != conversation_id or not frame.client_msg_id.strip():
            raise ValueError(f"Malformed ImMessage frame for {conversation_id!r}: {frame!r}")
        if frame.server_seq <= 0 or frame.payload_bytes <= 0:
            raise ValueError(f"Invalid seq/payload on frame {frame.client_msg_id!r}")
        prev = by_client_id.get(frame.client_msg_id)
        if prev is not None and not frame.edited and prev.server_seq == frame.server_seq:
            deduplicated += 1
            continue
        if frame.server_seq < last_seq:
            reordered += 1
        last_seq = max(last_seq, frame.server_seq)
        by_client_id[frame.client_msg_id] = frame

    ordered = tuple(sorted(by_client_id.values(), key=lambda m: (m.server_seq, m.client_msg_id)))
    mode, degraded = evaluate_rtc_qos(rtc_sample)

    try:
        ok = store_writer(conversation_id, ordered)
    except Exception as exc:
        raise ImSyncStorageError(f"On-device IM persistence failed for {conversation_id}: {exc}") from exc
    if ok is not True:
        raise ImSyncStorageError(f"On-device IM persistence rejected write for {conversation_id}")

    report = ClientSyncReport(
        conversation_id=conversation_id,
        committed_count=len(ordered),
        deduplicated_count=deduplicated,
        reordered_count=reordered,
        recommended_rtc_mode=mode,
        rtc_degraded=degraded,
        persisted=True,
        committed_seqs=tuple(m.server_seq for m in ordered),
    )
    return report, ordered


def run_im_rtc_eval_benchmark() -> ImRtcEvalSummary:
    """Measure naive append baseline vs reconcile_im_and_rtc across 12 fixed IM/RTC cases."""
    cases = [
        ("c1", [ImMessage("c1", "m1", 1, 64), ImMessage("c1", "m2", 2, 64)], [], RtcCallTelemetry("s1", "audio_video", 80, 12, 0.5), (1, 2), "audio_video", False),
        ("c2", [ImMessage("c2", "m2", 2, 64), ImMessage("c2", "m1", 1, 64)], [], RtcCallTelemetry("s2", "audio_video", 120, 10, 0.2), (1, 2), "audio_video", False),
        ("c3", [ImMessage("c3", "m1", 1, 64)], [ImMessage("c3", "m1", 1, 64)], RtcCallTelemetry("s3", "audio_only", 90, 15, 0.0), (1,), "audio_only", False),
        ("c4", [ImMessage("c4", "m3", 3, 64), ImMessage("c4", "m1", 1, 64)], [ImMessage("c4", "m2", 2, 64)], RtcCallTelemetry("s4", "audio_video", 260, 15, 1.0), (1, 2, 3), "audio_only", True),
        ("c5", [ImMessage("c5", "m1", 1, 64)], [], RtcCallTelemetry("s5", "audio_video", 220, 30, 5.0), (1,), "audio_video", False),
        ("c6", [ImMessage("c6", "m1", 1, 64)], [], RtcCallTelemetry("s6", "audio_video", 221, 10, 0.0), (1,), "audio_only", True),
        ("c7", [ImMessage("c7", "m1", 1, 64)], [], RtcCallTelemetry("s7", "audio_only", 100, 31, 0.5), (1,), "audio_only", True),
        ("c8", [ImMessage("c8", "m1", 1, 64)], [], RtcCallTelemetry("c8", "audio_video", 100, 12, 5.1), (1,), "audio_only", True),
        ("c9", [ImMessage("c9", "m2", 2, 64), ImMessage("c9", "m2", 2, 64)], [], RtcCallTelemetry("s9", "audio_only", 50, 5, 0.0), (2,), "audio_only", False),
        ("c10", [ImMessage("c10", "m2", 2, 96, edited=True)], [ImMessage("c10", "m2", 2, 64)], RtcCallTelemetry("s10", "audio_video", 140, 20, 1.0), (2,), "audio_video", False),
        ("c11", [ImMessage("c11", "m5", 5, 32), ImMessage("c11", "m4", 4, 32)], [ImMessage("c11", "m1", 1, 32)], RtcCallTelemetry("s11", "audio_video", 190, 25, 2.0), (1, 4, 5), "audio_video", False),
        ("c12", [ImMessage("c12", "m1", 1, 128)], [], RtcCallTelemetry("s12", "audio_video", 300, 45, 9.0), (1,), "audio_only", True),
    ]
    baseline_ok = 0
    guarded_ok = 0
    for cid, inc, cur, rtc, exp_seqs, exp_mode, exp_deg in cases:
        naive_seqs = tuple(m.server_seq for m in [*cur, *inc])
        if naive_seqs == exp_seqs and rtc.media_mode == exp_mode and not exp_deg:
            baseline_ok += 1
        rep, _ = reconcile_im_and_rtc(cid, inc, cur, rtc, lambda _c, _m: True)
        if rep.committed_seqs == exp_seqs and rep.recommended_rtc_mode == exp_mode and rep.rtc_degraded == exp_deg:
            guarded_ok += 1
    n = len(cases)
    return ImRtcEvalSummary(n, baseline_ok, guarded_ok, round(baseline_ok / n, 4), round(guarded_ok / n, 4))


if __name__ == "__main__":
    s = run_im_rtc_eval_benchmark()
    print(f"im_rtc_eval: baseline={s.baseline_passed}/{s.total_cases} ({s.baseline_accuracy}) -> guarded={s.guarded_passed}/{s.total_cases} ({s.guarded_accuracy})")
