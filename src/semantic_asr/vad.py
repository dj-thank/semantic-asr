"""Voice activity detection: which parts of a recording are sent to an engine.

Without a detector the whole recording is decoded, as in v0.2. With one, only
speech regions are windowed; non-speech time is recorded as evidence that no
engine output was requested there, which is the cheapest guard against
hallucinated text on silence, noise or music.

:class:`EnergyVAD` is a dependency-light baseline (NumPy only). It is not
robust to loud noise or music; a neural detector can be plugged in through the
:class:`VoiceActivityDetector` protocol. Whether VAD becomes a default is
decided by the evaluation's non-speech hallucination rate, not here.
"""

from __future__ import annotations

import math
import wave
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

__all__ = ["EnergyVAD", "VoiceActivityDetector", "merge_regions"]


@runtime_checkable
class VoiceActivityDetector(Protocol):
    @property
    def identity(self) -> Mapping[str, Any]: ...

    def speech_regions(self, path: str, duration_ms: int) -> list[tuple[int, int]]: ...


def merge_regions(
    regions: list[tuple[int, int]], *, duration_ms: int, padding_ms: int = 0, gap_ms: int = 0
) -> list[tuple[int, int]]:
    """Pad, clip to the recording and merge regions closer than ``gap_ms``."""

    padded = sorted(
        (max(0, start - padding_ms), min(duration_ms, end + padding_ms))
        for start, end in regions
        if end > start
    )
    merged: list[tuple[int, int]] = []
    for start, end in padded:
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + gap_ms:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


@dataclass(frozen=True, slots=True)
class EnergyVAD:
    """Frame RMS above ``threshold_dbfs`` is speech; short gaps and blips are smoothed."""

    frame_ms: int = 30
    threshold_dbfs: float = -45.0
    min_speech_ms: int = 200
    min_silence_ms: int = 500
    padding_ms: int = 300

    def __post_init__(self) -> None:
        if self.frame_ms < 10 or self.min_speech_ms < 0 or self.min_silence_ms < 0:
            raise ValueError("invalid VAD timing")
        if self.padding_ms < 0 or not math.isfinite(self.threshold_dbfs):
            raise ValueError("invalid VAD padding or threshold")

    @property
    def identity(self) -> dict[str, Any]:
        return {"detector": "energy-vad-v1", **asdict(self)}

    def speech_regions(self, path: str, duration_ms: int) -> list[tuple[int, int]]:
        import numpy as np

        with wave.open(path, "rb") as stream:
            if (
                stream.getframerate() != 16_000
                or stream.getnchannels() != 1
                or stream.getsampwidth() != 2
            ):
                raise ValueError("EnergyVAD reads prepared mono 16 kHz PCM16 WAV")
            frame = 16 * self.frame_ms
            loud: list[bool] = []
            while True:
                payload = stream.readframes(frame * 1024)
                if not payload:
                    break
                samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
                usable = len(samples) // frame * frame
                if usable:
                    blocks = samples[:usable].reshape(-1, frame)
                    rms = np.sqrt(np.mean(blocks * blocks, axis=1)) + 1e-12
                    loud.extend((20 * np.log10(rms) > self.threshold_dbfs).tolist())
                if usable < len(samples):
                    tail = samples[usable:]
                    rms = float(np.sqrt(np.mean(tail * tail))) + 1e-12
                    loud.append(20 * math.log10(rms) > self.threshold_dbfs)
        regions: list[tuple[int, int]] = []
        start: int | None = None
        for index, active in enumerate([*loud, False]):
            if active and start is None:
                start = index
            elif not active and start is not None:
                regions.append((start * self.frame_ms, index * self.frame_ms))
                start = None
        regions = merge_regions(regions, duration_ms=duration_ms, gap_ms=self.min_silence_ms)
        regions = [(s, e) for s, e in regions if e - s >= self.min_speech_ms]
        return merge_regions(regions, duration_ms=duration_ms, padding_ms=self.padding_ms)
