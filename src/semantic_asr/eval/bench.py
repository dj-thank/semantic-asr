"""Cost of a transcriber on real recordings: per-stage time, real-time factor, memory.

Accuracy is measured elsewhere in this package; this module only times a
:class:`~semantic_asr.transcriber.Transcriber` you construct and pass in (it
never loads a model itself). Use recordings of fixed lengths, e.g. 1, 10 and
60 minutes, so runs are comparable across engines and machines. Wall-clock
numbers depend on the machine and load: report them with the machine, and
never compare runs taken on different machines.
"""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

__all__ = ["BENCH_SCHEMA", "STAGES", "benchmark", "peak_memory"]

BENCH_SCHEMA = "semantic-asr-bench-v1"
STAGES = ("prepareMs", "vadMs", "decodeMs", "secondEngineMs", "normalizeMs", "totalMs")


def _percentile(values: list[float], q: float) -> float | None:
    from ..transcriber import percentile

    return percentile(values, q)


def peak_memory() -> dict[str, Any]:
    """Process peak resident memory and, when torch is already loaded, peak CUDA memory.

    Peak RSS is the high-water mark of the whole process, not of one call. CUDA
    memory is read only if ``torch`` was already imported by an engine.
    """

    result: dict[str, Any] = {"peakRssMiB": None, "peakCudaMiB": None}
    try:
        import resource
    except ImportError:  # Windows
        resource = None  # type: ignore[assignment]
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        result["peakRssMiB"] = round(peak / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                result["peakCudaMiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        except Exception:  # pragma: no cover - depends on the CUDA runtime
            result["peakCudaMiB"] = None
    return result


def benchmark(
    transcriber: Any,
    recordings: Iterable[str | os.PathLike[str]],
    *,
    repeats: int = 1,
    warmup: bool = True,
    label: str | None = None,
    transcribe: Callable[[Any, Path], Any] | None = None,
) -> dict[str, Any]:
    """Time ``transcriber.transcribe`` on each recording ``repeats`` times.

    The first call on the first recording is a warm-up (model load, kernel
    compilation) and is reported separately when ``warmup`` is true. Returns a
    JSON-safe report: per-run stage times, the real-time factor (wall-clock
    time divided by audio duration; below 1 is faster than real time), p50 /
    p95 run and window-decode latency, and peak memory.
    """

    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    paths = [Path(path) for path in recordings]
    if not paths:
        raise ValueError("at least one recording is required")
    run = transcribe or (lambda engine, path: engine.transcribe(path))

    warmup_row = None
    if warmup:
        warmup_row = _row(run(transcriber, paths[0]), paths[0], repeat=-1)
    rows = [
        _row(run(transcriber, path), path, repeat=repeat)
        for path in paths
        for repeat in range(repeats)
    ]
    window_decodes = [value for row in rows for value in row.pop("_windowDecodeMs")]
    if warmup_row is not None:
        warmup_row.pop("_windowDecodeMs")
    audio_ms = sum(row["durationMs"] for row in rows)
    total_ms = sum(row["timing"]["totalMs"] for row in rows)
    first = rows[0]
    return {
        "schema": BENCH_SCHEMA,
        "label": label,
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpuCount": os.cpu_count(),
        },
        "engine": first["engine"],
        "engineDigest": first["engineDigest"],
        "settings": first["settings"],
        "repeats": repeats,
        "warmup": warmup_row,
        "runs": rows,
        "summary": {
            "audioMs": audio_ms,
            "totalMs": round(total_ms, 3),
            "realTimeFactor": total_ms / audio_ms,
            "stageMs": {
                stage: round(sum(row["timing"][stage] for row in rows), 3) for stage in STAGES
            },
            "runP50Ms": _percentile([row["timing"]["totalMs"] for row in rows], 50),
            "runP95Ms": _percentile([row["timing"]["totalMs"] for row in rows], 95),
            "windowDecodeP50Ms": _percentile(window_decodes, 50),
            "windowDecodeP95Ms": _percentile(window_decodes, 95),
            "windowCount": len(window_decodes),
        },
        "memory": peak_memory(),
    }


def _row(result: Any, path: Path, *, repeat: int) -> dict[str, Any]:
    diagnostics = result.diagnostics
    timing = diagnostics["timing"]
    return {
        "recording": path.name,
        "repeat": repeat,
        "durationMs": result.duration_ms,
        "engine": diagnostics["engine"]["engine"],
        "engineDigest": diagnostics["engineDigest"],
        "settings": diagnostics["settings"],
        "windowCount": diagnostics["windowCount"],
        "provisionalWindowCount": diagnostics["provisionalWindowCount"],
        "timing": {key: timing[key] for key in (*STAGES, "realTimeFactor")},
        "_windowDecodeMs": [segment.diagnostics["decodeMs"] for segment in result.segments],
    }
