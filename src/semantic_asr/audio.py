"""Sample-preserving audio input and bounded reads for native Whisper WAV files.

Only mono, 16 kHz, signed 16-bit PCM takes the seek fast path. All other encodings
use the caller's decoder, preserving its resampling/downmixing behavior.
"""

from __future__ import annotations

import contextlib
import os
import wave
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any


def require_integer(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def validate_audio_span(start_ms: int | None, end_ms: int | None) -> None:
    start = 0 if start_ms is None else require_integer(start_ms, name="start_ms")
    if end_ms is not None:
        require_integer(end_ms, name="end_ms", minimum=1)
        if end_ms <= start:
            raise ValueError("end_ms must be greater than start_ms")


def pcm_to_float32(audio: Any, np: Any) -> Any:
    """Normalize integer PCM before conversion or downmixing; never infer a gain.

    Signed integers use their full negative range; uint8 uses the WAV midpoint.
    Other unsigned, boolean, complex and object arrays have no supported PCM
    interpretation and fail rather than silently corrupting the recording.
    """
    array = np.asarray(audio)
    if array.dtype.kind == "i":
        scale = float(2 ** (array.dtype.itemsize * 8 - 1))
        return array.astype(np.float32) / scale
    if array.dtype.kind == "u" and array.dtype.itemsize == 1:
        return (array.astype(np.float32) - 128.0) / 128.0
    if array.dtype.kind == "f":
        return array.astype(np.float32)
    raise TypeError("audio must be floating point, signed integer PCM, or unsigned 8-bit PCM")


def decode_audio_window(
    path: str | os.PathLike[str],
    *,
    start_ms: int | None = None,
    end_ms: int | None = None,
    decoder: Callable[..., Any],
) -> Any:
    """Read exactly the requested samples without re-decoding an entire PCM file.

    Returns the same float32 scaling as faster-whisper's signed-16-bit decoder.
    No process-global cache, mutable model state, or unbounded waveform retention
    is introduced. A malformed/truncated native payload is an error, not padding.
    """
    import numpy as np

    validate_audio_span(start_ms, end_ms)
    start = (start_ms or 0) * 16
    stop = None if end_ms is None else end_ms * 16
    with ExitStack() as stack:
        try:
            stream = stack.enter_context(wave.open(os.fspath(path), "rb"))
        except (OSError, EOFError, wave.Error):
            stream = None
        if stream is not None:
            native = (
                stream.getframerate() == 16_000
                and stream.getnchannels() == 1
                and stream.getsampwidth() == 2
                and stream.getcomptype() == "NONE"
            )
            if native:
                total = stream.getnframes()
                first = min(start, total)
                last = total if stop is None else min(stop, total)
                count = max(0, last - first)
                stream.setpos(first)
                payload = stream.readframes(count)
                if len(payload) != count * 2:
                    raise ValueError("truncated native PCM audio window")
                return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    waveform = decoder(os.fspath(path), sampling_rate=16_000)
    return waveform[start:stop]


# --- v1 audio preparation -------------------------------------------------------------

SAMPLE_RATE = 16_000


def is_native_wav(path: str | os.PathLike[str]) -> bool:
    """True for an uncompressed mono 16 kHz signed 16-bit WAV file."""

    try:
        with wave.open(os.fspath(path), "rb") as stream:
            return (
                stream.getframerate() == SAMPLE_RATE
                and stream.getnchannels() == 1
                and stream.getsampwidth() == 2
                and stream.getcomptype() == "NONE"
            )
    except (OSError, EOFError, wave.Error):
        return False


def read_pcm16_window(
    path: str | os.PathLike[str],
    *,
    start_ms: int = 0,
    end_ms: int | None = None,
) -> Any:
    """Float32 samples of one span of a native WAV file; anything else is an error.

    Every engine reads its window through this one function, so all engines see
    byte-identical audio. Conversion happens once, in :func:`prepare_audio`.
    """

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("audio must be prepared as mono 16 kHz PCM16 WAV first")

    return decode_audio_window(path, start_ms=start_ms, end_ms=end_ms, decoder=refuse)


def sha256_file(path: str | os.PathLike[str]) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(os.fspath(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wav_duration_ms(path: str | os.PathLike[str]) -> int:
    with wave.open(os.fspath(path), "rb") as stream:
        frames = stream.getnframes()
        if frames == 0:
            raise ValueError("audio recording is empty")
        return max(1, round(frames * 1000 / stream.getframerate()))


class PreparedAudio:
    """A recording ready for windowed decoding.

    ``path`` is a mono 16 kHz PCM16 WAV file. ``source_sha256`` identifies the
    caller's input: the original file bytes, or the materialised WAV for arrays.
    ``conversion`` records how the WAV was produced (``None`` when the input was
    already native).
    """

    __slots__ = ("conversion", "duration_ms", "path", "source_name", "source_sha256", "_owned")

    def __init__(
        self,
        *,
        path: str,
        source_name: str,
        source_sha256: str,
        duration_ms: int,
        conversion: str | None,
        owned: bool,
    ) -> None:
        self.path = path
        self.source_name = source_name
        self.source_sha256 = source_sha256
        self.duration_ms = duration_ms
        self.conversion = conversion
        self._owned = owned

    def cleanup(self) -> None:
        if self._owned:
            with contextlib.suppress(OSError):
                os.unlink(self.path)
            self._owned = False

    def __enter__(self) -> PreparedAudio:
        return self

    def __exit__(self, *exc: object) -> None:
        self.cleanup()


def _temporary_wav() -> str:
    import tempfile

    descriptor, name = tempfile.mkstemp(prefix="semantic-asr-", suffix=".wav")
    os.close(descriptor)
    return name


def _write_pcm16(path: str, samples: Any) -> None:
    import numpy as np

    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = np.clip(np.rint(clipped * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(pcm.tobytes())


def mono_float32(audio: Any) -> Any:
    """Mono float32 from a 1-D array or a 2-D array with one identifiable channel axis."""

    import numpy as np

    array = pcm_to_float32(audio, np)
    if array.ndim == 2:
        first, second = (int(value) for value in array.shape)
        if first == 1:
            channel_axis = 0
        elif second == 1:
            channel_axis = 1
        else:
            candidates = [
                axis
                for axis, size in enumerate((first, second))
                if size <= 8 and size < (second, first)[axis]
            ]
            if len(candidates) != 1:
                raise ValueError(
                    "2-D audio must have one identifiable channel axis with at most 8 channels"
                )
            channel_axis = candidates[0]
        array = array.mean(axis=channel_axis)
    elif array.ndim != 1:
        raise ValueError("audio array must be one-dimensional or a 2-D samples/channels array")
    array = np.asarray(array, dtype=np.float32).reshape(-1)
    if array.size == 0:
        raise ValueError("audio array is empty")
    if not bool(np.isfinite(array).all()):
        raise ValueError("audio array contains NaN or infinity")
    return array


def _convert_with_ffmpeg(source: str, target: str) -> bool:
    import shutil
    import subprocess

    executable = shutil.which("ffmpeg")
    if executable is None:
        return False
    subprocess.run(
        [
            executable,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            source,
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            target,
        ],
        check=True,
        capture_output=True,
        timeout=3600,
    )
    return True


def _convert_with_pyav(source: str, target: str) -> bool:
    try:
        from faster_whisper.audio import decode_audio
    except ImportError:
        return False
    _write_pcm16(target, decode_audio(source, sampling_rate=SAMPLE_RATE))
    return True


def prepare_audio(audio: Any, *, sample_rate: int = SAMPLE_RATE) -> PreparedAudio:
    """Return a native WAV for a path or a 16 kHz array, converting at most once.

    Native WAV files are used in place. Other files are converted with the
    ``ffmpeg`` executable when present, else with PyAV through faster-whisper;
    without either the call fails instead of guessing a decoder.
    """

    require_integer(sample_rate, name="sample_rate", minimum=1)
    if isinstance(audio, (str, os.PathLike)):
        source = os.path.abspath(os.path.expanduser(os.fspath(audio)))
        if not os.path.isfile(source):
            raise FileNotFoundError(source)
        name = os.path.basename(source)
        digest = sha256_file(source)
        if is_native_wav(source):
            return PreparedAudio(
                path=source,
                source_name=name,
                source_sha256=digest,
                duration_ms=wav_duration_ms(source),
                conversion=None,
                owned=False,
            )
        target = _temporary_wav()
        try:
            if _convert_with_ffmpeg(source, target):
                conversion = "ffmpeg:mono:16000:pcm_s16le"
            elif _convert_with_pyav(source, target):
                conversion = "pyav:mono:16000:pcm_s16le"
            else:
                raise RuntimeError(
                    "converting non-WAV or non-16 kHz audio needs ffmpeg on PATH or the "
                    "'asr' extra (PyAV); or pass a mono 16 kHz PCM16 WAV file"
                )
            duration = wav_duration_ms(target)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(target)
            raise
        return PreparedAudio(
            path=target,
            source_name=name,
            source_sha256=digest,
            duration_ms=duration,
            conversion=conversion,
            owned=True,
        )
    if sample_rate != SAMPLE_RATE:
        raise ValueError("array audio must already be sampled at 16000 Hz")
    try:
        import numpy  # noqa: F401
    except ImportError as exc:
        raise TypeError("array audio input requires numpy; pass a file path instead") from exc
    samples = mono_float32(audio)
    target = _temporary_wav()
    try:
        _write_pcm16(target, samples)
        digest = sha256_file(target)
        duration = wav_duration_ms(target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(target)
        raise
    return PreparedAudio(
        path=target,
        source_name=os.path.basename(target),
        source_sha256=digest,
        duration_ms=duration,
        conversion="array:mono:16000:pcm_s16le",
        owned=True,
    )
