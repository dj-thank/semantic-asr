"""``semantic-asr``: run, eval, engines, demo and rights.

Each subcommand imports what it needs only after it is chosen, so ``--help``
and ``engines`` never load an engine runtime or a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

__all__ = ["build_parser", "main"]

RIGHTS_OPERATIONS = (
    "train",
    "evaluate",
    "derive_features",
    "publish_text",
    "publish_features",
    "publish_weights",
    "redistribute_audio",
    "redistribute_raw",
    "export_speaker_id",
)


def _emit(payload: Any, output: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _split_terms(value: str | None) -> tuple[str, ...]:
    text = str(value or "").replace("、", ",")
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _engine_options(args: argparse.Namespace) -> dict[str, Any]:
    options = {
        "model": args.model,
        "revision": args.revision,
        "artifact_sha256": args.artifact_sha256,
    }
    return {key: value for key, value in options.items() if value is not None}


def _add_engine_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", default="cpu-ja-v1", help="runtime profile (see `engines`)")
    parser.add_argument("--model", default=None, help="Hub id or local model directory")
    parser.add_argument("--revision", default=None, help="exact Hub commit for --model")
    parser.add_argument(
        "--artifact-sha256", default=None, help="SHA-256 of a local model directory"
    )


def command_run(args: argparse.Namespace) -> int:
    from .api import load_transcriber, transcribe

    formats = None if args.formats == "all" else set(_split_terms(args.formats))

    def progress(message: str) -> None:
        if not args.quiet:
            print(f"[semantic-asr] {message}", file=sys.stderr, flush=True)

    progress(f"loading profile {args.profile}")
    transcriber = load_transcriber(args.profile, **_engine_options(args))
    result = transcribe(
        args.audio,
        profile=args.profile,
        language=args.language,
        hotwords=_split_terms(args.hotwords),
        initial_prompt=args.initial_prompt,
        catalog=args.catalog,
        context_query=args.context_query,
        context_limit=args.context_limit,
        context_min_score=args.context_min_score,
        context_tags=tuple(args.context_tag),
        on_progress=progress,
        transcriber=transcriber,
    )
    outputs = result.write(args.output_dir, overwrite=args.overwrite, formats=formats)
    _emit(
        {
            "status": "ok",
            "profile": args.profile,
            "durationMs": result.duration_ms,
            "segments": len(result.segments),
            "provisionalSegments": result.provisional_segment_count,
            "evidenceSha256": result.evidence_sha256,
            "realTimeFactor": result.diagnostics["timing"]["realTimeFactor"],
            "outputs": {name: str(Path(path)) for name, path in outputs.items()},
        },
        None,
    )
    return 0


def command_engines(args: argparse.Namespace) -> int:
    from .engines.registry import engine_status
    from .profiles import PROFILES

    engines = engine_status()
    profiles = [
        {
            "name": profile.name,
            "engine": profile.engine,
            "model": profile.model,
            "pinned": profile.model_revision is not None,
            "device": profile.device,
            "description": profile.description,
        }
        for profile in PROFILES.values()
    ]
    if args.json:
        _emit({"engines": engines, "profiles": profiles}, None)
        return 0
    print("engines:")
    for row in engines:
        state = "ready" if row["available"] else f"pip install 'semantic-asr[{row['extra']}]'"
        flags = [
            flag
            for flag, on in (("gpu", row["gpuRequired"]), ("local-only", row["localArtifactOnly"]))
            if on
        ]
        suffix = f" ({', '.join(flags)})" if flags else ""
        print(f"  {row['engine']:<15} {state}{suffix}")
    print("profiles:")
    for profile in profiles:
        print(f"  {profile['name']:<25} {profile['engine']:<15} {profile['model']}")
    return 0


def command_eval_report(args: argparse.Namespace) -> int:
    from .eval.report import evaluate_rows, format_summary, load_rows

    report = evaluate_rows(
        load_rows(args.rows),
        baseline=args.baseline,
        iterations=args.iterations,
        seed=args.seed,
    )
    if args.output:
        _emit(report, args.output)
    print(format_summary(report))
    return 0


def command_eval_bench(args: argparse.Namespace) -> int:
    from .api import load_transcriber
    from .eval.bench import benchmark

    transcriber = load_transcriber(args.profile, **_engine_options(args))
    report = benchmark(
        transcriber,
        args.audio,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        label=args.label or args.profile,
    )
    _emit(report, args.output)
    if args.output:
        summary = report["summary"]
        print(
            f"RTF {summary['realTimeFactor']:.3f}, window decode p50/p95 "
            f"{summary['windowDecodeP50Ms']}/{summary['windowDecodeP95Ms']} ms"
        )
    return 0


def command_demo(args: argparse.Namespace) -> int:
    """Run the whole pipeline on a generated clip with a scripted engine (no model)."""

    import tempfile
    import wave

    from .api import transcribe
    from .engines.base import EngineCapabilities, Hypothesis
    from .engines.scripted import ScriptedEngine

    n_best = [
        ("えーと、明日は三時からです。", -0.08),
        ("えーと明日は三時からです", -0.2),
        ("明日は三時からです。", -0.5),
    ]
    engine = ScriptedEngine(
        [
            Hypothesis(
                text,
                rank,
                score=score,
                score_kind="length-normalized-log-likelihood",
                score_domain="demo",
                details={"cumulativeLogLikelihood": score * 12},
            )
            for rank, (text, score) in enumerate(n_best, 1)
        ],
        capabilities=EngineCapabilities(
            n_best=True, score_kind="length-normalized-log-likelihood", languages=()
        ),
        name="demo-scripted",
    )
    with tempfile.TemporaryDirectory(prefix="semantic-asr-demo-") as folder:
        clip = Path(folder) / "demo.wav"
        with wave.open(str(clip), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(16_000)
            writer.writeframes(b"\x00\x00" * 16_000 * 3)
        result = transcribe(clip, engine=engine)
        payload = {
            "note": "scripted engine on a generated clip; no model was loaded",
            "observedText": result.observed_text,
            "normalizedText": result.normalized_text,
            "segments": [
                {
                    "startMs": segment.start_ms,
                    "endMs": segment.end_ms,
                    "status": segment.status,
                    "confidence": segment.confidence,
                    "classPosterior": segment.diagnostics["classPosterior"],
                }
                for segment in result.segments
            ],
            "evidenceSha256": result.evidence_sha256,
        }
    _emit(payload, args.output)
    return 0


def command_rights(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from .rights import RightsRegistry

    record = RightsRegistry.load(args.registry).require(args.asset, args.operation)
    _emit({"status": "allowed", "asset": asdict(record)}, args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="semantic-asr",
        description="Evidence-preserving Japanese speech recognition.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="transcribe one recording and write the file set")
    run.add_argument("audio", help="audio file (any format ffmpeg or PyAV can decode)")
    _add_engine_arguments(run)
    run.add_argument("--output-dir", default="transcripts")
    run.add_argument("--language", default=None, help="override the profile language")
    run.add_argument("--hotwords", default="", help="comma or 、 separated terms")
    run.add_argument("--initial-prompt", default=None)
    run.add_argument("--catalog", default=None, help="frozen context catalog JSON")
    run.add_argument("--context-query", default=None, help="selects catalog phrases")
    run.add_argument("--context-limit", type=int, default=8)
    run.add_argument("--context-min-score", type=float, default=0.55)
    run.add_argument("--context-tag", action="append", default=[], help="repeatable")
    run.add_argument(
        "--formats", default="all", help="comma list of json,observed,normalized,md,srt,vtt"
    )
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    run.set_defaults(func=command_run)

    engines = commands.add_parser("engines", help="installed engines and runtime profiles")
    engines.add_argument("--json", action="store_true")
    engines.set_defaults(func=command_engines)

    evaluation = commands.add_parser("eval", help="accuracy reports and cost benchmarks")
    eval_commands = evaluation.add_subparsers(dest="eval_command", required=True)
    report = eval_commands.add_parser("report", help="CER, terms, verbatim, bootstrap (JSONL)")
    report.add_argument("rows", help="JSONL rows: id, reference, hypotheses{system: text}")
    report.add_argument("--baseline", default=None)
    report.add_argument("--iterations", type=int, default=2000)
    report.add_argument("--seed", type=int, default=17)
    report.add_argument("--output", default=None)
    report.set_defaults(func=command_eval_report)
    bench = eval_commands.add_parser("bench", help="per-stage time, RTF, latency, memory")
    bench.add_argument("audio", nargs="+", help="recordings (e.g. 1, 10 and 60 minutes)")
    _add_engine_arguments(bench)
    bench.add_argument("--repeats", type=int, default=1)
    bench.add_argument("--no-warmup", action="store_true")
    bench.add_argument("--label", default=None)
    bench.add_argument("--output", default=None)
    bench.set_defaults(func=command_eval_bench)

    demo = commands.add_parser("demo", help="the full pipeline on a scripted engine (no model)")
    demo.add_argument("--output", default=None)
    demo.set_defaults(func=command_demo)

    rights = commands.add_parser("rights", help="fail-closed data rights check")
    rights.add_argument("registry")
    rights.add_argument("asset")
    rights.add_argument("operation", choices=RIGHTS_OPERATIONS)
    rights.add_argument("--output", default=None)
    rights.set_defaults(func=command_rights)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    try:
        return int(args.func(args))
    except (FileNotFoundError, FileExistsError, ValueError, PermissionError) as error:
        print(f"semantic-asr: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
