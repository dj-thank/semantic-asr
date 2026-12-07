# Koemo ↔ Semantic ASR core contract

## Ownership

`semantic-asr` owns:

- pinned engines and their N-best evidence and score semantics;
- degeneracy detection, optional second-engine disagreement, calibration, and the
  accepted/provisional decision;
- observed/normalized transcript separation;
- evaluation and benchmarks.

Koemo owns:

- microphone and WASAPI loopback capture;
- AEC, channel activity, and channel policy;
- low-latency live preview;
- meeting detection and calendar title hints;
- speaker/channel presentation;
- summary, chat, export, UI, and model lifecycle.

Koemo must depend on a pinned Semantic ASR revision rather than copying the core algorithms.

## Authoritative versus preview text

```text
Windows Speech / rolling Whisper -> live preview only
Semantic ASR final pass          -> authoritative observed evidence
normalizer                        -> separate readable derivative
summary/chat                      -> downstream derivative
```

Live preview is never merged into final observed evidence merely because it arrived earlier.

## Regex correction boundary

Koemo's existing `native_correction.py` is useful for live UI vocabulary repair. It must not mutate
the canonical observed transcript. The bridge should return both:

```text
observed_text
normalized_text
observed_evidence_sha256
```

Any Koemo-specific substitution is applied only to a derivative and records its ruleset digest.

## Dual-channel operation

Mic and system channels remain independent evidence sources. Recommended flow:

1. record mic/system streams;
2. apply AEC to the mic derivative while retaining original-file hashes;
3. run channel activity and leakage diagnostics;
4. transcribe each accepted channel independently;
5. merge by timestamps and channel/speaker labels;
6. keep per-channel evidence digests in the meeting manifest.

AEC output is transformed evidence, not raw evidence. Its parameters and source hashes should be
recorded when reproducibility is required.

## Model lifecycle

Koemo may retain its warmup and idle-unload policy. Semantic ASR exposes runtime profiles
(`semantic-asr engines` lists them without loading a model) and a warm
`semantic_asr.koemo_bridge.KoemoTranscriber` with `load()` and `release()`, allowing Koemo to choose
a CPU or GPU profile and to release the speech model before loading a summary model.

## Failure behavior

- missing Semantic ASR dependency: fall back to current faster-whisper final pass and mark the
  result `legacy-unfused`;
- no matching calibration: `confidence` stays `null` and `selectedPosterior` is omitted; the decision
  comes from the degeneracy and second-engine rules only;
- unavailable second engine: continue without the disagreement check;
- model OOM: release the model and retry with a CPU profile before falling back to raw ASR;
- rights decision other than `allow`: do not run training or export.

## Product API shape

A minimal bridge result should include:

```json
{
  "observedText": "...",
  "normalizedText": "...",
  "decision": "accepted",
  "observedEvidenceSha256": "...",
  "selectedPosterior": 0.0,
  "selectedPosteriorKind": "calibrated-minimum-over-windows",
  "segments": [],
  "diagnostics": {},
  "engine": "semantic-asr",
  "engineRevision": "...",
  "asrEngine": {}
}
```

`KoemoTranscriber.bridge_result(result)` builds this object. `selectedPosterior` is present only when
a matching calibration was applied; it is then the lowest calibrated window confidence and
`selectedPosteriorKind` is `"calibrated-minimum-over-windows"`. `diagnostics` carries
`provisionalWindowCount`, `engineDigest` and the wall-clock `timing`, and `asrEngine` names the
pinned engine and model.

## Migration sequence

1. Add an optional `SemanticASRBridge` without changing the default Koemo path.
2. Run both engines on the same saved WAVs and compare outputs offline.
3. Compare them with `semantic-asr eval report` on a rights-cleared meeting-domain set.
4. Enable Semantic ASR behind a settings flag.
5. Make it default only after the target-machine acceptance criteria pass.
6. Remove duplicated MoraWeave/Semantic ASR core code after compatibility is demonstrated.

## Privacy

The core runs entirely locally once the pinned model is on disk. Remote summary/chat providers are separate Koemo opt-ins and do not change the provenance of the
observed transcript.
