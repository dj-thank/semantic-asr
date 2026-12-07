# Benchmark and calibration protocol

## Splits

Use five disjoint roles:

```text
train
dev
calibration
test
regression-exposed
```

Only `test` supports a fresh publication-evaluation claim. `regression-exposed` contains examples already viewed or published and is evaluation-only. Speakers, sessions, source recordings, raw/PCM hashes, parent lineage, derivation groups and near-duplicate utterances must not cross roles. Unknown speakers must be reported as unknown rather than described as speaker-disjoint. See [`DATA_LINEAGE_AND_RIGHTS.md`](DATA_LINEAGE_AND_RIGHTS.md).

## Baselines

- faster-whisper large-v3-turbo with its native one-best decoding (`whisper-native-cpu-v1`)
- the default profile (`cpu-ja-v1`)
- every other engine profile in the comparison (`semantic-asr engines` lists them)
- optional stronger Japanese ASR baseline permitted by licence

## Metrics

### Recognition

- CER
- kana-CER
- Mora Error Rate
- oracle CER of N-best
- top-k exact-match rate

### Meaning-critical

- number/quantity error rate
- date/time error rate
- currency error rate
- negation error rate
- critical-entity error rate
- punctuation F1

### Preservation

- filler preservation
- repair/self-correction preservation
- learner-error preservation
- unsupported correction rate

### Confidence

- Expected Calibration Error with declared bins
- Brier score
- negative log likelihood
- risk-coverage curve
- AURC
- coverage at fixed risk targets

### Efficiency

- real-time factor
- per-stage wall-clock time with p50 / p95 over windows and runs
- peak GPU VRAM
- peak host memory
- second-engine invocation rate

`semantic-asr eval bench` reports the timing and memory figures; `semantic-asr eval report`
reports the recognition, preservation and hallucination metrics with paired bootstrap intervals.

## Calibration

Fit calibration on the calibration split only. Store:

```text
model/revision
runtime package versions
beam and hypothesis count
prompt and hotword policy
calibration dataset revision
profile digest
```

Recalibrate after changing the model, decoder, prompt or hotword policy. A calibration is applied only when
its engine digest and policy digest match the run, so a stale one is ignored rather than reused.

The feature is each window's `diagnostics.classPosterior.selected`; the label is whether the
window's observed text matches its reference (`lenient-cer-zero`). Fit on the calibration split only:

```python
import semantic_asr
from semantic_asr import PlattCalibration
from semantic_asr.confidence import fit_platt, policy_digest

slope, intercept = fit_platt(features, labels)
calibration = PlattCalibration(
    slope=slope,
    intercept=intercept,
    engine_digest=result.longform.diagnostics["engineDigest"],
    policy_digest=policy_digest(result.longform.diagnostics["policy"]),
    fitted_on="calibration split name and revision",
    samples=len(features),
)
transcriber = semantic_asr.load_transcriber("cpu-ja-v1", calibration=calibration)
```

`result` is any run of the same profile and engine; `diagnostics.calibrationApplied` on later runs
shows whether the calibration matched.

## Statistical comparison

Use paired bootstrap intervals on the same utterances. Report both aggregate and sliced results by:

```text
domain
microphone/noise
speaker
utterance length
speaking rate
learner proficiency
presence of number/date/currency/negation/entity
```

## Acceptance policy

Thresholds for accepted/provisional and evidence acquisition are chosen on the calibration set. The final test set is locked before tuning.
