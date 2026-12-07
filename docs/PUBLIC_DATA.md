# Public-data and rights protocol

“Publicly downloadable” is not equivalent to permission for training, derived-feature
publication or raw redistribution.  Keep the evidence and the operation separate.

Each exact asset/version declares:

```text
train              allow / deny / review
derive_features    allow / deny / review
redistribute_audio allow / deny / review
export_speaker_id  allow / deny / review
```

`review` and `deny` block the requested operation.  An ignored file is still local
data; `.gitignore` does not grant a licence or publication permission.

## Preparing a local manifest

The preparation script downloads a pinned Hugging Face test split, decodes and resamples
it, writes 16 kHz mono WAV files, and emits a JSONL manifest containing the reference and
absolute `audioPath`.  Those are raw/reference-bearing outputs, so the script refuses to
run unless the operator explicitly supplies `--allow-raw-export`.  The destination must
resolve outside the repository checkout, including through symlinks.

Install the script-only dependencies with:

```bash
python -m pip install -e '.[public-data]'
```

The extra declares `datasets`, `numpy`, `scipy`, and `soundfile`.  A minimal invocation is:

```bash
python scripts/prepare_public_manifest.py reazonspeech-test \
  --output-dir ../semantic-asr-public-data/reazon \
  --dataset-revision dd08bfb9dfc1cef4e4d0609fd78c3755d48b926f \
  --allow-raw-export
```

Without `--rights-decision`, rights remain `review` unless the dataset key and revision
match an exact public asset supported by the repository.  For every other asset, use an
explicit `--rights-decision allow` only after the exact terms have been reviewed.  A
custom registry can be enforced as follows:

```bash
python scripts/prepare_public_manifest.py reazonspeech-test \
  --output-dir ../semantic-asr-public-data/reazon \
  --rights-registry path/to/rights-registry.json \
  --rights-asset-id reazonspeech-release \
  --rights-decision allow \
  --allow-raw-export
```

When a registry is supplied, both `derive_features` and `redistribute_audio` must be
`allow`; a CLI `allow` cannot override a registry `review` or `deny`.  The manifest keeps
the registry asset ID in `rightsAssetId` and the operation decision in `rightsDecision`.

The public test sets used here carry no speaker labels, so `groupId` is a stable audio digest
and the resulting split is not speaker-disjoint. Exact normalized-reference duplicates share a
hashed `nearDuplicateId` and are assigned to one split, but that does not recover missing speaker
lineage. Record the remaining limitation with any quality claim.

## Running an evaluation

Transcribe each manifest row with every system under comparison, then write one evaluation row per
sample for `semantic-asr eval report`.  The rows carry the reference and hypothesis text, so they
are reference-bearing output: keep them in the same external local-research directory as the
manifest and never publish them.

```python
import json
from pathlib import Path

import semantic_asr

root = Path("../semantic-asr-public-data/reazon")
systems = {
    "whisper": semantic_asr.load_transcriber("cpu-ja-v1"),
    "reazon": semantic_asr.load_transcriber(
        "reazon-ja-v1", model="/path/to/reazon-k2", artifact_sha256="<64-hex>"
    ),
}
with (root / "manifest.jsonl").open(encoding="utf-8") as manifest, (root / "rows.jsonl").open(
    "w", encoding="utf-8"
) as rows:
    for line in manifest:
        sample = json.loads(line)
        hypotheses = {
            name: semantic_asr.transcribe(sample["audioPath"], transcriber=transcriber).observed_text
            for name, transcriber in systems.items()
        }
        row = {
            "id": sample["sampleId"],
            "group": sample["groupId"],
            "reference": sample["reference"],
            "hypotheses": hypotheses,
        }
        rows.write(json.dumps(row, ensure_ascii=False) + "\n")
```

```bash
semantic-asr eval report ../semantic-asr-public-data/reazon/rows.jsonl \
  --baseline whisper \
  --output ../semantic-asr-public-data/reazon/report.json
```

The report holds aggregate metrics and paired bootstrap intervals, not transcripts.  Compare
`observed_text`, never `normalized_text`: the evaluation measures what the engine heard.  For
timing and memory, run `semantic-asr eval bench` on a few clips of fixed length.

## Candidate sources

### Common Voice

Pin a named release and locale manifest.  Pseudonymize client identifiers with a secret
HMAC before indexing.  Never export the original identifier.

### ReazonSpeech

Review the exact release and source-program conditions.  Do not infer one licence for
every repository component.

### SaSLaW

Review exact download, training and speaker-privacy conditions.  Keep learner evaluation
speaker-disjoint.

### JMdict

Preserve EDRDG attribution and exact snapshot metadata.  Prefer non-reconstructable
derived lexical features rather than redistributing source XML.

### 青空文庫

Rights vary by work.  Every work needs an individual provenance and rights record.

### Project recordings

Consent must separately cover research, training, derived-feature publication, raw
redistribution and withdrawal.

## Privacy

- no raw audio in Git
- no model weights in Git
- no absolute input paths in exported transcript JSON
- HMAC speaker pseudonyms
- evidence cache stores no waveform
- deletion by asset/speaker lineage
- SHA-256 manifests and split assignments
- duplicate/speaker leakage checks before evaluation
