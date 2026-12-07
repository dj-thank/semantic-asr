# Changelog

## Unreleased — v1.0 revamp (2026-12)

Breaking. Only `transcribe()`, `transcribe_segments()`, `load_transcriber()` and the
written file set are kept compatible; see `docs/revamp/V1_REVAMP_PLAN.md` and
`docs/revamp/ARCHIVE.md`.

- Replaced the v0.2 pipeline with an engine-centred core: an `Engine` protocol with
  pinned identity (Hub commit or local SHA-256), capabilities that refuse unsupported
  prompts/hotwords/context, and the `engine-top1-v1` selection rule. Engines: Whisper
  (CTranslate2 N-best with loop guard), faster-whisper native, ReazonSpeech k2 and
  Parakeet (sherpa-onnx), Qwen3-ASR (+ forced aligner), Haas-ja (and DeNA's dialogue
  fine-tune), llm-jp-4-8b speech.
- Observed and normalized transcripts are separate hashed evidence; normalization is
  deterministic and reports semantic-change warnings. Long-form evidence schema is now
  `semantic-asr-longform-evidence-v3` (camelCase JSON, `schemas/transcript-result.schema.json`).
- Confidence is `None` unless a `PlattCalibration` matching the engine digest and the
  calibration scope digest (request policy plus window length, overlap and VAD) is
  supplied; the v0.2 calibration is not carried over. Window confidences, their status
  and the calibration parameters are bound into the evidence hash, `verify()` rejects a
  relabelled confidence, and `calibrationApplied` is true only when a window actually
  received a calibrated confidence.
- Added wall-clock stage timings and the real-time factor to every result (outside the
  evidence hash) and `semantic-asr eval bench` / `semantic_asr.eval.bench.benchmark()`.
- The CLI is now `run`, `eval report`, `eval bench`, `engines`, `demo` and `rights`; each
  subcommand imports only what it needs. `import semantic_asr` loads one module.
- Added `KoemoTranscriber` (warm, releasable, `transcribe_segments`-compatible) and the
  Koemo bridge result shape.
- `transcribe(adapter=...)` now takes a v1 engine (`engine=` is the new name);
  `phone_observer` is refused.
- Archived the v0.2 research stack (reranking, semantic MBR, deliberation/lattices,
  training, phonetic/discrete-unit evidence, planners, caches), 21 scripts, 11 workflows,
  research records and dated docs. Removed extras: `phonetic`, `train`, `rerank`,
  `kenlm`, `japanese`.

## Post-0.2.0 work, never released (archived in v1) — 2026-09-02

- Hardened discrete-unit evidence after independent local validation: Text2DUnit outputs are now bound to the exact candidate-text SHA-256, candidate scores must match their attached DTW features and share provenance, surprisal spike rates are recomputed, duplicate/unknown-schema LM artifacts fail closed, and boolean numeric configuration is rejected.
- Added research-only discrete-unit pronunciation evidence inspired by arXiv:2606.19910v2: frozen unit-space identity, native token surprisal for candidate-independent routing, same-codebook centroid DTW for zero-shot candidate ranking, optional transcript-guided features, bounded computation, and tamper-checked artifacts. No Japanese CER improvement or default enablement is claimed.
- Made path-normalized centroid DTW invariant to canonical/observed orientation on equal-cost ties by selecting the globally shortest minimum-cost path before applying the deterministic direction tie-break; the optimization rule is now bound into `DTWConfig.digest`.
- Bound facade effort profiles to the executed evidence budget and reject warm transcribers from a different profile.
- Fixed runtime profile propagation: `cpu-ja-quality-v1` and `gpu-ja-v1` now send their declared beam/hypothesis counts to the base decoder instead of silently running the hard-coded 5/5 request; effective decode settings and immutable model revision are recorded in provenance.
- Added a frozen, dependency-free `ContextCatalog` with deterministic lexical/reading retrieval, explicit no-bias abstention, catalog/query/cache binding, privacy-safe receipts, Python and CLI integration, and a distractor-aware promotion protocol.
- Hardened array input and timestamp export: common channel-first/channel-last audio is downmixed deterministically, ambiguous/non-finite arrays fail closed, malformed timestamp spans are discarded, and overlap stitching cannot emit non-positive SRT ranges.
- Fixed the direct CTranslate2 generate path: log-mel features are now padded to one 30 s Whisper window before `encode()`, matching `faster_whisper.transcribe`. Unpadded short clips looped on every beam; on 20 ReazonSpeech test clips the utterance-mean CER fell from 5.70 to 0.30 (large-v3-turbo int8, CPU).
- Added `LoopGuardConfig`: duration-aware token budget, per-path compression-ratio / repeated n-gram / character-budget / log-probability degeneracy evidence, staged sampling fallback in separate score domains, and timestamp-enabled prompts by default (`--without-timestamps` restores the old prompt).
- Added optional sampled-candidate enrichment (`--extra-samples`) for sample-based Semantic MBR.
- Added `corpus_cer` and `lenient_corpus_cer` (punctuation/symbol-stripped, length-weighted) to benchmark reports for comparability with published Japanese ASR numbers; strict utterance-mean CER remains primary.
- Ranker training now skips utterances with a single surviving candidate instead of aborting.
- Added `scripts/prepare_public_manifest.py` (Hugging Face public test sets to rights-annotated manifests) and `scripts/run_real_audio_pipeline.py` (partition → train → calibrate → apply → benchmark through the CLI).
- Added `enrich-candidates` (second-ear agreement as `cross_model`, n-gram score as `lexical`, optional second-ear candidate) and `scripts/probe_second_ear.py`; measured neutral or harmful on the locked test split and recorded as such.
- Bound public-dataset, faster-whisper and Qwen loaders to immutable revisions; model/config provenance mismatches now fail before inference, and n-gram artifacts retain their input digest/revision.
- Added diagnostic-only contiguous-boundary alignment and fixed length-ratio slices. They quantify reference-window overrun but never affect candidate selection or the primary strict CER.
- Tested calibration-selected in-domain n-grams and reference-free Qwen uncertainty gates; neither improved the locked test, so both remain rejected/held rather than becoming defaults.
- Added an evidence-backed architecture and technology roadmap: keep the measured Whisper primary, test cached causal-LM probabilities before building a cache, require exogenous entity catalogs and no-bias/distractor arms, and defer GPU/edge profiles until exact-head measurements exist.
- Added annotation-aware spoken-reference and filler-event evaluation helpers so filler/repair content is preserved in the observed transcript and scored separately from readable normalization.
- Candidate generation now flushes each verified row to a resumable `.partial` checkpoint and atomically promotes the complete JSONL; a late model/runtime failure no longer discards an hour of completed clips.
- Resume repairs only an unterminated trailing checkpoint row (or restores its missing final newline) and still rejects terminated corruption, so a process crash during the last write cannot strand an otherwise verified prefix.
- Added a local human-transcript pilot for native Japanese casual speech: it exposed 0/16 exact tagged-filler variant matches (despite two filler-like hypothesis forms) and 2/4 repair-span surface matches, so verbatim fidelity is now separate from readable normalization. The preview's unclear license keeps the result local-only.
- Direct LFM2.5-350M causal-LM rescoring failed protected fit/test criteria and did not build a cache; this teacher/configuration is recorded as rejected rather than promoted.
- Pinned eight 2025–2026 primary sources and three falsifiable translations in the research registry; see `docs/RESEARCH_2026-09-02.md`.

## 0.2.0 — 2026-08-31

- Preserved all same-surface decoder paths and aggregated probability mass with score-domain-safe `logsumexp` instead of strongest-path-only deduplication.
- Added explicit raw score, log-likelihood, logit, preference, and calibrated-probability semantics.
- Added Semantic Minimum Bayes Risk decoding over surface, mora, meaning-critical, and preservation losses.
- Added adaptive candidate-set size from posterior mass, selective risk, semantic criticality, and diversity.
- Added a conservative fusion–MBR cascade that requests evidence on disagreement instead of silently rewriting observed text.
- Added dependency-free pairwise ranker training with feature normalization, manifest hashing, metrics, and reproducible artifacts.
- Added Japanese hard-negative generation for negation, particles, numbers, special mora, fillers, and phonetic neighbors.
- Added optional raw-logit CrossEncoder/ModernBERT and Qwen3-Reranker adapters with held-out calibration hooks.
- Added a query-selected acoustic candidate verifier with bounded acoustic/context/mora branches and balance regularization.
- Added quantile-balanced sparse evidence routing, empirical reward state, and bounded residual branch mixing.
- Added a keyed, hashed offline-teacher next-token probability cache with longest-suffix backoff.
- Added the `cascade`, `synthetic-data`, `train-ranker`, `lm-cache-build`, `research-smoke`, and `transcribe-v2` commands while retaining v0.1 CLI compatibility.
- Added Qwen3.8-Flash-Next, Kimi K3, GLM-5.3, recent ASR fusion, cached-LM, Adaptive GER, MBR, retrieval, and guarded-GER research translations.
- Added an explicit Koemo integration contract that keeps regex normalization outside immutable observed evidence.
- Added model-free optimization tests and CPU PyTorch forward/backward tests for the new acoustic verifier.

## 0.1.0 — 2026-08-29

- Initial public Semantic ASR foundation.
- Added immutable observed and separately linked normalized transcripts.
- Added Japanese mora normalization, timed character-to-mora merging, and Mora Shadow.
- Added calibrated five-stream candidate fusion, Grammar Honeytrap defense, selective risk, and abstention.
- Added semantic contradiction islands for numbers, dates, currency, negation, modality, entities, particles, and special mora.
- Added information-gain-per-cost evidence planning.
- Added faster-whisper CTranslate2 N-best, Qwen3-ASR second-ear, and Qwen3 Forced Aligner adapters.
- Added loopback-only Ollama and OpenAI-compatible rank-only teachers with abstention.
- Added versioned SQLite evidence cache keyed by audio, span, model, context, hotwords, and calibration.
- Added long-form transcription, overlap stitching, JSON/TXT/Markdown/SRT/VTT outputs.
- Added CER, kana-CER, mora, semantic-critical, preservation, correction, calibration, and selective metrics.
- Added optional mora/phone/boundary/accent/F0/preservation training heads.
- Added executable public-data rights registry and release CI.
