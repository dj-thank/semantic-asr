# v0.2 アーカイブ記録

v1.0 の刷新（PR-3）で削除したものと、その取り出し方の記録です。方針は [v1.0 刷新計画](V1_REVAMP_PLAN.md) の §3.10〜3.12 にあります。

## どこに残っているか

削除前の v0.2 の全体は、ブランチ **`archive/v0.2`**（commit `30b987399ce08341d596a129df5159a47fa8edb6`、PR #82 のマージ）にそのまま残っています。

```bash
git fetch origin archive/v0.2
git show origin/archive/v0.2:src/semantic_asr/mbr.py          # 1 ファイルを読む
git checkout origin/archive/v0.2 -- src/semantic_asr/mbr.py   # 作業ツリーへ戻す
git worktree add ../semantic-asr-v0.2 origin/archive/v0.2     # 全体を別の場所に展開する
```

計画ではタグ `v0.2-archive` も作る予定でしたが、作業環境からはタグを作成できませんでした。必要であれば、オーナーが次のコマンドで同じ commit にタグを付けてください。

```bash
git tag v0.2-archive 30b987399ce08341d596a129df5159a47fa8edb6
git push origin v0.2-archive
```

## なぜ削除したか

v0.2 は 150 モジュール・約 46,000 行に育ちましたが、実音声で既定経路の精度を上げたと確認できたのは、Whisper の 30 秒パディングの修正、ループ検出、句読点を無視した候補の集約など、ごく一部でした（計画 §1.2）。再ランク、Semantic MBR、熟考・ラティス、学習済みランカー、音素照合などは、固定したテストセットで効果が確認できないか、悪化が記録されています。v1.0 では、測定で残ったものだけを小さなコアにまとめ直し、残りはここに記録して削除しました。**効果が測定で示されない限り、元に戻しません。**

## 削除したもの

### ソース（`src/semantic_asr/`、109 ファイル）

| 系統 | モジュール | v1 での後継 |
|---|---|---|
| エンジン接続 | `adapters`, `_adapters_legacy`, `adapters_v2`, `advanced_adapters`, `native_whisper_adapter`, `reazon_adapter`, `parakeet_adapter` | `engines/`（`whisper`, `sherpa`, `qwen`, `haas`, `speechllm`, `base`, `registry`） |
| 長時間処理・入口 | `longform`, `cli_root`, `cli_v2`, `run_cli`, `experiment_cli`, `frontier_cli`, `research_cli`, `training_cli` | `transcriber`, `api`, `cli` |
| 証拠・スコア | `contracts`, `score_contract`, `_score_contract_*`（6）, `score_semantics`, `score_types`, `calibration` | `transcript`, `scores`, `confidence` |
| 日本語処理 | `japanese`, `mora_phonology`, `hayamimi_itn`（互換用の中継のみ） | `kana`, `normalize/`（数字変換は `normalize/numbers.py`、MIT 表記を維持） |
| 評価 | `evaluation`, `benchmark`, `local_accuracy` | `eval/`（PR-1 で新設） |
| 熟考・ラティス | `document_deliberation/`（15）, `longform_deliberation`, `semantic_deliberation`, `global_deliberation`, `multilevel_lattice`, `deliberation_lattice`, `deliberation_evidence`, `semantic_lattice`, `global_scorer`, `document_scorer`, `sequence_scorers`, `sequence_scoring` | なし |
| 再ランク・統合・MBR | `rerankers`, `reranking`, `progressive_reranking`, `offline_rerank`, `cascade`, `mbr`, `adaptive`, `fusion`, `fusion_io`, `learned_fusion`, `risk_control`, `frozen_consensus`, `candidate_pool`, `enrichment`, `guarded_ger` | なし（候補の集約は `scores.class_posterior` の O(K) の計算だけを残した） |
| 学習 | `training`, `training_v2`, `ranker_training`, `ranker_calibration`, `ranker_dataset`, `ranker_guard`, `listwise_training`, `distillation`, `distillation_objectives`, `hard_negatives`, `synthetic`, `model_io` | なし |
| 音素・離散単位 | `phonetic_bridge`, `phonetic_evidence`, `phonetic_refinement`, `audio_phone_runtime`, `discrete_units`, `discrete_unit_alignment`, `discrete_unit_evidence`, `discrete_unit_ranker`, `acoustic_verifier` | なし |
| 計画・実行基盤 | `planner`, `planner_v2`, `evidence_router`, `evidence_execution`, `throttling`, `pipeline`, `cache`, `cached_lm`, `teachers`, `ngram`, `model_presets`, `deployment_gate` | なし（窓単位の仮説キャッシュは PR-4/5 で opt-in として検討） |
| 実験管理 | `experiment`, `experiment_runner`, `research_registry` | なし（`experiment` にあったデータセット来歴の検証 `DatasetManifest` を含む。役割と来歴の規則は [データの来歴と権利](../DATA_LINEAGE_AND_RIGHTS.md) に方針として残す） |

`realtime_reazon` と `realtime_refine` は他のモジュールに依存しないため、テストとともに残しています。扱いは PR-7（ストリーミング）で決めます。これらを動かす `scripts/realtime_reazon.py` は削除した adapter に依存していたため削除しました。

### CLI

残したサブコマンドは `run`、`eval report`、`eval bench`、`engines`、`demo`、`rights` です。`transcribe-v2`、`cascade`、`fuse`、`calibrate`、`calibrate-ranker`、`train-ranker`、`benchmark`、`distill-teachers`、`synthetic-data`、`lm-cache-build`、`research-smoke`、`generate-candidates`、`enrich-candidates`、実験・研究用のサブコマンドは削除しました。

### Python API

- `transcribe()`、`transcribe_segments()`、`load_transcriber()`、`TranscriptResult` と出力ファイル一式は互換を保ちます（`tests/test_public_contract.py`）。
- `adapter=` は v1 のエンジン（`engines.base.Engine`）を受け取ります。新しい名前は `engine=` です。v0.2 の adapter（`decode()` を持つもの）を渡すと `TypeError` になります。
- `phone_observer=` は受け付けず、`ValueError` になります。
- `semantic_asr` 直下にあった研究用の名前（`run_candidate_cascade`、`fuse_candidates`、`DocumentDeliberatingTranscriber` など 120 個余り）は削除しました。
- `semantic_asr.hayamimi_itn` は `semantic_asr.normalize.numbers` に移りました。
- `*.semantic-asr.json` の形式は `semantic-asr-longform-evidence-v3`（camelCase）に変わりました（`schemas/transcript-result.schema.json`）。

### 文脈カタログの読みキー

`context_catalog` の読みキーは `japanese` の代わりに `kana` を使うようになりました。v0.2 は `ゝ`、`ゞ`、U+3097〜U+309E と半角の濁点・半濁点（ﾞ ﾟ）を読みから除いていたため、v1 でも同じ文字を除き、キーが変わらないようにしています（20 万件のランダムな文字列で一致を確認、`tests/test_context_catalog.py` に回帰テスト）。カタログの digest も変わりません。

評価の `eval.metrics.mora_errors` は `kana.mora_sequence` を使うため、v0.2 の `evaluation.mora_error_rate` とは、「ラゥ」「キァ」のような珍しい小書き仮名の組み合わせでだけ数え方が異なります。

### extras

`phonetic`、`train`、`rerank`、`kenlm`、`japanese` を削除しました。残したのは `asr`、`sherpa`、`qwen`、`haas`、`llmjp-speech`、`public-data`、`dev` です。

### スクリプト（21 本）

`audit_public_decisions.py`, `benchmark_v02.py`, `codex_pipeline.py`, `codex_setup.sh`, `codex_verify.py`, `collect_expanded_phonetic_probe.py`, `collect_phonetic_public_probe.py`, `local_accuracy_study.py`, `probe_second_ear.py`, `realtime_reazon.py`, `replay_phonetic_decisions.py`, `research_cycle.py`, `run_real_audio_pipeline.py`, `run_v02_model_free_validation.py`, `score_public_probe_context.py`, `select_frozen_consensus.py`, `train_public_weight_pilot.py`, `train_reranker_v2.py`, `transcribe_reazon.py`, `validate_research_registry.py`, `validate_v02_manifest.py`

残したのは `prepare_public_manifest.py` と `validate_rights_registry.py` です。

### ワークフロー（11 本）

`apply-evaluation-v3-contract.yml`, `codex-pipeline.yml`, `codex-readiness.yml`, `finalize-training-edge-format.yml`, `frontier-contracts.yml`, `phonetic-context-probe.yml`, `phonetic-expanded-probe.yml`, `phonetic-public-probe.yml`, `real-audio-research.yml`, `real-weight-pilot.yml`, `validation-evidence.yml`

`ci.yml`（Linux 3.11〜3.13、Windows、macOS、NumPy なしの素の環境、クリーンな wheel）と `audio-integrity.yml`（PCM と窓の検証）に作り直しました。NumPy を入れた環境では、スキップされたテストがあると失敗にします。

### テスト

研究用コードだけを検証していたテスト 90 本余りと `tests/fixtures/` を削除しました。v1 でも守る性質（音声サンプルの完全な往復、権利レジストリ、出力の原子的な書き込み、改ざん検知、発話単位の字幕、Koemo 連携など）は、v1 のモジュールに向けて書き直して残しています。

### ドキュメントと研究記録

- 日付付きの研究・監査ドキュメント：`docs/RESEARCH_*`、`docs/research/*`、`docs/development/*`（リアルタイム関連の 2 本は `docs/realtime/` に移動）、`*_V0.2.md`、`ARCHITECTURE*.md`、`adr/0001-canonical-score-contract.md` など 46 本
- `research/`（判定記録・重み実験の結果）、`.patch-bootstrap/`、`VALIDATION.md`、`VALIDATION.json`、`V0.2_IMPLEMENTATION_STATUS.md`
- `examples/` の v0.2 用ファイル（`context_catalog.example.json` だけ残す）、`schemas/` の v0.2 用スキーマ 4 本

v0.2 の実験の結論（何が効き、何が効かなかったか）は、計画書 §1.2 に要約を残しています。詳しい記録は `archive/v0.2` の `docs/` と `research/` を参照してください。
