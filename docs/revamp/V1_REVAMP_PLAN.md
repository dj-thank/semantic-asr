# Semantic ASR v1.0 刷新計画

- 状態：**提案（オーナーのレビュー待ち）**。この計画 PR ではコードを変更しません。
- 基準コミット：`main` の `fdf2dbb`（#68 マージ時点）
- 根拠資料：[日本語ASRと最新ASR研究の動向（2026-12）](ASR_LANDSCAPE_2026-12.md)

## 0. 合意済みの方針（2026-12-04 オーナー確認）

| 論点 | 決定 |
|---|---|
| 方向性 | 日本語ASRと最新のASR研究（DeNA の音声対話向けASRなど）を踏まえ、最新の手法へ刷新する |
| 効果が実証されていない研究コード | `v0.2-archive` タグで履歴に残し、`main` からは削除する |
| 後方互換 | `transcribe()`、`transcribe_segments()`、出力ファイルの形式、Koemo 連携契約だけを維持する。それ以外の CLI と研究用 API は破壊的変更を認める |
| 進め方 | この計画を先に合意し、そのあと段階的に PR を出す |

## 1. なぜ刷新するのか

### 1.1 規模と構造（`fdf2dbb` で計測）

- 規模
  - `src`：121 モジュール、39,787 行
  - テスト：98 ファイル、17,020 行
  - スクリプト：23 本、6,512 行
  - ドキュメント：8,282 行
  - CI ワークフロー：13 本
- `import semantic_asr` だけで 69 モジュール（23,242 行）が読み込まれます。既定の `transcribe()` からは 37 モジュールに到達し、その中に fusion、planner、evidence router、semantic lattice、teacher が含まれます。
- 同じ役割のモジュールが重複しています。
  - スコア型：`score_semantics`、`score_types`、`score_contract` と非公開の guard 5 本
  - アダプタ：`adapters`、`adapters_v2`、`_adapters_legacy`、`advanced_adapters`
  - CLI：6 モジュール（`cli`、`cli_v2`、`run_cli`、`frontier_cli`、`experiment_cli`、`research_cli`）と振り分け役の `cli_root`。サブコマンドは計 26 個
  - deliberation 系：`document_deliberation/`（15 ファイル）、`longform_deliberation`、`semantic_deliberation`、`global_deliberation`、`multilevel_lattice`、`deliberation_lattice`、`deliberation_evidence`、`semantic_lattice`、`global_scorer`、`document_scorer`
- テスト：1072 passed、10 skipped（torch 未導入のため）。Python 3.13、モデル不要のテストのみ。
- 未マージの PR は 13 件（dependabot を含む）、未解決の Issue は約 22 件です。

### 1.2 実音声で何が効いたか（リポジトリ内の記録より）

| 施策 | 結果 | 記録 |
|---|---|---|
| 30 秒窓のパディング修正（バグ修正） | 20 クリップの発話平均 CER：5.70 → 0.30 | `CHANGELOG.md` |
| エンジン変更：Whisper small → ReazonSpeech k2 | strict corpus CER：19.403% → 10.075%（露出済み 8 クリップ） | `docs/development/JAPANESE_ASR_CAMPAIGN.md` |
| エンジン変更：Whisper turbo → Qwen3-ASR 1.7B | 5.275% → 4.265%（FLEURS の開発用 32 クリップ）。信頼区間はゼロを含み、誤った訂正が3件 | 同上 |
| エンジンの追加学習：Qwen3-ASR 1.7B に LoRA | strict CER：4.265% → 3.535%。lenient の誤り数：49 → 48 | 同上 |
| 学習済みリランカー、Semantic MBR | 改善なし | `V0.2_IMPLEMENTATION_STATUS.md` |
| 別ASRとの一致の証拠化、n-gram、別ASR候補の追加 | ロック済みテストで改善なしか悪化 | 同上 |
| 音素・モーラによる選択方針（wave 1） | 5.3254% → 5.0719%。95% 信頼区間はゼロを含む | `docs/PHONETIC_ERROR_DRIVEN_2026-09-05.md` |
| frozen consensus | strict：6.331% → 5.821%。lenient の信頼区間はゼロを含む | `docs/development/FROZEN_CONSENSUS.md` |

**結論**

- 精度を上げたのは、エンジンの選択と追加学習、そしてデコードのバグ修正でした。
- 後段で証拠を積み上げる層（リランク、MBR、統合、deliberation）は、実測で改善を示していません。それにもかかわらず、コードの大半を占め、既定の経路にも入っています。
- wave 1 では、残った誤り 16 件のすべてで候補プールに正解が含まれていませんでした。候補を選び直す手法では、ここが上限になります。

外部の動向（[調査](ASR_LANDSCAPE_2026-12.md) §1）も同じことを示しています。2026 年の改善は、エンジン本体と追加学習で起きています。例は DeNA の相づち・雑音向け追加学習、Haas-ja の KDA 予測ネットワーク、Qwen3-ASR と Nemotron Transcribe のプロンプト制御です。

## 2. v1.0 で変えないもの（プロジェクトの核）

1. **observed と normalized を分ける。** observed は、エンジンが出した仮説をそのまま選んだもので、ハッシュで改変を検知します。normalized は observed のハッシュにひも付いた派生物です。
2. LLM、正規表現、ITN（漢数字の算用数字化）、辞書置換で observed を変えてはいけません。
3. 校正していないスコアは確率として扱いません。scores、確率、logit、preference は型で区別します。
4. モデルは Hugging Face のコミット ID かローカル SHA-256 で固定します。名前だけで差し替えることは許しません。
5. 自信が足りないときは、誤って確定させずに `provisional`（暫定）にします。フィラー、相づち、言い直しは observed から消しません。
6. データの権利（学習・評価・公開）は別々に確認し、`review` は停止を意味します。
7. 学習・開発・校正・テストのデータを分離します。既に見たテストデータを未見の評価には使いません。

## 3. v1.0 の設計

### 3.1 全体の流れ

```text
audio ─► audio     読み込み・16kHz モノラル化・SHA-256
      ─► vad       音声区間の検出（非音声はエンジンに渡さない。区間は記録する）
      ─► windows   30 秒以下の窓、重なりあり
      ─► Engine.transcribe(window, policy, context)
            └─ Hypothesis[]（テキスト、時刻、ネイティブスコアとそのスコア領域、エンジン ID）
      ─► select    エンジンの最上位候補。N-best は証拠として保存するだけ
      ─► ObservedTranscript（ハッシュ） ──► normalize ─► NormalizedTranscript（ひも付け）
      ─► confidence  エンジン・プロファイル別に校正、なければ明示的に「未校正」
      ─► status      accepted / provisional
      ─► outputs     json / observed.txt / txt / md / srt / vtt

任意：2 つ目のエンジンとの不一致 ─► provisional にする判断材料（書き換えはしない）
```

### 3.2 パッケージ構成（目標：`src` を約 8,000 行以下）

```text
src/semantic_asr/
  __init__.py        公開 API：transcribe, transcribe_segments, load_transcriber,
                     TranscriptResult, TranscriptSegment, PROFILES, RuntimeProfile, ContextCatalog
  api.py             入口
  profiles.py        不変の名前付きプロファイル
  audio.py           読み込み・リサンプル・ハッシュ
  vad.py             音声区間の検出（任意の依存。無い場合は窓全体を音声として扱い、そのことを記録する）
  engines/
    base.py          Engine プロトコル、EngineIdentity、Hypothesis、TranscriptionPolicy、能力の宣言
    registry.py
    whisper.py       faster-whisper / CTranslate2（N-best、loop guard、30 秒パディング）
    reazon.py        ReazonSpeech k2（sherpa-onnx）
    parakeet.py      Parakeet-ja（DeNA 版を含む）
    haas.py          Haas-ja-v1.0（DeNA 版を含む）
    qwen.py          Qwen3-ASR と ForcedAligner
    nemotron.py      Nemotron 3.5 ASR Streaming（DeNA 版を含む）※PR-7
  transcript.py      observed / normalized の証拠（contracts.py を引き継ぐ）
  scores.py          単一のスコア型（score_contract を簡素化）
  confidence.py      校正（calibration.py を引き継ぐ）
  context.py         ContextCatalog と、各エンジン固有の注入への橋渡し
  normalize/         japanese.py（モーラ、仮名）、numbers.py（hayamimi_itn）、readable.py
  longform.py        窓分割とつなぎ合わせ（書き直し。400 行以下が目標）
  outputs.py
  koemo.py           Koemo 連携の結果形式（koemo_bridge.py を簡素化）
  cli.py             semantic-asr run | eval | engines | demo | rights
  eval/              metrics.py, japanese_text.py, entities.py, verbatim.py, nonspeech.py,
                     probes.py, bootstrap.py, manifest.py, rights.py
```

基本パッケージは依存ゼロを維持します。`import semantic_asr` と `--help` は、モデルにもネットワークにも触れないようにします。

### 3.3 エンジン層

`Engine` は次を宣言します。

- `identity`：名前、リビジョンまたは SHA-256、実行環境のバージョン
- `capabilities`：N-best、時刻、ストリーミング、文脈プロンプト、語彙ブースト、逐語制御、ネイティブスコアのスコア領域

`TranscriptionPolicy` の既定は `verbatim`（フィラー・相づち・言い直しを残す）です。守れないエンジンは、黙って処理せず「非対応」と記録します。

| エンジン | モデル（例） | 実行環境 | 採用理由 | 段階 |
|---|---|---|---|---|
| whisper | large-v3-turbo（固定） | faster-whisper / CT2 | 現在の既定。比較の基準。N-best が出せる | PR-2（移植） |
| reazon | reazonspeech-k2-v2 | sherpa-onnx | CPU 向けに軽い | PR-2（移植） |
| parakeet | `nvidia/parakeet-tdt_ctc-0.6b-ja`、DeNA 版 | sherpa-onnx または NeMo | 高速 | PR-2（移植）、PR-4（DeNA 版） |
| haas | `third-intelligence/Haas-ja-v1.0`、`dena-ai/Haas-ja-v1.0-dialogue` | 公式パッケージ `haas-asr`（NeMo、NVIDIA GPU のみ） | 公開モデル中で strict CER が上位（自己申告）。語彙ブーストあり | PR-2（前倒し） |
| llmjp-speech | `Atotti/llm-jp-4-8b-speech-asr` | `speech_llm_ja`（transformers 4.51 固定、別環境） | 日本語 LLM ベースの音声LLM。ReazonSpeech の正規化 CER 7.15%（作者計測） | PR-2（前倒し） |
| qwen3-asr | `Qwen/Qwen3-ASR-1.7B` / 0.6B と ForcedAligner | qwen-asr | 文脈プロンプト、強制アライメント、自前 LoRA の実績 | PR-4 |
| nemotron-streaming | `nvidia/nemotron-3.5-asr-streaming-0.6b`、`dena-ai/...-ja-dialogue` | NeMo | ストリーミングと相づち対応 | PR-7 |
| nemotron-transcribe | Nemotron 3.5 Transcribe | NeMo / vLLM | 逐語プロンプトと用語の指定。大型なので研究用 GPU で使う | 任意 |

依存関係はエンジンごとに extras とロックファイルを分けます。これで transformers 4 系と 5 系の衝突（#28）を解消します。ライセンスは各モデルカードで確認し、権利レジストリに登録します。DeNA 版のライセンスは報道によって記載が異なるため、原典を確認するまでは `review` として扱います。

### 3.4 文脈バイアス（固有名詞・専門用語）

`ContextCatalog` の「検索して、一致がなければ注入しない」設計は、そのまま残します。その上で、各エンジン固有の注入方法へ橋渡しします。

- Whisper：hotwords とプロンプト
- Qwen3-ASR：システムプロンプトの文脈
- Haas：語彙ブースト
- Nemotron：「音声に裏付けがある場合だけ使う」という条件付きの用語リスト

注入した内容は受領記録（ダイジェスト）として残します。評価は固有名詞 F1 と B-CER で行い、バイアスなしの条件と妨害語を混ぜた条件の両方と比べます。

### 3.5 非音声での幻聴対策

- VAD の段を入れます。非音声区間も「何も出力しなかった」という証拠として記録します。
- Whisper の loop guard は移植します。
- 雑音・無音・音楽だけの評価セットを作り、非音声 1 分あたりに出力された文字数（幻聴率）で各エンジンを比べます。DeNA の雑音学習版は、ここで比較します。
- 対照デコーディング（Whisper-CD）は研究候補です。評価で効果が確認できるまで既定にはしません。

### 3.6 信頼度と状態

- エンジン・プロファイル別に、未使用のデータで温度スケーリングかロジスティック校正を行います。校正していないものは `uncalibrated` と明示します。
- 校正が適用される範囲は、エンジンのダイジェストと、要求の設定（言語、プロンプト、hotwords、beam など）と窓の切り方（窓長、重なり、VAD）をまとめたスコープのダイジェストの 2 つで決めます。信頼度の値と校正のパラメータは証拠ハッシュに含めます（PR-3 で追加）。
- `accepted` と `provisional` の判定規則は、校正済みのしきい値、2 エンジンの不一致、loop guard、VAD の境界から決めます。
- 2 エンジンの一致を確率としては扱いません。

### 3.7 LLM による後段処理

v1.0 の中核には入れません。将来入れる場合も、対象は normalized 層だけです。「訂正のしすぎ」と「聞こえない内容の補完」を測る検査に合格することを条件とします（[調査](ASR_LANDSCAPE_2026-12.md) §2.6）。

### 3.8 ストリーミング

ライブのプレビュー表示は Koemo が持ちます。Semantic ASR 側のストリーミング（`realtime_reazon`、`realtime_refine`、Nemotron streaming、DeNA 版）は PR-7 でまとめて判断します。それまでは今のモジュールを残します。

### 3.9 評価（最初に作る）

| 観点 | 指標 |
|---|---|
| 認識 | strict CER、flex CER（漢字と仮名の表記差を許容）、kana CER（読み）、モーラ誤り率 |
| 意味的に重要な誤り | 数字・日付・金額・否定・固有表現の誤りの数、固有名詞 F1 |
| 逐語性 | 相づち・フィラー・言い直しの再現率と適合率 |
| 幻聴 | 非音声 1 分あたりの出力文字数、ループの発生率 |
| ベンチマーク最適化の検出 | 数字をマスクした音声での回復率（Issue #53）、参照不一致の検査（[arXiv:2608.19936](https://arxiv.org/pdf/2608.19936)） |
| 信頼度 | ECE、Brier、リスクとカバレッジの関係 |
| コスト | RTF、p50 / p95 の遅延、RAM / VRAM |
| 判定 | 対応ありのブートストラップ、改善・同等・悪化の件数 |

- データは権利レジストリ経由の公開データを使います。候補は ReazonSpeech test、FLEURS ja、Common Voice ja、JSUT、asr-ja-bench v1.1 の manifest です。CSJ はライセンスを確認してからにします。
- テストセットの隔離規則は、現在の `BENCHMARK_PROTOCOL` を引き継ぎます。

### 3.10 互換性

**維持するもの**

- `transcribe(audio, *, profile, language, hotwords, initial_prompt, catalog, context_query, context_limit, context_min_score, context_tags, on_progress, transcriber, duration_ms)`
  - `adapter=` は `Engine` を受け取ります。
  - `second_ear=` は不一致を判断材料にするエンジンとして受け取ります。
  - `phone_observer=` は廃止します。`None` 以外を渡すと明示的にエラーにし、黙って無視はしません。
- `TranscriptResult`：`observed_text`、`normalized_text`、`segments`、`utterances`、`write()`、`verify()`、`as_dict()`、`provisional_segment_count`
- `transcribe_segments(...)`：`[(start, end, text), ...]` を返します。Koemo は `transcribe_segments(audio, language="ja", on_progress=None)` という duck typing で呼んでいます（Koemo `0c6ffee` で確認。Koemo は現時点で `semantic_asr` を import していません）。
- 出力ファイル：`*.semantic-asr.json`、`*.observed.txt`、`*.txt`、`*.md`、`*.srt`、`*.vtt`。`schemas/transcript-result.schema.json` の既存フィールドは維持し、変更はフィールド追加だけにします。
- Koemo 連携の結果形式：`observedText`、`normalizedText`、`decision`、`observedEvidenceSha256`、`selectedPosterior`、`segments`、`diagnostics`、`engine`、`engineRevision`（`docs/KOEMO_CORE_CONTRACT.md`）
- プロファイル名：`cpu-ja-v1`、`cpu-ja-quality-v1`、`gpu-ja-v1`、`reazon-ja-v1`、`whisper-native-cpu-v1`、`qwen-ja-cpu-v1`
  - v1.0 はメジャーバージョンなので、プロファイルのダイジェストは変わります。
  - 出力の差は PR-2 の比較報告に記録します。
  - `reazon-ja-research-v1` は廃止します。

**破壊的に変えるもの**

- CLI の 26 サブコマンドを `run`、`eval`、`engines`、`demo`、`rights` に統合します。`transcribe-v2`、`cascade`、`train-*`、`lm-cache-build`、`research-smoke`、`generate-candidates` などは削除します。
- 公開入口以外の Python モジュールの import パスは変わります。

### 3.11 削除・保持の一覧（`src/semantic_asr`）

| 区分 | モジュール数 | 行数 | 内容 |
|---|---:|---:|---|
| 保持（書き直し）：入口・実行 | 10 | 3,528 | `__init__`, `__main__`, `api`, `audio`, `longform`, `outputs`, `koemo_bridge`, `revisions`, `cli`, `cli_root` |
| 保持（書き直し）：証拠・スコア | 11 | 3,220 | `contracts`, `score_contract` と `_score_contract_*` 5本, `score_semantics`, `score_types`, `calibration` → `transcript.py` / `scores.py` / `confidence.py` |
| 保持（移動）：日本語・文脈 | 3 | 983 | `japanese`, `hayamimi_itn`（MIT 表記を維持）, `context_catalog` |
| 保持（移動）：エンジン | 6 | 2,174 | `adapters`, `_adapters_legacy`, `advanced_adapters`, `native_whisper_adapter`, `reazon_adapter`, `parakeet_adapter` → `engines/` |
| 保持（移動）：評価・権利 | 4 | 1,639 | `evaluation`, `benchmark`, `local_accuracy`, `rights` → `eval/` |
| 保留（PR-7 で判断） | 2 | 1,111 | `realtime_reazon`, `realtime_refine` |
| **アーカイブ（削除）** | **85** | **27,132** | 下記 |

アーカイブ対象（ブランチ `archive/v0.2` から `git show origin/archive/v0.2:<path>` で取り出せます。PR-3 の注記を参照）：

- deliberation・lattice 系：`document_deliberation/`（15 ファイル）、`longform_deliberation`、`semantic_deliberation`、`global_deliberation`、`multilevel_lattice`、`deliberation_lattice`、`deliberation_evidence`、`semantic_lattice`、`global_scorer`、`document_scorer`、`sequence_scorers`、`sequence_scoring`
- リランク・統合・MBR 系：`rerankers`、`reranking`、`progressive_reranking`、`offline_rerank`、`cascade`、`mbr`、`adaptive`、`fusion`、`fusion_io`、`learned_fusion`、`risk_control`、`frozen_consensus`、`candidate_pool`、`enrichment`、`guarded_ger`
- 学習系：`training`、`training_v2`、`training_cli`、`ranker_training`、`ranker_calibration`、`ranker_dataset`、`ranker_guard`、`listwise_training`、`distillation`、`distillation_objectives`、`hard_negatives`、`synthetic`、`model_io`
- 音素・離散単位系：`phonetic_bridge`、`phonetic_evidence`、`phonetic_refinement`、`mora_phonology`、`audio_phone_runtime`、`discrete_units`、`discrete_unit_alignment`、`discrete_unit_evidence`、`discrete_unit_ranker`、`acoustic_verifier`
- 計画・実行の基盤：`planner`、`planner_v2`、`evidence_router`、`evidence_execution`、`throttling`、`pipeline`、`cache`、`cached_lm`、`teachers`、`ngram`、`model_presets`、`deployment_gate`、`adapters_v2`
- 実験・研究用 CLI：`experiment`、`experiment_runner`、`experiment_cli`、`frontier_cli`、`research_cli`、`research_registry`、`run_cli`（`run` は新しい `cli.py` に移します）、`cli_v2`

リポジトリ全体では、次も整理します。

- スクリプト 23 本：残すのは `prepare_public_manifest.py` と `validate_rights_registry.py` だけで、評価実行は `semantic-asr eval` に統合します。
- ワークフロー 13 本：`ci.yml` と `audio-integrity.yml` に統合します。
- `research/`、`examples/` の v0.2 用ファイル、`schemas/v02-*`、日付付きのドキュメント（`RESEARCH_*`、`*_V0.2`、`docs/development/*`）を整理します。
- `AGENTS.md` と `.agents/skills` は v1.0 の構成に合わせて書き直します。
- 削除した理由と復元方法は `docs/revamp/ARCHIVE.md` に記録します。

※ 行数は 1 ファイルずつ確認していますが、削除の前に PR-1 の互換テストと PR-2 の比較で、既定経路が壊れていないことを確認します。

**PR-3 での実施結果（2026-12-07 追記）**：削除の一覧と取り出し方は [アーカイブ記録](ARCHIVE.md) にあります。計画との違いは次のとおりです。

- タグ `v0.2-archive` は作業環境から作成できませんでした。アーカイブはブランチ `archive/v0.2`（commit `30b9873`）に残しています。タグが必要ならオーナーが同じ commit に付けます。
- `evaluation`、`benchmark`、`local_accuracy` は移動せず、PR-1 で新設した `eval/` に置き換えました。`rights` は `eval/` へ移さず、そのまま残しています。
- `japanese` は `kana.py` と `normalize/japanese.py` に、`hayamimi_itn` は `normalize/numbers.py` に置き換え、互換用の中継モジュールも削除しました。
- `context_catalog` の読みキーは v0.2 と同じになるよう、除外する文字を引き継ぎました（カタログの digest は変わりません）。
- `*.semantic-asr.json` は `semantic-asr-longform-evidence-v3`（camelCase）に変わりました。フィールド追加だけにする方針（§3.10）から外れますが、公開 API の結果（`TranscriptResult.as_dict()` と `*.transcript.json`）と Koemo 連携の形式は維持しています。
- `realtime_reazon` と `realtime_refine` は残し、それを動かすスクリプト（削除した adapter に依存）は削除しました。
- スクリプトは 21 本、ワークフローは 11 本を削除しました（計画時の数え方との差は、残す 2 本ずつを含めたかどうかです）。

### 3.12 段階 PR

| PR | 内容 | 挙動の変化 | 完了条件 |
|---|---|---|---|
| **PR-0** | この計画書と動向調査 | なし | オーナーの承認 |
| **PR-1** | 評価基盤と互換テスト | バグ修正のみ（#79 の VTT 修正、#80 の出力整合性） | 公開 API・出力ファイル・Koemo duck typing の基準出力テスト。`eval/` の指標（strict / flex / kana CER、固有名詞 F1、逐語性、非音声幻聴、数字マスク検査、ブートストラップ）を単体で使える状態に |
| **PR-2** | 新しい中核を既存コードと並べて追加（`engines/base`、whisper / reazon / parakeet の移植、`transcript`、`scores`、`longform`、`vad`） | 既定は旧経路のまま | 同じモデル不要の入力で新旧を比べるテスト。実音声での比較（Whisper turbo の CPU int8、ReazonSpeech test の固定クリップ）の報告 |
| **PR-3** | 入口を新しい中核へ切り替え、`v0.2-archive` タグを作成、研究コード・テスト・スクリプト・ワークフロー・ドキュメントを削除、CLI を統合、CI を作り直す（#75 を吸収） | v1.0 の既定経路に切り替わる | `import semantic_asr` で読み込むモジュールが約 15 以下。Python 3.11 / 3.12 / 3.13 と Windows で CI が通る。wheel をクリーン環境にインストールできる |
| **PR-4** | 新エンジン（Haas-ja、Qwen3-ASR と ForcedAligner、DeNA 版の Parakeet / Haas）、エンジンごとの extras とロック、VAD | 追加のみ（opt-in） | 各エンジンの偽物を使ったテストが CI で通る。実モデルでのスモークテストはローカルで行い記録する |
| **PR-5** | 文脈バイアスをエンジンごとに注入、固有名詞の評価 | opt-in | バイアスなし・妨害語ありとの比較の報告 |
| **PR-6** | エンジン比較（bake-off）、既定プロファイルの決定、信頼度の校正 | 既定プロファイルの更新（事前に決めた基準に合格した場合のみ） | 3 エンジン以上を固定の公開セットで比較し、ブートストラップで判定。**GPU と実モデルの実行には、事前に予算とデータの許可が必要** |
| **PR-7** | ストリーミング（Nemotron streaming / DeNA 版、realtime の整理） | opt-in | 遅延と精度の測定 |
| **PR-8** | README とドキュメントの全面書き直し、`v1.0.0` リリース | — | 主張の範囲と計測結果が一致していること |

AGENTS.md の原則に従い、ファイルの移動・削除の PR（PR-3）と、認識の挙動を変える PR（PR-6）は分けます。

### 3.13 未マージ PR と Issue の扱い（提案。実行はオーナーの承認後）

| 対象 | 提案 |
|---|---|
| #79 VTT 修正、#80 出力整合性 | 先にマージするか、PR-1 に取り込む |
| #75 actions/checkout | PR-3 の CI 作り直しに取り込む |
| #76, #81, #12（依存の更新） | PR-4 で extras を作り直すため不要になる。PR-4 のあとにクローズ |
| #70, #72, #73, #74, #78, #48, #49, #50（研究機能） | アーカイブ対象のモジュールに依存するので、不要としてクローズ。考え方（#72 の候補拡張、#74 の長文脈再認識など）は、必要ならエンジン層で作り直す |
| Issue #29（評価ゲート）、#53（数字マスク） | PR-1 に統合 |
| Issue #28（ロック） | PR-4 に統合 |
| Issue #39（性能） | PR-6 に統合 |
| Issue #38（長文脈） | v1.0 のあとに再検討 |
| Issue #23（EPIC） | v1.0 追跡用の Issue に置き換え |
| Issue #21, #27, #31–#37, #40, #57, #58 | この計画で不要になるか方針が変わるため、理由を書いてクローズ |

### 3.14 リスクと対策

| リスク | 対策 |
|---|---|
| fusion を外すと既定の出力が変わる | PR-2 で新旧を比べて差を報告する。v1.0 をメジャーバージョンとして明示し、CHANGELOG に記載する |
| CI でモデルのダウンロードが必要になる | CI はモデル不要のまま。エンジンは偽物でテストし、実音声はローカルか self-hosted で実行して記録する |
| モデルのライセンス | 各モデルカードを確認して権利レジストリに登録する。DeNA 版は記載が食い違うため、確認するまで `review` にする |
| 研究成果が見つけにくくなる | ブランチ `archive/v0.2`（タグ `v0.2-archive` はオーナーが作成）と `docs/revamp/ARCHIVE.md` に、削除した理由・計測結果・復元コマンドを残す |
| 外部の数値が自己申告である | 既定の決定は自前の固定評価（PR-6）だけで行う |

### 3.15 v1.0 の完了条件

- `src` が約 8,000 行以下。`import semantic_asr` で読み込むモジュールが約 15 以下で、任意の依存が無くても動く。
- モデル不要の CI が Python 3.11 / 3.12 / 3.13 と Windows で通る。
- `transcribe` / `transcribe_segments` / 出力ファイル / Koemo の基準出力テストが通る。
- 評価基盤で、3 エンジン以上について次を出し、v0.2 の既定とブートストラップで比較した報告がある：strict / flex / kana CER、固有名詞 F1、相づち・フィラー、非音声での幻聴、数字マスク、RTF。
- 既定プロファイルが、事前に決めた基準で選ばれている。
- エンジニアリングの完了、実験の完了、既定への採用承認を、別々に記録している。

### 3.16 コスト最適化の取り込み（2026-12-07 追記）

v0.2 向けに出された最適化の提案（起動、推論とキャッシュ、リアルタイム応答、候補の多様性と計算予算）を、v1 のどこで扱うかの対応表です。v0.2 の該当ファイル（`mbr.py`、`rerankers.py`、`candidate_pool.py`、`adaptive.py`、`cache.py`、adapter 群）は PR-3 で削除するため、それ自体の高速化はせず、考え方だけを v1 に移します。

| 提案 | v1 での扱い | 時期 |
|---|---|---|
| CLI の遅延 import（#32） | CLI は `run`、`eval`、`engines`、`demo`、`rights` に統合し、サブコマンドが決まってから対象モジュールを読み込みます。中核、エンジン一覧、プロファイルを読み込んでも ML ランタイム（torch、transformers、faster-whisper、sherpa-onnx、numpy など）を読み込まないことをテストで確認します。 | PR-2 で中核に試験を追加。PR-3 で `import semantic_asr` と `--help` に広げ、読み込むモジュールを 15 以下にする |
| Semantic MBR の O(K²) 計算 | v1 は MBR を使いません（選択規則は `engine-top1-v1`）。N-best は、寛容キーでまとめた O(K) のクラス事後分布（信頼度の特徴量）にだけ使います。 | PR-2 で対応済み |
| 段階別の計測（1 / 10 / 60 分、p50 / p95、RTF、RAM / VRAM） | すべての結果の `diagnostics.timing` に、音声の準備、VAD、デコード、第 2 エンジン、正規化の壁時計時間、RTF、窓ごとのデコード時間の p50 / p95 を記録します。証拠ハッシュには入れないため、同じ音声とエンジンからは同じ証拠が再現します。`semantic_asr.eval.bench.benchmark()` は、複数の録音を反復して集計し、ピーク RSS と（torch が読み込み済みなら）CUDA のピークも報告します。 | PR-2 で追加。CLI の `eval bench` は PR-3、実機の測定は PR-6 |
| モデルの revision に結び付けたキャッシュ（#39） | v0.2 の `EvidenceCache` は削除します。代わりに、窓単位の仮説キャッシュを opt-in で用意します。キーはエンジンの digest（モデルの commit または SHA-256 を含む）、方針の identity、窓の音声の SHA-256 です。校正の当てはめや閾値の探索で、同じ窓を何度もデコードしないためのものです。キーが合わなければ使わずに再計算します。 | PR-4 / PR-5 |
| beam を一律に広げず、縮退したときだけ広げる（#39、#71） | v1 の whisper エンジンは、最良経路がループ判定に掛かったときだけ温度のフォールバックを実行します。既定は beam 5（`cpu-ja-v1`）です。beam 12（`cpu-ja-quality-v1`）を残すかどうかは、PR-6 の比較で CER と RTF の両方を測ってから決めます。 | 仕組みは PR-2 で実装済み。採否は PR-6 |
| realtime の second-pass をワーカーに分ける（#66） | ライブのプレビュー表示は Koemo が持ちます。`realtime_reazon` と `realtime_refine` は PR-7 で判断し、残す場合は、確定出力の経路から second-pass の再デコードを切り離すことを条件にします。 | PR-7 |
| Whisper 実装の統合と依存の整理（#27） | 5 ファイルに分かれていたデコード、30 秒の padding、ループ判定、provenance を `engines/whisper.py` の 1 ファイルにまとめました。extras はエンジンごとに分け、Transformers の版がぶつかるもの（`llmjp-speech` は 4.51.0 固定）は別環境が必要だと明記します。 | PR-2 で統合。旧ファイルの削除は PR-3 |
