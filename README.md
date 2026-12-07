# Semantic ASR

**話された日本語を、意味を勝手に直さずに記録する、ローカル優先の音声認識基盤。**

Semantic ASR は、固定したバージョンの ASR エンジン（Whisper、ReazonSpeech、Parakeet、Qwen3-ASR、Haas-ja、llm-jp speech）で日本語音声を文字起こしし、次の 2 つを別々の証拠として保存します。

- **observed**（観測）：エンジンが出した文字列そのもの。フィラー、相づち、言い直し、文法の揺れも消さずに残し、SHA-256 で改変を検知できるようにします。
- **normalized**（正規化）：読みやすく整えた派生テキスト。どの observed から作ったかをハッシュで結び付け、数字・否定・固有名詞などの意味に関わる変化には警告を付けます。

```text
observedTranscript != normalizedTranscript
```

話し手が「昨日学校を行きました」と言ったなら、言語モデルが「昨日学校に行きました」を好んでも、observed は前者のままです。

> **v1.0 へ刷新中です（PR-3 時点）。** v0.2 の研究用コード（再ランク、MBR、熟考、学習、音素照合など）は削除し、エンジン中心の小さなコアへ置き換えました。
> 理由と計画は [v1.0 刷新計画](docs/revamp/V1_REVAMP_PLAN.md)、2026 年の日本語 ASR の動向は [ASR 動向調査](docs/revamp/ASR_LANDSCAPE_2026-12.md)、削除した内容と取り出し方は [アーカイブ記録](docs/revamp/ARCHIVE.md) にあります。
> エンジン間の比較と既定プロファイルの決定（PR-6）はまだで、ここに精度の主張はありません。

## インストール

Python 3.11 以上で、チェックアウトからインストールします。基本パッケージは依存ゼロで、使うエンジンの extra を足します。

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -e .               # 本体（WAV 入力、評価、権利チェック）
python -m pip install -e '.[asr]'        # Whisper（faster-whisper / CTranslate2、CPU 既定）
python -m pip install -e '.[sherpa]'     # ReazonSpeech k2 / Parakeet（sherpa-onnx、CPU）
python -m pip install -e '.[qwen]'       # Qwen3-ASR（文脈プロンプト対応）
python -m pip install -e '.[haas]'       # Haas-ja（Linux + NVIDIA GPU）
python -m pip install -e '.[llmjp-speech]'  # llm-jp-4-8b speech（Python 3.12 以上、専用環境）
python -m pip install -e '.[public-data]'   # 公開データセットから検証用 WAV と manifest を作る
```

`semantic-asr engines` で、インストール済みのエンジンとプロファイルを確認できます（モデルは読み込みません）。

## 使い方

```python
import semantic_asr

result = semantic_asr.transcribe("meeting.wav", profile="cpu-ja-v1")
print(result.observed_text)     # 話されたとおり
print(result.normalized_text)   # 読みやすい派生
result.write("transcripts/")    # 既存ファイルは上書きしない
```

```bash
semantic-asr run meeting.m4a --profile cpu-ja-v1 --output-dir transcripts
semantic-asr demo            # モデルなしで全体の流れを確認
```

モデルは Hub の commit か、ローカルディレクトリの SHA-256 で固定します。ローカルモデルは `--model DIR --artifact-sha256 HEX` で渡します。

| プロファイル | エンジン | 備考 |
|---|---|---|
| `cpu-ja-v1` | Whisper large-v3-turbo（int8、beam 5） | 既定。GPU なしで動く |
| `cpu-ja-quality-v1` / `gpu-ja-v1` | Whisper large-v3-turbo（beam 12） | バッチ向け / CUDA |
| `whisper-native-cpu-v1` | faster-whisper 本来の one-best | |
| `reazon-ja-v1` / `parakeet-ja-v1` | ReazonSpeech k2 / Parakeet（sherpa-onnx） | 検証済みローカルモデルが必要 |
| `qwen-ja-cpu-v1` | Qwen3-ASR 0.6B | 遅い。文脈プロンプト可 |
| `haas-ja-gpu-v1` / `haas-ja-dialogue-gpu-v1` | Haas-ja / DeNA の対話向け版 | NVIDIA GPU |
| `llmjp-speech-gpu-v1` | llm-jp-4-8b speech | GPU。専用環境 |

### 状態と信頼度

各区間は `accepted` か `provisional` です。`provisional` になるのは、ループ（繰り返し）を検出したとき、第 2 エンジンとの不一致が閾値を超えたとき、または校正済み信頼度が閾値を下回ったときです。`accepted` は「疑う規則が発火しなかった」という意味で、正しさの確率ではありません。`confidence` は、エンジン・要求の設定・窓の切り方（窓長、重なり、VAD）がすべて一致する校正（`PlattCalibration`）を渡したときだけ値が入り、それ以外は `None` です。信頼度の値と校正のパラメータは証拠ハッシュに含まれるため、後から書き換えると検証で失敗します。

### 固有名詞の補助（ContextCatalog）

呼び出し側が固定したカタログから、`context_query` に一致した語だけを hotwords としてエンジンに渡します。一致がなければ何も注入せず、その判断を記録します。詳しくは [ContextCatalog](docs/CONTEXT_CATALOG.md) を参照してください。

## 出力

```text
meeting.semantic-asr.json  全証拠（schemas/transcript-result.schema.json）
meeting.transcript.json    公開 API の結果（区間・発話・来歴）
meeting.observed.txt       話されたとおりの文字列
meeting.txt                読みやすい派生テキスト
meeting.md                 監査情報とタイムライン
meeting.srt / .vtt         字幕
```

入力ファイルの絶対パスは出力しません。

## 評価とコスト

```bash
semantic-asr eval report rows.jsonl --baseline whisper   # strict / flex / kana CER、固有名詞、フィラー・相づち、非音声での幻聴、ブートストラップ比較
semantic-asr eval bench 1min.wav 10min.wav 60min.wav --profile cpu-ja-v1 --repeats 3   # 段階別の時間、RTF、p50 / p95、ピークメモリ
```

すべての結果の `diagnostics.timing` に段階別の実時間と RTF が入ります（証拠ハッシュには含めません）。

## 公開データと権利

公開されていることと、学習・派生特徴・再配布が許されることは別です。操作ごとに `allow / deny / review` を持つ権利レジストリを実行時に確認し、`review` は処理停止として扱います。

```bash
semantic-asr rights data/rights_registry.example.json jmdict-current derive_features
```

詳しくは [データの来歴と権利](docs/DATA_LINEAGE_AND_RIGHTS.md) と [公開データ](docs/PUBLIC_DATA.md) を参照してください。

## Koemo との連携

Koemo は録音、AEC、ライブプレビュー、UI、モデルの寿命管理を受け持ち、Semantic ASR を最終文字起こしのコアとして使います。`semantic_asr.transcribe_segments(audio, language="ja", on_progress=None)` と、モデルを保持したまま繰り返し呼べる `semantic_asr.koemo_bridge.KoemoTranscriber` があります。契約は [Koemo コア契約](docs/KOEMO_CORE_CONTRACT.md) にあります。

## 開発と検証

```bash
python -m pip install -e '.[dev]' 'numpy>=1.26'
python -m ruff format --check src tests scripts
python -m ruff check src tests scripts
python -m pytest -q -rs
python -m build --wheel
```

エンジンのテストは偽のランタイムを注入して動くため、モデルのダウンロードは不要です。開発の約束事は [AGENTS.md](AGENTS.md) にあります。

## 主張の範囲

実音声での精度は、権利確認済みの日本語音声と正解テキストで測るまで主張しません。とくに次は主張しません。

- どのエンジンよりも必ず高精度である
- CER が特定の割合だけ改善する
- 100% 正しい文字起こしができる
- 特定の GPU で必ず一定の VRAM に収まる

## ライセンス

Apache License 2.0。詳細は [`LICENSE`](LICENSE) を参照してください。正規化の数字変換は MIT ライセンスのコードを含みます（`src/semantic_asr/normalize/numbers.py` の表記どおり）。
