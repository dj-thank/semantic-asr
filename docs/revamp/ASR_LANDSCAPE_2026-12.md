# 日本語ASRと最新ASR研究の動向（2026-12 調査）

この調査は [v1.0 刷新計画](V1_REVAMP_PLAN.md) の根拠資料です。
調査日は 2026-12-04 です。

## 読む前の注意

- 本文の数値は、各社の自己申告・個人ブログ・報道・プレプリントからの引用です。データセット、正規化、ハードウェアがそれぞれ違うので、数値どうしを直接比べることはできません。
- DeNA のエンジニアリングブログ原典、Hugging Face のモデルカード、arXiv 本文は、この調査環境のネットワーク制限で取得できませんでした。DeNA の数値は報道と検索要約からの引用です。採用前に原典で確認してください。
- 既定のモデルを決めるときは、ここに書いた外部の数値ではなく、本リポジトリの固定評価セットで測った結果を使います（計画書 §3.9 と PR-6）。

## 1. 日本語ASRモデルの現状

| モデル | 公開時期 | 構成 | 主張・計測（出典の条件付き） | Semantic ASR から見た意味 |
|---|---|---|---|---|
| **DeNA 音声対話向け ASR 3種**（`dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue` ほか） | 2026-11-26 | 3つの既存モデルの追加学習版。元は Nemotron 3.5 ASR Streaming 0.6B、Parakeet-ja、Haas-ja-v1.0 | 相づちの取りこぼしと、雑音での幻聴（存在しない文字を出すこと）を減らすのが目的。Nemotron 版は相づちの CER が 54.8% → 17.3%、Common Voice が 9.5% → 4.6%（報道値）。雑音だけの音声に空の正解を与えて学習し、雑音での誤出力を抑えた。学習データは Irodori TTS で作った合成相づち、Common Voice、FLEURS など。追加学習前と速度は変わらないとされる。ライセンスはモデルごとに異なり、報道間で記載が食い違う | 「実際に話された内容を残す（相づちを消さない）」と「聞こえない内容を作らない」が、エンジン側で改善されている。本プロジェクトの observed 原則と同じ方向 |
| **Haas-ja-v1.0**（Third Intelligence, `third-intelligence/Haas-ja-v1.0`。DeNA の追加学習版は `dena-ai/Haas-ja-v1.0-dialogue`） | 2026-10-30 | Parakeet-TDT が元。FastConformer エンコーダと TDT デコーダ。予測ネットワークの LSTM を Kimi Delta Attention に置き換えた。約 0.6B パラメータ、コードと重みとも Apache-2.0。推論は公式パッケージ `haas-asr`（NeMo 上、Linux と NVIDIA GPU のみ。貪欲デコードで 1 候補・スコアなし）。CPU 向けには非公式の ONNX 移植がある | asr-ja-bench v1.1（公開データ5種、18,318 発話、23.38 時間）で strict CER 6.12%（自己申告。同表の GPT-Transcribe は 6.07%）。学習は約 46,000 時間（ReazonSpeech、Common Voice 26.0、YODAS、社内データ）。カスタム語彙のブースト機能がある | 高速な TDT 系で日本語精度の上位。strict / flex / kana の3種の CER（`jacer` v1.2）で評価する設計は、本計画の評価方針と合う。基本版は雑音だけの 40 クリップ中 6 件で文字を出し、DeNA 版は 0 件（報道値）。語彙ブーストは言っていない語を挿入しうるため、公式実装はブーストなしの再デコードで確かめる `guard` を持つ |
| **llm-jp-4-8b-speech-asr**（`Atotti/llm-jp-4-8b-speech-asr`） | 2026 春 | Whisper-large-v3 のエンコーダ（凍結）→ 4 フレーム平均プーリング → 2 層 MLP → LLM-jp-4 8B。学習・推論コードは GitHub `Atotti/ja-speech-llm`（MIT）。重みのライセンスは未確認 | 正規化 CER（句読点除去）で ReazonSpeech 7.15%（Whisper-large-v3 は 14.89%）、JSUT 7.85%、Common Voice 8 で 8.36%（作者のリポジトリの計測値）。30 秒以下、貪欲デコード、文脈指定やタイムスタンプはない。数字は全角に変換し、フィラーはほぼ落とす | 日本語 LLM を使う音声LLM型の候補。transformers 4.51 固定のため、他のエンジンとは別環境（extra）が必要 |
| **Parakeet-ja**（`nvidia/parakeet-tdt_ctc-0.6b-ja`） | 2025 | TDT と CTC のハイブリッド、0.6B | 速度は最上位級（RTF 0.01〜0.03 との報告）。FLEURS の CER は 5.94%（L40S での測定記事）。固有名詞 F1 は弱いとの報告あり | 軽量な主エンジン候補。本リポジトリに CTC アダプタが既にある |
| **Qwen3-ASR**（0.6B / 1.7B）と **Qwen3-ForcedAligner-0.6B** | 2026-01（[arXiv:2601.21337](https://arxiv.org/abs/2601.21337)） | Qwen3 系の音声LLM。システムプロンプトの文脈トークンで文脈バイアスを学習している。非音声データも SFT に含む | 複数の日本語ベンチマークで CER 上位。ただし固有名詞 F1 は Whisper を下回るという報告がある。本リポジトリの計測では、FLEURS 開発用 32 クリップで strict CER 4.265%（Whisper turbo は 5.275%）。信頼区間は改善なしを含み、誤った訂正が3件あった | 文脈注入と強制アライメントが使える。自前の LoRA 学習で strict CER 4.265% → 3.535% を確認済み |
| **Whisper large-v3-turbo** | 2024 | エンコーダ・デコーダ | いまも競争力がある。会話音声の総合的な安定性で上位という報告がある | 現在の既定エンジン。比較の基準として残す |
| **ReazonSpeech k2** | 2024–2025 | Zipformer / k2、sherpa-onnx で動く | 放送ドメインに強い。FLEURS では下位という報告がある。本リポジトリの計測では、露出済み 8 クリップで Whisper small の 19.403% → 10.075% | CPU 向けの軽量エンジン |
| **Nemotron 3.5 ASR Streaming 0.6B** | 2026-06 | Cache-Aware FastConformer（24 層）と RNNT。多言語で日本語を含む | エンコーダ文脈をキャッシュし、新しい音声チャンクだけを処理する。並列 1,000 リクエスト超でも低遅延を保つ（NVIDIA の主張） | ストリーミング用エンジン候補。DeNA の相づち版がある |
| **Nemotron 3.5 Transcribe** | 2026 後半 | 指示で制御できる音声LLM（約 30B 級） | 逐語指定（フィラーや繰り返しを含める）や、「音声に裏付けがある場合だけ使う」条件付きの専門用語リストを指示できる。日本語で専門用語の正解率が 31.5% → 66.7%（Classmethod が自社音声で検証）。Open ASR Leaderboard の平均 WER は 6.13%（2026-11 のブログ時点） | 逐語方針を明示的に指定する設計の参考。大型なので研究用 GPU で使う位置づけ |

商用API（MAI-Transcribe、ElevenLabs Scribe v3、GPT-Transcribe、Gemini）も日本語で上位に入るとされます。ただし、ローカル優先・来歴固定という本プロジェクトの原則とは合わないので、比較の参照値にとどめます。

日本語の音声対話モデル（LLM-jp-Moshi-v1、Haru-4B / Haru-122B-A10B-Preview）も公開されました。これらは全二重の対話生成モデルです。Haru の公式リポジトリ（`higurashi-ai/Haru`、2026-12-04 時点のコミット `69442f2`）を読んだ限り、テキストの流れはモデル自身の発話で、ユーザー音声を書き起こす機能はありません（Haru-122B は Qwen3.5-122B-A10B からの継続事前学習、Apache-2.0）。このため書き起こしエンジンには使わず、ストリーミングや相づちのタイミング設計の参考にします。

## 2. 研究トピック別の動向

### 2.1 ベンチマークの読み方と「ベンチマーク最適化」

- [Towards Quantifying Benchmark Optimization in ASR Models (arXiv:2608.19936)](https://arxiv.org/pdf/2608.19936) は、音声と参照文が食い違う箇所で、モデルが参照側の誤りを再現する現象を測りました。調べた 11 モデルのうち 6 モデルが誤った参照を 18〜30% の割合で再現し、WER が低いモデルほどこの傾向が強いと報告しています。測定手段として、参照文の不一致、数字をマスクした音声での回復、表記の切り替えの3つを使っています。Open ASR Leaderboard にも「Benchmark fitting」タブが追加されました。
- これは、本リポジトリの Issue #53（数字の音声を消したり差し替えたりして、聞こえない内容の補完を測る）と同じ問題意識です。v1.0 の評価に「聞こえない内容を作っていないか」の検査として入れます。

### 2.2 日本語の評価指標

- [Lenient Evaluation of Japanese Speech Recognition (arXiv:2306.04530)](https://arxiv.org/abs/2306.04530) は、参照文のもっともらしい別表記を lattice にして評価しました。ドメインによって CER が 2.4〜3.1 ポイント下がり、提案した表記の 95.4% を評価者が妥当と判定しています。
- asr-ja-bench v1.1 は CER を3種類に分けています。
  - strict CER：書かれたとおりに比べる。漢字と仮名の違いも誤りに数える
  - flex CER：正しい漢字・仮名の表記差は無視する。同音異義の誤りは数える
  - kana CER：読みで比べる。音として正しく聞き取れたかだけを測る
- [asr-ja_evalkit](https://github.com/ouktlab/asr-ja_evalkit) は、UniDic と MeCab で表記ゆれを正規化してから sclite で CER を出すツールです。
- [Neosophie の評価記事](https://neosophie.com/en/blog/20260421-asr-evaluation) は、CER だけでなく名詞と固有名詞の F1 も見るべきだとしています。CER では上位のモデルが固有名詞 F1 では下位になる例が出ています。
- 本リポジトリには既に strict / lenient CER、kana-CER、mora 誤り率、意味的に重要な誤りの数があります。v1.0 ではこれを上の3種の CER、固有名詞 F1、相づち・フィラーの検出率、非音声での幻聴率に揃えます。

### 2.3 逐語性（フィラー・相づち・言い直し）

- DeNA は、相づちの取りこぼしを追加学習で減らしました（Nemotron 版で 54.8% → 17.3%）。
- Nemotron 3.5 Transcribe は、プロンプトで逐語の方針を指定できます（"verbatim, including fillers and repetitions"）。
- [Transcription Policy as a Latent Variable](https://huggingface.co/papers/2607.18934) は、文字起こしの方針をデコーダのタスクトークンで制御しました。英語だけで学習しても、ドイツ語の言い淀み F1 が 10% → 79% になったと報告しています。
- 日本語専用の逐語性ベンチマークは、この調査では見つかりませんでした。本リポジトリのフィラー評価（`filler_event_score`）と相づち評価は、v1.0 の評価基盤として残す価値があります。

### 2.4 非音声での幻聴

- DeNA は、雑音だけの音声を空の正解で学習させ、Parakeet 版と Haas 版の誤出力を抑えました。
- [Whisper-CD (arXiv:2603.06193)](https://arxiv.org/abs/2603.06193) は、学習なしで使える対照デコーディングです。ガウス雑音・無音・時間ずらしで作った負例の logit と、元音声の logit を対比させます。
- 実務的な対策は、音声区間検出（VAD）を前段に置くことです。no-speech のしきい値を上げすぎると、小さな声の本物の発話まで落ちます。
- 本リポジトリには既に loop guard（反復や圧縮率による検出）があります。v1.0 では VAD の段と非音声評価セットを加えます。

### 2.5 文脈バイアス（固有名詞・専門用語）

- 2026 年の主流は「検索してからプロンプトに注入する」方式です。
  - [CLAR (arXiv:2603.25460)](https://arxiv.org/abs/2603.25460)：CIF で音声内のホットワード位置を特定する検索器を作り、上位の語だけを音声LLMへ渡す
  - [GLCLAP と GRPO (arXiv:2512.21828)](https://arxiv.org/abs/2512.21828)：検索と強化学習で大語彙のバイアスを学習する
- Qwen3-ASR はシステムプロンプトで文脈を渡せます。Nemotron Transcribe は「音声に裏付けがある場合だけ使う」という条件付きで用語を渡せます。Haas-ja には語彙ブーストがあります。
- 本リポジトリの `ContextCatalog`（凍結カタログからの検索、一致がなければ注入しない、プライバシーに配慮した受領記録）は、この流れと一致しています。v1.0 では、各エンジン固有の注入方法へ橋渡しする層だけを足します。

### 2.6 LLM による後段の誤り訂正（GER）

- Apple の [Revisiting ASR Error Correction with Specialized Models (arXiv:2405.15216)](https://arxiv.org/abs/2405.15216)（2026-03 改訂版）は、音響の証拠を保ったままだと LLM がかえって性能を落としやすいと報告しています。15 分の 1 のパラメータ数の専用モデルで、幻聴を出さずに対抗できたとしています。
- [Chain of Correction (arXiv:2504.01519)](https://arxiv.org/abs/2504.01519) は、長文を区間ごとに訂正し、しきい値で訂正しすぎと訂正不足を調整します。[三段階の枠組み (arXiv:2505.24347)](https://arxiv.org/abs/2505.24347) は、誤りを事前に検出してから推論で検証します。
- 研究全体として、訂正のしすぎと幻聴は未解決の課題として扱われています。本リポジトリの計測でも、学習済みリランカーと Semantic MBR に改善はありませんでした。そのため v1.0 の中核に LLM での書き換えは入れません。

### 2.7 複数ASRの統合

- [arXiv:2603.16411](https://arxiv.org/abs/2603.16411) は、単一モデルの N-best から ROVER や LLM で選ぶ方式を比べ、固有表現の訂正では LLM での選択が良いと報告しています。全体の WER は維持にとどまります。
- 本リポジトリの計測では、別のASRとの一致を証拠として使っても、別ASRの候補を足しても、改善しないか悪化しました。
- そこで v1.0 では、2エンジンの不一致を「暫定扱い（provisional）にする判断材料」としてだけ使い、文字列の書き換えには使いません。

### 2.8 信頼度推定

- [Whisper はノイズ下で過信する (arXiv:2509.07195)](https://arxiv.org/abs/2509.07195) ので、温度スケーリングで補正します。
- 他に、Whisper のデコーダを信頼度推定器に転用する手法（[arXiv:2502.13446](https://arxiv.org/abs/2502.13446)）と、ビームの順位情報を使う軽量な信頼度推定（[arXiv:2607.29299](https://arxiv.org/pdf/2607.29299)）があります。
- 「校正していないスコアは確率ではない」という本リポジトリの規約は、そのまま維持します。校正はエンジンとプロファイルごとに、未使用のデータで行います。

### 2.9 効率

- 音声LLM 型の ASR では、CTC エンコーダの出力を下書きにした自己投機デコーディング（[arXiv:2603.11243](https://arxiv.org/pdf/2603.11243)）が出ています。
- エッジ向けでは、speech.cpp（GGUF）が DeNA の3モデルに対応しました。他に sherpa-onnx と CoreML への変換もあります。

## 3. 結論：v1.0 で採るもの・採らないもの

| 動向 | v1.0 で採るもの | 採らないもの |
|---|---|---|
| 最大の改善要因はエンジンの選択と追加学習（外部報告と本リポジトリの計測が一致） | 差し替え可能なエンジン層。モデルの固定 ID、エンジンごとの extras とロックファイル | 後段で証拠を積み上げて精度を稼ぐ設計 |
| 逐語方針を制御できるエンジン | 文字起こし方針（`TranscriptionPolicy`）を明示し、守れないエンジンは「非対応」と宣言する | 方針を暗黙に扱うこと |
| 非音声の幻聴対策 | VAD の段、非音声評価セット、雑音で学習済みのモデル（DeNA 版）の比較 | — |
| 検索してから注入する文脈バイアス | `ContextCatalog` から各エンジン固有の注入へ橋渡し、固有名詞 F1 と妨害語ありの比較 | カタログ全体を無条件に注入すること |
| LLM による誤り訂正（GER） | 研究用に、読みやすい文章（normalized）側だけに置く | observed を書き換えること |
| 複数ASRの統合 | 不一致を暫定扱いの判断材料にする | 一致を確率として扱うこと、文字列の書き換え |
| ベンチマーク最適化の検出 | 数字をマスクした検査、参照不一致の検査 | — |
| 日本語の評価指標 | strict / flex / kana の CER、固有名詞 F1、相づち・フィラー、幻聴率 | 単一の CER だけで判断すること |

## 出典

- DeNA: [DeNA Engineering ブログ（原典、未取得）](https://engineering.dena.com/blog/2026/11/asr-finetuning-voice-dialogue/), [gihyo.jp](https://gihyo.jp/article/2026/11/dena-speech-recognition-models), [PC Watch](https://pc.watch.impress.co.jp/docs/news/2159894.html), [GIGAZINE](https://gigazine.net/news/20261130-dena-ai-asr/), [speech.cpp 0.11.4](https://nyosegawa.com/posts/speech-cpp-0-11-4-dena-dialogue-asr/), [dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue](https://huggingface.co/dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue)
- Haas-ja: [公式コード third-intelligence/Haas-ASR（コミット acc614f を確認）](https://github.com/third-intelligence/Haas-ASR), [評価指標 jacer](https://github.com/third-intelligence/jacer), [モデルカード（未取得）](https://huggingface.co/third-intelligence/Haas-ja-v1.0), [Third Intelligence 発表](https://third-intelligence.com/ja/posts/haas-ja-v1-release), [GIGAZINE](https://gigazine.net/news/20261102-haas-ja-v1-asr/), [AlphaSignal](https://alphasignal.ai/news/third-intelligence-s-haas-ja-v1-0-beats-gpt-transcribe-on-japanese-speech-at)
- Nemotron: [nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), [Nemotron 3.5 Transcribe](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/), [HF ブログ](https://huggingface.co/blog/nvidia/nemotron-transcribe-granary), [Classmethod 専用語検証](https://dev.classmethod.jp/articles/nemotron-35-transcribe-japanese-context-terms/)
- 日本語比較: [HEROZ](https://techblog.heroz.jp/entry/2026/08/18/120000), [Neosophie](https://neosophie.com/en/blog/20260226-japanese-asr-benchmark), [Neosophie IT 用語](https://neosophie.com/en/blog/20260414-it-asr-benchmark), [Classmethod L40S](https://dev.classmethod.jp/articles/japanese-asr-l40s-fleurs-benchmark/), [Nishika フィラー](https://zenn.dev/team_nishika/articles/9dae64f1b2ad20)
- 汎用: [Open ASR Leaderboard 論文](https://arxiv.org/html/2510.06961v1), [ThinkScribe 2026-11](https://thinkscribe.ai/en/blog/open-speech-recognition-models-2026), [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- 日本語音声対話: [LLM-jp-Moshi-v1（NII）](https://www.nii.ac.jp/news/release/2026/0225.html), [Haru 公式コード（コミット 69442f2 を確認）](https://github.com/higurashi-ai/Haru), [Haru-122B-A10B-Preview](https://gigazine.net/news/20261204-haru-122b-a10b-preview/)
- 音声LLM: [Atotti/ja-speech-llm（コミット b04d506 を確認）](https://github.com/Atotti/ja-speech-llm), [モデルカード（未取得）](https://huggingface.co/Atotti/llm-jp-4-8b-speech-asr)
