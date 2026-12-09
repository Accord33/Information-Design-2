# Information-Design-2

函館で一人暮らしをしている未来大生が、AIフレンド「ハル」と音声で話せるプロトタイプです。Mac のターミナルで動きます。Windows でもヘッドホンを使えば動きます（[Windows で使う](#windows-で使う)）。確かめたいのは、話していて自然かどうかです。

## しくみ

1. マイクの音声を moonshine-voice の日本語ストリーミング認識（端末内で動く）で文字にする。話し終わりは moonshine の発話区間の判定で決める。
2. 直近20往復の会話履歴と一緒に DeepSeek（`deepseek-flash`、思考モードなし）へストリーミングで送る。
3. 返ってきた文字を「。」「！」「？」「改行」で区切り、1文できるごとに音声合成（暫定で ElevenLabs、API キーがなければ端末内の moonshine-voice）に渡す。返答の最初の文だけは「、」でも区切る。文章の生成と音声の生成は並行して進み、合成した音声は届いた分から再生する。
4. AIが話している途中でユーザーの声が文字になったら、再生と生成を止めて、新しい発言を聞く。

録音と再生は AVAudioEngine で行い、macOS のエコーキャンセル（Voice Processing I/O）を使います。スピーカーで鳴らした AI の声はマイク入力から差し引かれるので、スピーカーでも AI が自分の声で話を止めません。

起動をまたいだ記憶やネット検索はありません。

## 準備

```bash
uv sync
```

DeepSeek の API キーは環境変数 `DEEPSEEK_API_KEY`（または `DEEPSEEK_API`）から読みます。`.env` に書いた場合は次のように起動します。`.env` はコミットしません。

```bash
uv run --env-file .env ai-friend
```

1Password CLI を使う場合は、`.env` に `DEEPSEEK_API_KEY=op://<保管庫>/<項目>/<フィールド>` と書き、`op run --env-file .env -- uv run ai-friend` で起動します。

初回の起動では、音声認識と音声合成のモデル（約250MB）をダウンロードします。

### 音声合成（ElevenLabs）

音声合成は暫定で ElevenLabs を使います。`.env` に次のように書きます。`ELEVENLABS_API_KEY` がなければ、これまでどおり moonshine-voice で合成します。

```bash
ELEVENLABS_API_KEY=...
ELEVENLABS_VOICE_ID=...   # 省略時はドキュメントの例の声（英語話者）
ELEVENLABS_MODEL=...      # 省略時は eleven_flash_v2_5
```

声の ID は `uv run --env-file .env ai-friend --list-voices` で一覧を出して選びます。ElevenLabs の Voice Library で日本語の声を自分のアカウントに追加すると、一覧に出ます。

音声合成は `src/ai_friend/speech.py` の `TTSEngine`（`sample_rate`、`warm_up`、`stream`、`close`）の形をしていれば差し替えられます。Irodori-TTS などを足すときはこの形に合わせ、`--tts` の選択肢に加えます。

## 使い方

スピーカーでもヘッドホンでも使えます。

```bash
uv run ai-friend --list-devices              # 入出力デバイスの一覧（左の数字がデバイスID。macOS では CoreAudio のID）
uv run --env-file .env ai-friend --input 80 --output 73
uv run --env-file .env ai-friend --input "MacBook" --latency-log latency.jsonl
```

| オプション | 内容 |
| --- | --- |
| `--input` / `--output` | 入出力デバイスのIDか名前の一部。省略時は OS の既定 |
| `--no-echo-cancel` | エコーキャンセルを使わない。このときは `--input` / `--output` を使えず、macOS の既定のデバイスを使う。macOS 以外では指定しなくても常にエコーキャンセルなし |
| `--tts` | 音声合成。`elevenlabs` か `moonshine`（既定: `ELEVENLABS_API_KEY` があれば `elevenlabs`） |
| `--voice` | 声。moonshine では声の名前（既定: `kokoro_jf_alpha`）、ElevenLabs では voice ID（既定: `ELEVENLABS_VOICE_ID`）。`--list-voices` で一覧を出す |
| `--model` | DeepSeek のモデル（既定: `deepseek-flash`） |
| `--vad-window` | 話し終わりの判定に使う窓の長さ（秒、既定 0.5）。0.3 では文と文の間の短い間で発話が切れた |
| `--update-interval` | 認識の途中結果を更新する間隔（秒、既定 0.3）。割り込みへの反応の速さに効く |
| `--latency-log` | 1ターンごとの遅延を JSON Lines で追記する |

### AirPods で使う

AirPods を Mac につなぐと、ふつうは入力も出力も macOS の既定になるので、オプションなしで起動すれば AirPods で話せます。既定になっているかは `--list-devices` の「(既定)」で確かめます。

明示して選ぶときは名前の一部を渡します。デバイスIDはつなぎ直すと変わることがあるので、名前で指定するほうが確実です。

```bash
uv run --env-file .env ai-friend --input AirPods --output AirPods
```

AirPods のマイクを使うと Bluetooth が通話用のモードに切り替わり、AI の声の音質が落ちます。音質を優先するときは、入力を Mac のマイクにして出力だけ AirPods にします。

```bash
uv run --env-file .env ai-friend --input MacBook --output AirPods
```

終了は Ctrl+C です。

### Windows で使う

Windows にはエコーキャンセルがないので、ヘッドホンで使ってください。スピーカーで鳴らすと AI の声をマイクが拾い、AI が自分の声で話を止めます。起動のしかたとオプションは macOS と同じです。

- 録音と再生は sounddevice（PortAudio）で行います。`uv sync` で入ります。
- `--list-devices` に出るのは既定のホストAPI（ふつうは MME）のデバイスだけで、番号は sounddevice のデバイス番号です。
- Windows の実機ではまだ試していません。macOS の上で同じ経路（sounddevice での録音・再生）を動かして確かめただけです。

## 遅延の表示

1ターンごとに、次の区間の時間（秒）を表示します。

- 話し終わり→認識の確定（音声の時刻から推定）
- 確定→LLM の最初の1文字
- 最初の1文字→最初の文を音声合成に渡す
- 最初の文→再生開始
- 合計（話し終わり→再生開始）

2026-12-07 に、macOS の `say` で作った音声を実時間で流して測った結果は次のとおりです（音声合成は moonshine）。

- DeepSeek の最初の1文字まで：中央値 0.43 秒
- 話し終わりから確定まで：0.6〜0.8 秒
- 話し終わりから再生開始まで：約 1.2〜1.5 秒

実際のマイク入力ではまだ測っていません。

## テスト

```bash
uv run pytest
```

自動テストは、文の区切り処理（`src/ai_friend/splitter.py`）と、音声合成から再生への受け渡し（届いた分から再生すること、割り込みで残りを捨てること、ElevenLabs の PCM の変換）です。ElevenLabs の API そのものはテストで呼びません。

## 注意

- moonshine-voice は英語以外のモデルを読み込むとき、非商用ライセンス（Moonshine Community License）の注意を表示します。README では、非商用なのは旧型の非ストリーミングモデルだけとされています。このプロトタイプでは問題ありませんが、公開や商用利用の前に確かめてください。
- 周りで人が話していると、その声でも AI の話が止まります。エコーキャンセルが差し引くのは AI の声と、同じスピーカーで鳴っているほかのアプリの音だけです。
- エコーキャンセルの実装上の注意（初期化の順番、デバイスの指定方法）は `src/ai_friend/voice_io.py` の先頭に書いてあります。macOS 以外の録音と再生は `src/ai_friend/voice_io_portaudio.py` です。
