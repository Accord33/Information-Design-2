# Information-Design-2

函館で一人暮らしをしている未来大生が、AIフレンド「ハル」と音声で話せるプロトタイプです。Mac のターミナルで動きます。Windows でもヘッドホンを使えば動きます（[Windows で使う](#windows-で使う)）。確かめたいのは、話していて自然かどうかです。

## しくみ

1. マイクの音声を moonshine-voice の日本語ストリーミング認識（端末内で動く）で文字にする。話し終わりは moonshine の発話区間の判定で決める。
2. 直近20往復の会話履歴と一緒に DeepSeek（`deepseek-flash`、思考モードなし）へストリーミングで送る。
3. 返ってきた文字を「。」「！」「？」「改行」で区切り、1文できるごとに音声合成（Irodori-TTS、入っていなければ moonshine-voice）に渡す。返答の最初の文だけは「、」でも区切る。文章の生成と音声の生成は並行して進む。
   - DeepSeek には返答の最初に感情のラベル（`<happy>` `<sympathetic>` `<sleepy>` など）を1つ書かせる。ラベルは表示も読み上げもせず、Irodori-TTS のタグ（`[cheerful and friendly]` など）に変えて、その返答の読み方に使う。ラベルとタグの対応は `src/ai_friend/emotion.py` にある。
4. AIが話している途中でユーザーの声が文字になったら、再生と生成を止めて、新しい発言を聞く。

録音と再生は AVAudioEngine で行い、macOS のエコーキャンセル（Voice Processing I/O）を使います。スピーカーで鳴らした AI の声はマイク入力から差し引かれるので、スピーカーでも AI が自分の声で話を止めません。

起動をまたいだ記憶やネット検索はありません。

## 準備

```bash
uv sync --extra irodori
```

`--extra irodori` で音声合成の Irodori-TTS（と PyTorch）が入ります。付けずに `uv sync` だけにすると、軽い moonshine-voice の音声合成で動きます（日本語の読みやアクセントは弱い）。

DeepSeek の API キーは環境変数 `DEEPSEEK_API_KEY`（または `DEEPSEEK_API`）から読みます。`.env` に書いた場合は次のように起動します。`.env` はコミットしません。

```bash
uv run --env-file .env ai-friend
```

1Password CLI を使う場合は、`.env` に `DEEPSEEK_API_KEY=op://<保管庫>/<項目>/<フィールド>` と書き、`op run --env-file .env -- uv run ai-friend` で起動します。

初回の起動では、音声認識と音声合成のモデルをダウンロードします。Irodori-TTS のモデルは約4.8GB です（Hugging Face のキャッシュに保存され、2回目からは使い回します）。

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
| `--tts` | 音声合成のエンジン。`irodori`（既定）か `moonshine` |
| `--tts-steps` | Irodori-TTS のステップ数。少ないほど速く、音は粗くなる（既定: MeanFlow 版は 4） |
| `--tts-checkpoint` | Irodori-TTS のモデル（既定: `Aratako/Irodori-TTS-v5-Small-MF`） |
| `--tts-ref` | 声を決める参照音声（既定: 同梱の `src/ai_friend/assets/haru_ref.flac`） |
| `--tts-device` | Irodori-TTS を動かすデバイス。`cuda` / `mps` / `cpu`（既定: 自動で選ぶ） |
| `--tts-dump` | 合成した音声を WAV で保存するフォルダ。声の調整で聞き返すときに使う |
| `--voice` | `--tts moonshine` のときの声。`--list-voices` で一覧を出す（既定: `kokoro_jf_alpha`） |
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

2026-12-07 に、macOS の `say` で作った音声を実時間で流して測った結果は次のとおりです。

- DeepSeek の最初の1文字まで：中央値 0.43 秒
- 話し終わりから確定まで：0.6〜0.8 秒
- 話し終わりから再生開始まで：約 1.2〜1.5 秒

実際のマイク入力ではまだ測っていません。

## テスト

```bash
uv run pytest
```

自動テストは、文の区切り処理（`src/ai_friend/splitter.py`）と感情ラベルの読み取り（`src/ai_friend/emotion.py`）だけです。

## 音声合成（Irodori-TTS）

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（MIT）の MeanFlow 版 `Aratako/Irodori-TTS-v5-Small-MF` を使います。少ないステップ（既定 4）で、40ステップの元のモデルに近い読みと声の再現になるように蒸留されたモデルです。

- 声は参照音声 `src/ai_friend/assets/haru_ref.flac` で決まります。これは元のモデル（`Aratako/Irodori-TTS-v5-Small`）に声の説明文（Voice caption）を渡して作った架空の声で、実在の人の声ではありません。差し替えるときは `--tts-ref` で 1秒〜2分の、1人だけが話している雑音のない音声を渡します。参照音声の話し方（落ち着いている、はしゃいでいる）も声に移ります。
- 話し方は、Style caption（`src/ai_friend/irodori.py` の `STYLE_CAPTION`）と、文の頭に付ける感情のタグで決まります。
- 乱数のシードを固定しているので、同じ文と同じタグなら同じ音声になります。
- デバイスは、CUDA があれば CUDA（bf16）、Apple Silicon なら MPS（fp32）、どちらもなければ CPU（fp32）を使います。fp32 ではモデルだけで約5GBのメモリを使います。
- 出力には Irodori-TTS が SilentCipher の電子透かし（AI 生成の目印）を入れます。
- 計測（3秒ほどの文、MeanFlow 前の RF 版）：Intel Core i5-12400F の CPU で 8ステップ 5.8秒、16ステップ 8.7秒、40ステップ 17.5秒。MeanFlow 版の 4ステップはこれより速く、M2 の MPS ではまだ測っていません。

## 注意

- moonshine-voice は英語以外のモデルを読み込むとき、非商用ライセンス（Moonshine Community License）の注意を表示します。README では、非商用なのは旧型の非ストリーミングモデルだけとされています。このプロトタイプでは問題ありませんが、公開や商用利用の前に確かめてください。
- 周りで人が話していると、その声でも AI の話が止まります。エコーキャンセルが差し引くのは AI の声と、同じスピーカーで鳴っているほかのアプリの音だけです。
- エコーキャンセルの実装上の注意（初期化の順番、デバイスの指定方法）は `src/ai_friend/voice_io.py` の先頭に書いてあります。macOS 以外の録音と再生は `src/ai_friend/voice_io_portaudio.py` です。
