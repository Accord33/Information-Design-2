"""AIフレンドと音声で話すプロトタイプ（ターミナル版）。"""

import argparse
import signal
import sys
import threading
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from ai_friend.llm import DEFAULT_MODEL
    from ai_friend.speech import DEFAULT_VOICE

    p = argparse.ArgumentParser(prog="ai-friend", description="AIフレンドと音声で話す")
    p.add_argument("--list-devices", action="store_true", help="入出力デバイスの一覧を出して終わる")
    p.add_argument("--input", help="入力デバイスのIDか名前の一部（省略時は OS の既定）")
    p.add_argument("--output", help="出力デバイスのIDか名前の一部（省略時は OS の既定）")
    p.add_argument(
        "--no-echo-cancel",
        action="store_true",
        help="macOS のエコーキャンセルを使わない（ヘッドホンで、録音に処理をかけたくないとき）。macOS 以外では常にエコーキャンセルなし",
    )
    p.add_argument(
        "--tts",
        choices=["irodori", "moonshine"],
        default="irodori",
        help="音声合成のエンジン（既定: irodori）。moonshine は軽いが日本語の読みが弱い",
    )
    p.add_argument(
        "--tts-steps",
        type=int,
        help="Irodori-TTS のサンプリングのステップ数。少ないほど速い（既定: MeanFlow 版は 4、RF 版は 40）",
    )
    p.add_argument(
        "--tts-checkpoint",
        help="Irodori-TTS のモデル（Hugging Face のリポジトリ名かファイル。既定: Aratako/Irodori-TTS-v5-Small-MF）",
    )
    p.add_argument("--tts-ref", type=Path, help="Irodori-TTS の声を決める参照音声（既定: 同梱のハルの声）")
    p.add_argument("--tts-device", help="Irodori-TTS を動かすデバイス（cuda / mps / cpu。既定: 自動）")
    p.add_argument("--tts-dump", type=Path, help="合成した音声を WAV で保存するフォルダ（声の調整用）")
    p.add_argument(
        "--voice", default=DEFAULT_VOICE, help=f"--tts moonshine のときの日本語の声（既定: {DEFAULT_VOICE}）"
    )
    p.add_argument("--list-voices", action="store_true", help="moonshine の日本語の声の一覧を出して終わる")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"DeepSeek のモデル（既定: {DEFAULT_MODEL}）")
    p.add_argument(
        "--update-interval",
        type=float,
        default=0.3,
        help="音声認識の途中結果を更新する間隔（秒）。短いほど割り込みに早く反応する（既定: 0.3）",
    )
    p.add_argument(
        "--vad-window",
        type=float,
        default=0.5,
        help="話し終わりの判定に使う窓の長さ（秒）。短いほど早く確定するが、言いよどみで切れやすい（既定: 0.5）",
    )
    p.add_argument("--latency-log", type=Path, help="1ターンごとの遅延を JSON Lines で追記するファイル")
    return p


def main() -> None:
    args = build_parser().parse_args()

    from ai_friend import devices
    from ai_friend.speech import TTS_LANGUAGE

    if args.list_devices:
        print(devices.describe())
        return
    if args.list_voices:
        from moonshine_voice import list_tts_voices

        voices = list_tts_voices(TTS_LANGUAGE)
        for v in voices["present"]:
            print(f"{v}（ダウンロード済み）")
        for v in voices["downloadable"]:
            print(v)
        return

    from ai_friend.conversation import Conversation
    from ai_friend.display import Display
    from ai_friend.emotion import PROMPT as EMOTION_PROMPT
    from ai_friend.llm import DeepSeekChat
    from ai_friend.persona import SYSTEM_PROMPT
    from ai_friend.speech import Listener, Speaker, load_tts

    input_device = devices.resolve(args.input, "input")
    output_device = devices.resolve(args.output, "output")
    llm = DeepSeekChat(model=args.model)

    print("モデルを読み込んでいます（初回はダウンロードに時間がかかります）…", file=sys.stderr)
    tts, tts_rate = load_tts(
        args.tts,
        voice=args.voice,
        steps=args.tts_steps,
        checkpoint=args.tts_checkpoint,
        ref=args.tts_ref,
        device=args.tts_device,
        dump_dir=args.tts_dump,
    )
    llm.warm_up()

    display = Display(ai_name="ハル")
    # Conversation と Listener は互いを参照するので、イベントの受け口を後でつなぐ。
    handlers: list = []
    listener = Listener(lambda e: handlers[0](e), args.update_interval, args.vad_window)
    io_args = dict(
        on_audio=listener.add_audio,
        playback_rate=tts_rate,
        input_device=input_device.id if input_device else None,
        output_device=output_device.id if output_device else None,
    )
    if devices.IS_MAC:
        from ai_friend.voice_io import VoiceIO

        echo_cancel = not args.no_echo_cancel
        io = VoiceIO(**io_args, echo_cancel=echo_cancel)
    else:
        # macOS 以外にはエコーキャンセルがないので、ヘッドホンで使う前提。
        from ai_friend.voice_io_portaudio import PortAudioIO

        echo_cancel = False
        io = PortAudioIO(**io_args)
    speaker = Speaker(tts, io)
    conversation = Conversation(
        llm, speaker, display, SYSTEM_PROMPT + EMOTION_PROMPT, latency_log=args.latency_log
    )
    handlers.append(conversation.on_transcript_event)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    listener.start()
    io.start()
    conversation.mark_stream_started()
    if echo_cancel:
        mode = "エコーキャンセルあり"
    elif devices.IS_MAC:
        mode = "エコーキャンセルなし"
    else:
        mode = "エコーキャンセルなし。ヘッドホンを使ってください"
    print(f"話しかけてください（{mode}）。終了は Ctrl+C です。", file=sys.stderr)
    try:
        conversation.run(stop)
    finally:
        print("\n終了します。", file=sys.stderr)
        speaker.stop()
        io.close()
        listener.close()
        tts.close()
