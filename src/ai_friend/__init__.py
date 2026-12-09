"""AIフレンドと音声で話すプロトタイプ（ターミナル版）。"""

import argparse
import signal
import sys
import threading
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from ai_friend.llm import DEFAULT_MODEL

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
        choices=["elevenlabs", "moonshine"],
        help="音声合成（既定: ELEVENLABS_API_KEY があれば elevenlabs、なければ moonshine）",
    )
    p.add_argument(
        "--voice",
        help="声。moonshine は声の名前（既定: kokoro_jf_alpha）、elevenlabs は voice ID（既定: ELEVENLABS_VOICE_ID）",
    )
    p.add_argument("--list-voices", action="store_true", help="選んだ音声合成で使える声の一覧を出して終わる")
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

    from ai_friend import devices, tts_elevenlabs

    if args.list_devices:
        print(devices.describe())
        return
    engine = args.tts or ("elevenlabs" if tts_elevenlabs.api_key() else "moonshine")
    if args.list_voices:
        if engine == "elevenlabs":
            tts = tts_elevenlabs.ElevenLabsTTS()
            for voice_id, name in tts.list_voices():
                print(f"{voice_id}  {name}")
            tts.close()
        else:
            from moonshine_voice import list_tts_voices

            from ai_friend.speech import TTS_LANGUAGE

            voices = list_tts_voices(TTS_LANGUAGE)
            for v in voices["present"]:
                print(f"{v}（ダウンロード済み）")
            for v in voices["downloadable"]:
                print(v)
        return

    from ai_friend.conversation import Conversation
    from ai_friend.display import Display
    from ai_friend.llm import DeepSeekChat
    from ai_friend.persona import SYSTEM_PROMPT
    from ai_friend.speech import Listener, MoonshineTTS, Speaker

    input_device = devices.resolve(args.input, "input")
    output_device = devices.resolve(args.output, "output")
    llm = DeepSeekChat(model=args.model)

    print("モデルを読み込んでいます（初回はダウンロードに時間がかかります）…", file=sys.stderr)
    if engine == "elevenlabs":
        tts = tts_elevenlabs.ElevenLabsTTS(voice=args.voice)
    else:
        tts = MoonshineTTS(voice=args.voice)
    tts.warm_up()
    llm.warm_up()
    print(f"音声合成: {engine}", file=sys.stderr)

    display = Display(ai_name="ハル")
    # Conversation と Listener は互いを参照するので、イベントの受け口を後でつなぐ。
    handlers: list = []
    listener = Listener(lambda e: handlers[0](e), args.update_interval, args.vad_window)
    io_args = dict(
        on_audio=listener.add_audio,
        playback_rate=tts.sample_rate,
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
    conversation = Conversation(llm, speaker, display, SYSTEM_PROMPT, latency_log=args.latency_log)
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
