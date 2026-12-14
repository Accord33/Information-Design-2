"""音声認識（moonshine-voice）と音声合成（Irodori-TTS か moonshine-voice）を録音・再生（VoiceIO / PortAudioIO）につなぐ。"""

import importlib.util
import queue
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from moonshine_voice import TextToSpeech, Transcriber, get_model_for_language

if TYPE_CHECKING:
    from ai_friend.voice_io import VoiceIO
    from ai_friend.voice_io_portaudio import PortAudioIO

TTS_LANGUAGE = "ja-jp"
STT_LANGUAGE = "ja"
DEFAULT_VOICE = "kokoro_jf_alpha"


class TTS(Protocol):
    def synthesize(self, text: str, tags: str = "") -> tuple[np.ndarray, int]: ...
    def close(self) -> None: ...


class MoonshineTTS:
    """moonshine-voice の音声合成。感情のタグは使わない。"""

    def __init__(self, voice: str) -> None:
        self._tts = TextToSpeech().language(TTS_LANGUAGE).voice(voice)
        self._tts.load()

    def synthesize(self, text: str, tags: str = "") -> tuple[np.ndarray, int]:  # noqa: ARG002
        samples, sample_rate = self._tts.synthesize(text)
        return np.asarray(samples, dtype=np.float32), int(sample_rate)

    def close(self) -> None:
        self._tts.close()


def load_tts(
    engine: str,
    voice: str = DEFAULT_VOICE,
    steps: int | None = None,
    checkpoint: str | None = None,
    ref: Path | None = None,
    device: str | None = None,
    dump_dir: Path | None = None,
) -> tuple[TTS, int]:
    """音声合成を読み込み、1回合成して準備を済ませる。出力のサンプルレートも返す。"""
    if engine == "irodori" and importlib.util.find_spec("irodori_tts") is None:
        print(
            "Irodori-TTS が入っていないので moonshine で読み上げます（uv sync --extra irodori で入ります）。",
            file=sys.stderr,
        )
        engine = "moonshine"
    if engine == "moonshine":
        tts: TTS = MoonshineTTS(voice)
    else:
        from ai_friend import irodori

        tts = irodori.IrodoriTTS(
            checkpoint=checkpoint or irodori.DEFAULT_CHECKPOINT,
            ref_wav=ref or irodori.DEFAULT_REF,
            num_steps=steps,
            device=device,
            dump_dir=dump_dir,
        )
    _, sample_rate = tts.synthesize("こんにちは")
    return tts, int(sample_rate)


class Listener:
    """VoiceIO から届く音声を moonshine の認識ストリームに流す。

    音声はオーディオスレッドからキューに積むだけにし、認識は専用のスレッドで行う
    （MicTranscriber と同じ作り）。
    """

    def __init__(self, on_event: Callable, update_interval: float, vad_window: float) -> None:  # noqa: ANN001
        model_path, model_arch = get_model_for_language(STT_LANGUAGE)
        self._transcriber = Transcriber(model_path, model_arch, options={"vad_window_duration": vad_window})
        self._stream = self._transcriber.create_stream(update_interval)
        self._stream.add_listener(on_event)
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._stream.start()
        self._thread.start()

    def add_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        self._queue.put((samples, sample_rate))

    def _run(self) -> None:
        while True:
            items = [self._queue.get()]
            while True:
                try:
                    items.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            if any(item is None for item in items):
                return
            self._stream.add_audio(np.concatenate([s for s, _ in items]), items[0][1])

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=2)
        self._stream.stop()
        self._stream.close()
        self._transcriber.close()


class Speaker:
    """文を受け取り、合成して順に再生する。合成と再生は並行して進む。

    Conversation からは say / stop / is_talking / on_playback_start だけを使う。
    """

    def __init__(self, tts: TTS, io: "VoiceIO | PortAudioIO") -> None:
        self._tts = tts
        self._io = io
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._generation = 0
        self._synthesizing = False
        self.on_playback_start: Callable[[float], None] | None = None
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str, tags: str = "") -> None:
        """text を読み上げる。tags は文の頭に付ける Irodori-TTS のタグ（例: "[cheerful]"）。"""
        with self._lock:
            self._queue.put((self._generation, text, tags))

    def stop(self) -> None:
        with self._lock:
            self._generation += 1
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        self._io.stop_playback()

    def is_talking(self) -> bool:
        with self._lock:
            busy = self._synthesizing or not self._queue.empty()
        return busy or self._io.is_playing()

    def _run(self) -> None:
        while True:
            generation, text, tags = self._queue.get()
            with self._lock:
                if generation != self._generation:
                    continue
                self._synthesizing = True
            try:
                samples, sample_rate = self._tts.synthesize(text, tags)
                # stop() と入れ違って、止めたあとの音を鳴らさないようロックの中で予約する。
                with self._lock:
                    if generation == self._generation:
                        self._io.play(np.asarray(samples, dtype=np.float32), int(sample_rate), self.on_playback_start)
            finally:
                with self._lock:
                    self._synthesizing = False
