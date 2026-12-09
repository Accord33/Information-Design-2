"""音声認識（moonshine-voice）と音声合成を録音・再生（VoiceIO / PortAudioIO）につなぐ。

音声合成は TTSEngine の形をしていれば差し替えられる（moonshine と ElevenLabs のほか、
Irodori などを足すときもこの形に合わせる）。
"""

import queue
import sys
import threading
from collections.abc import Callable, Generator
from typing import TYPE_CHECKING, Protocol

import numpy as np
from moonshine_voice import TextToSpeech, Transcriber, get_model_for_language

if TYPE_CHECKING:
    from ai_friend.voice_io import VoiceIO
    from ai_friend.voice_io_portaudio import PortAudioIO

TTS_LANGUAGE = "ja-jp"
STT_LANGUAGE = "ja"
DEFAULT_VOICE = "kokoro_jf_alpha"


class TTSEngine(Protocol):
    """音声合成の差し替え口。stream は 1文の音声を、できた分から順に float32 で返す。"""

    sample_rate: int

    def warm_up(self) -> None: ...

    def stream(self, text: str) -> Generator[np.ndarray]: ...

    def close(self) -> None: ...


class MoonshineTTS:
    """端末内で動く moonshine-voice の音声合成。1文をまとめて合成して返す。"""

    def __init__(self, voice: str | None = None) -> None:
        self._tts = TextToSpeech().language(TTS_LANGUAGE).voice(voice or DEFAULT_VOICE)
        self._tts.load()
        _, sample_rate = self._tts.synthesize("こんにちは")
        self.sample_rate = int(sample_rate)

    def warm_up(self) -> None:
        pass

    def stream(self, text: str) -> Generator[np.ndarray]:
        samples, sample_rate = self._tts.synthesize(text)
        if int(sample_rate) != self.sample_rate:
            raise RuntimeError(f"音声合成のサンプルレートが変わりました: {sample_rate}")
        yield np.asarray(samples, dtype=np.float32)

    def close(self) -> None:
        self._tts.close()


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

    合成した音声は、届いた分から再生に回す（ElevenLabs のように少しずつ届く場合も、1文の
    合成が終わるのを待たない）。Conversation からは say / stop / is_talking /
    on_playback_start だけを使う。
    """

    def __init__(self, tts: TTSEngine, io: "VoiceIO | PortAudioIO") -> None:
        self._tts = tts
        self._io = io
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._generation = 0
        self._synthesizing = False
        self.on_playback_start: Callable[[float], None] | None = None
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str) -> None:
        with self._lock:
            self._queue.put((self._generation, text))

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
            generation, text = self._queue.get()
            with self._lock:
                if generation != self._generation:
                    continue
                self._synthesizing = True
            try:
                chunks = self._tts.stream(text)
                try:
                    for samples in chunks:
                        # stop() と入れ違って、止めたあとの音を鳴らさないようロックの中で予約する。
                        with self._lock:
                            if generation != self._generation:
                                break
                            if len(samples):
                                self._io.play(samples, self._tts.sample_rate, self.on_playback_start)
                finally:
                    chunks.close()
            except Exception as e:  # noqa: BLE001 - 1文の失敗で会話を止めない
                print(f"\n[エラー] 音声合成に失敗しました: {e}", file=sys.stderr)
            finally:
                with self._lock:
                    self._synthesizing = False
