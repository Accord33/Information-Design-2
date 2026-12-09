"""macOS 以外: sounddevice（PortAudio）による録音と再生。エコーキャンセルはない。

スピーカーで鳴らすと AI の声をマイクが拾い、AI が自分の声で話を止めてしまうので、
ヘッドホンで使う前提。VoiceIO（macOS 版）と同じメソッドを持つ。
"""

import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np
import sounddevice as sd


class PortAudioIO:
    def __init__(
        self,
        on_audio: Callable[[np.ndarray, int], None],
        playback_rate: int,
        input_device: int | None = None,
        output_device: int | None = None,
    ) -> None:
        self._on_audio = on_audio
        self._playback_rate = playback_rate
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()  # 予約したが、まだ鳴らし終えていない音

        try:
            self._in = sd.InputStream(
                device=input_device, channels=1, dtype="float32", blocksize=1024, callback=self._on_input
            )
            self._out = sd.OutputStream(
                device=output_device,
                samplerate=playback_rate,
                channels=1,
                dtype="float32",
                callback=self._on_output,
            )
        except sd.PortAudioError as e:
            raise SystemExit(f"オーディオデバイスを開けませんでした: {e}") from e
        self._input_rate = int(self._in.samplerate)

    # ---- 録音

    def _on_input(self, indata, frames, time_info, status) -> None:  # noqa: ANN001 - オーディオスレッドから呼ばれる
        self._on_audio(indata[:, 0].copy(), self._input_rate)

    def start(self) -> None:
        self._out.start()
        self._in.start()

    # ---- 再生

    def _on_output(self, outdata, frames, time_info, status) -> None:  # noqa: ANN001
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                chunk = self._chunks[0]
                n = min(len(chunk), frames - filled)
                out[filled : filled + n] = chunk[:n]
                filled += n
                if n == len(chunk):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = chunk[n:]
        out[filled:] = 0

    def play(self, samples: np.ndarray, sample_rate: int, on_start: Callable[[float], None] | None = None) -> None:
        if sample_rate != self._playback_rate:
            raise ValueError(f"再生のサンプルレートが違います: {sample_rate}")
        samples = np.asarray(samples, dtype=np.float32)
        if len(samples) == 0:
            return
        with self._lock:
            starts_now = not self._chunks
            self._chunks.append(samples)
        if starts_now and on_start is not None:
            on_start(time.perf_counter())

    def is_playing(self) -> bool:
        with self._lock:
            return bool(self._chunks)

    def stop_playback(self) -> None:
        with self._lock:
            self._chunks.clear()

    def close(self) -> None:
        self.stop_playback()
        for stream in (self._in, self._out):
            stream.stop()
            stream.close()
