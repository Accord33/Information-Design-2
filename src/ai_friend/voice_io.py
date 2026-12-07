"""AVAudioEngine による録音と再生（macOS のエコーキャンセルつき）。

スピーカーで鳴らした AI の声をマイクが拾わないよう、macOS の Voice Processing I/O
（FaceTime などと同じ仕組み）を使う。再生した音を知っている同じエンジンで録音するので、
マイク入力からスピーカーの音を差し引ける。

注意点（2026-12-07 に確かめたこと）:
- 出力側のノード（mainMixerNode / outputNode）を先に作ってから Voice Processing を有効に
  しないと、起動時に -10875 で失敗する。
- デバイスの指定は AUAudioUnit.setDeviceID では効かず、AudioUnitSetProperty で
  kAudioOutputUnitProperty_CurrentDevice を設定すると切り替わる。
- Voice Processing を使わないときは入力と出力が1つの装置を共有していて、入力だけを
  切り替えられない（-10851）。そのためデバイス指定はエコーキャンセルありのときだけ受け付ける。
- Voice Processing は、ほかのアプリが同じスピーカーで鳴らした音（macOS の say など）も
  マイク入力から差し引くようだった。
- Voice Processing 有効時、入力は複数チャンネルで届き、処理済みの音声は先頭のチャンネルにある。
"""

import ctypes
import ctypes.util
import threading
import time
from collections.abc import Callable

import AVFoundation as AV
import numpy as np

_audio_toolbox = ctypes.CDLL(ctypes.util.find_library("AudioToolbox"))
_audio_toolbox.AudioUnitSetProperty.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32
]
_CURRENT_DEVICE = 2000  # kAudioOutputUnitProperty_CurrentDevice
_SCOPE_GLOBAL = 0
_INPUT_ELEMENT = 1
_OUTPUT_ELEMENT = 0
# 実際に再生し終えたときに完了通知を受ける（AVAudioPlayerNodeCompletionDataPlayedBack）。
_PLAYED_BACK = 2


def _set_device(node, element: int, device_id: int) -> None:  # noqa: ANN001
    value = ctypes.c_uint32(device_id)
    unit = node.audioUnit().pointerAsInteger
    status = _audio_toolbox.AudioUnitSetProperty(unit, _CURRENT_DEVICE, _SCOPE_GLOBAL, element, ctypes.byref(value), 4)
    if status != 0:
        raise SystemExit(f"デバイス {device_id} を設定できませんでした（OSStatus {status}）。")


class VoiceIO:
    def __init__(
        self,
        on_audio: Callable[[np.ndarray, int], None],
        playback_rate: int,
        input_device: int | None = None,
        output_device: int | None = None,
        echo_cancel: bool = True,
    ) -> None:
        self._on_audio = on_audio
        self._engine = AV.AVAudioEngine.alloc().init()
        # Voice Processing を有効にする前に出力側を作っておく（モジュールの説明を参照）。
        mixer = self._engine.mainMixerNode()
        output = self._engine.outputNode()
        self._input = self._engine.inputNode()
        if not echo_cancel and (input_device is not None or output_device is not None):
            # Voice Processing を使わないとき、AVAudioEngine は入力と出力で1つの装置を共有し、
            # 入力だけを別のデバイスに切り替えられない。
            raise SystemExit(
                "--no-echo-cancel のときは --input / --output を使えません。"
                "macOS の「システム設定 > サウンド」で既定のデバイスを選んでください。"
            )
        if echo_cancel:
            ok, err = self._input.setVoiceProcessingEnabled_error_(True, None)
            if not ok:
                raise SystemExit(f"エコーキャンセルを有効にできませんでした: {err}")
            # 既定では、ほかのアプリの音が小さくされる。それを最小にする。
            self._input.setVoiceProcessingOtherAudioDuckingConfiguration_(
                AV.AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
                    False, AV.AVAudioVoiceProcessingOtherAudioDuckingLevelMin
                )
            )
        if input_device is not None:
            _set_device(self._input, _INPUT_ELEMENT, input_device)
        if output_device is not None:
            _set_device(output, _OUTPUT_ELEMENT, output_device)

        self._player = AV.AVAudioPlayerNode.alloc().init()
        self._engine.attachNode_(self._player)
        self._play_format = AV.AVAudioFormat.alloc().initStandardFormatWithSampleRate_channels_(playback_rate, 1)
        self._engine.connect_to_format_(self._player, mixer, self._play_format)

        self._lock = threading.Lock()
        self._pending = 0  # 予約したが、まだ鳴らし終えていないバッファの数
        self._generation = 0  # stop のたびに増やし、古い完了通知を無視する

    # ---- 録音

    def start(self) -> None:
        fmt = self._input.outputFormatForBus_(0)
        rate = int(fmt.sampleRate())

        def tap(buffer, when) -> None:  # noqa: ANN001 - オーディオスレッドから呼ばれる
            n = buffer.frameLength()
            channel0 = buffer.floatChannelData()[0].as_buffer(n)
            self._on_audio(np.frombuffer(channel0, dtype=np.float32).copy(), rate)

        self._input.installTapOnBus_bufferSize_format_block_(0, 1024, fmt, tap)
        self._engine.prepare()
        ok, err = self._engine.startAndReturnError_(None)
        if not ok:
            raise SystemExit(f"オーディオを開始できませんでした: {err}")

    # ---- 再生

    def play(self, samples: np.ndarray, sample_rate: int, on_start: Callable[[float], None] | None = None) -> None:
        if sample_rate != int(self._play_format.sampleRate()):
            raise ValueError(f"再生のサンプルレートが違います: {sample_rate}")
        samples = np.asarray(samples, dtype=np.float32)
        buffer = AV.AVAudioPCMBuffer.alloc().initWithPCMFormat_frameCapacity_(self._play_format, len(samples))
        buffer.setFrameLength_(len(samples))
        np.frombuffer(buffer.floatChannelData()[0].as_buffer(len(samples)), dtype=np.float32)[:] = samples

        with self._lock:
            generation = self._generation
            starts_now = self._pending == 0
            self._pending += 1

        def done(_callback_type) -> None:  # noqa: ANN001
            with self._lock:
                if generation == self._generation:
                    self._pending -= 1

        self._player.scheduleBuffer_completionCallbackType_completionHandler_(buffer, _PLAYED_BACK, done)
        if not self._player.isPlaying():
            self._player.play()
        if starts_now and on_start is not None:
            on_start(time.perf_counter())

    def is_playing(self) -> bool:
        with self._lock:
            return self._pending > 0

    def stop_playback(self) -> None:
        with self._lock:
            self._generation += 1
            self._pending = 0
        self._player.stop()

    def close(self) -> None:
        self.stop_playback()
        self._input.removeTapOnBus_(0)
        self._engine.stop()
