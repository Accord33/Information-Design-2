import threading
import time

import numpy as np

from ai_friend.speech import Speaker
from ai_friend.tts_elevenlabs import iter_samples


def test_iter_samples_handles_odd_byte_boundaries():
    pcm = np.array([0, 1000, -1000, 32767, -32768], dtype="<i2").tobytes()
    chunks = [pcm[:3], pcm[3:4], pcm[4:9], pcm[9:]]
    out = np.concatenate(list(iter_samples(iter(chunks))))
    np.testing.assert_allclose(out, np.array([0, 1000, -1000, 32767, -32768]) / 32768.0)


class FakeIO:
    def __init__(self):
        self.played: list[np.ndarray] = []
        self.stopped = 0

    def play(self, samples, sample_rate, on_start=None):
        self.played.append(samples)

    def is_playing(self):
        return False

    def stop_playback(self):
        self.stopped += 1


class FakeTTS:
    sample_rate = 24000

    def __init__(self):
        self.first_chunk_sent = threading.Event()
        self.release = threading.Event()
        self.closed = 0

    def stream(self, text):
        try:
            yield np.ones(10, dtype=np.float32)
            self.first_chunk_sent.set()
            self.release.wait(2)
            yield np.ones(10, dtype=np.float32)
        finally:
            self.closed += 1


def wait_until(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_speaker_plays_chunks_as_they_arrive():
    tts, io = FakeTTS(), FakeIO()
    speaker = Speaker(tts, io)
    speaker.say("こんにちは")
    assert tts.first_chunk_sent.wait(2)
    assert wait_until(lambda: len(io.played) == 1)  # 2つ目を待たずに再生へ回る
    tts.release.set()
    assert wait_until(lambda: len(io.played) == 2 and not speaker.is_talking())


def test_speaker_stop_drops_rest_of_stream():
    tts, io = FakeTTS(), FakeIO()
    speaker = Speaker(tts, io)
    speaker.say("こんにちは")
    assert tts.first_chunk_sent.wait(2)
    speaker.stop()
    tts.release.set()
    assert wait_until(lambda: tts.closed == 1 and not speaker.is_talking())
    assert len(io.played) == 1
