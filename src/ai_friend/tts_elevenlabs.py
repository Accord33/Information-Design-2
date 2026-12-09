"""ElevenLabs の音声合成（暫定）。文ごとにストリーミングで受け取り、届いた分から再生に回す。"""

import os
from collections.abc import Generator, Iterator

import httpx2
import numpy as np

API_BASE = "https://api.elevenlabs.io"
DEFAULT_MODEL = "eleven_flash_v2_5"
# ドキュメントの例で使われている声。日本語の声は --list-voices で探して --voice か ELEVENLABS_VOICE_ID で指定する。
DEFAULT_VOICE = "JBFqnCBsd6RMkjVDRZzb"
SAMPLE_RATE = 24000
# pcm_24000 は 24kHz・16bit・モノラル・リトルエンディアンの生データ。
OUTPUT_FORMAT = f"pcm_{SAMPLE_RATE}"


def api_key() -> str | None:
    return os.environ.get("ELEVENLABS_API_KEY")


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def iter_samples(chunks: Iterator[bytes]) -> Iterator[np.ndarray]:
    """バイト列の断片を float32 のサンプルに直す。断片が2バイトの途中で切れても扱えるようにする。"""
    rest = b""
    for chunk in chunks:
        data = rest + chunk
        usable = len(data) - len(data) % 2
        rest = data[usable:]
        if usable:
            yield pcm16_to_float(data[:usable])


class ElevenLabsTTS:
    sample_rate = SAMPLE_RATE

    def __init__(self, voice: str | None = None, model: str | None = None) -> None:
        key = api_key()
        if not key:
            raise SystemExit("環境変数 ELEVENLABS_API_KEY が設定されていません。")
        self._voice = voice or os.environ.get("ELEVENLABS_VOICE_ID") or DEFAULT_VOICE
        self._model = model or os.environ.get("ELEVENLABS_MODEL") or DEFAULT_MODEL
        # 接続を使い回して、2文目以降の TLS の確立を省く。
        self._client = httpx2.Client(base_url=API_BASE, headers={"xi-api-key": key}, timeout=httpx2.Timeout(10.0))

    def warm_up(self) -> None:
        """最初の文で接続を張る時間がかからないよう、先に接続しておく。"""
        try:
            self._client.get("/v1/models")
        except httpx2.HTTPError:
            pass

    def stream(self, text: str) -> Generator[np.ndarray]:
        body = {"text": text, "model_id": self._model, "language_code": "ja"}
        with self._client.stream(
            "POST",
            f"/v1/text-to-speech/{self._voice}/stream",
            params={"output_format": OUTPUT_FORMAT},
            json=body,
        ) as response:
            if response.status_code != 200:
                response.read()
                raise RuntimeError(f"ElevenLabs の音声合成に失敗しました（{response.status_code}）: {response.text}")
            yield from iter_samples(response.iter_bytes())

    def list_voices(self) -> list[tuple[str, str]]:
        response = self._client.get("/v1/voices")
        if response.status_code != 200:
            raise SystemExit(f"ElevenLabs の声の一覧を取得できませんでした（{response.status_code}）: {response.text}")
        return [(v["voice_id"], v["name"]) for v in response.json()["voices"]]

    def close(self) -> None:
        self._client.close()
