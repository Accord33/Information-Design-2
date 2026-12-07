"""DeepSeek へのストリーミング呼び出し。"""

import os
import threading
from collections.abc import Iterator

from openai import OpenAI

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
# DeepSeek のドキュメントが雑談向けに勧めている値。
DEFAULT_TEMPERATURE = 1.3


class DeepSeekChat:
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 200) -> None:
        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DEEPSEEK_API")
        if not api_key:
            raise SystemExit("環境変数 DEEPSEEK_API_KEY（または DEEPSEEK_API）が設定されていません。")
        self._client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)
        self._model = model
        self._max_tokens = max_tokens

    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        """返答の断片を順に返す。cancel が立ったら途中で打ち切る。"""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=True,
            max_tokens=self._max_tokens,
            temperature=DEFAULT_TEMPERATURE,
            # 雑談では返答が始まるまでの速さを優先し、思考モードを切る。
            extra_body={"thinking": {"type": "disabled"}},
        )
        try:
            for chunk in response:
                if cancel.is_set():
                    return
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        finally:
            response.close()

    def warm_up(self) -> None:
        """最初のターンで接続を張る時間がかからないよう、先に接続しておく。"""
        try:
            self._client.models.list()
        except Exception:
            pass
