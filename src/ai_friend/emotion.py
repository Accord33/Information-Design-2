"""返答の先頭の感情ラベル（<happy> など）を読み取り、Irodori-TTS のタグに変える。

LLM には返答の最初に感情ラベルを1つだけ書かせる。ラベルは画面にも音声にも出さず、
その返答の文すべての読み方に使う。声の高さや声質は参照音声で決まり、ここで変えるのは話し方だけ。
"""

import re

DEFAULT_EMOTION = "happy"

# ラベル → 文の頭に付ける Irodori-TTS のタグ。タグは Irodori-TTS の docs/tags.csv から選んだ。
EMOTION_TAGS: dict[str, str] = {
    "happy": "[cheerful and friendly]",
    "excited": "[cheerful and energetic]",
    "calm": "[relaxed, gentle]",
    "sympathetic": "[empathetic, gentle]",
    "tease": "[playfully teasing]",
    "surprised": "[playfully surprised]",
    "sad": "[disappointed, soft]",
    "sulky": "[playfully pouting]",
    "sleepy": "[sleepy, drowsy]",
}

PROMPT = """\

声の調子:
- 返答の一番最初に、その返答の気持ちに合うラベルを次から1つだけ書く。ラベルは読み上げられず、声の調子だけが変わる。
  {labels}
- ラベルは返答の最初に1回だけ書き、文の途中や最後には書かない。例：<sympathetic>うわ、それはしんどいね。
""".format(labels=" ".join(f"<{name}>" for name in EMOTION_TAGS))

_LABEL = re.compile(r"\s*<([a-z]+)>")
# ラベルを待つ文字数の上限。これを超えてもラベルが見つからなければ、ラベルなしとして扱う。
_MAX_LABEL_LEN = 16


class EmotionReader:
    """ストリーミングで届く返答から先頭のラベルを取り除き、感情を決める。

    ラベルの途中までしか届いていないあいだは文字を出さずに待つ。
    ラベルがない、または知らないラベルのときは DEFAULT_EMOTION を使う。
    """

    def __init__(self) -> None:
        self._head = ""
        self._started = False  # 本文の最初の文字を出したか
        self.emotion: str | None = None  # 決まるまでは None

    def feed(self, text: str) -> str:
        """届いた文字列から、表示と読み上げに使う部分を返す。"""
        if self.emotion is not None:
            return self._body(text)
        self._head += text
        stripped = self._head.lstrip()
        if not stripped:
            return ""
        if stripped[0] == "<" and ">" not in stripped and len(stripped) < _MAX_LABEL_LEN:
            return ""  # ラベルの途中
        match = _LABEL.match(self._head)
        if match:
            name = match.group(1)
            self.emotion = name if name in EMOTION_TAGS else DEFAULT_EMOTION
            rest = self._head[match.end() :]
        else:
            self.emotion = DEFAULT_EMOTION
            rest = self._head
        self._head = ""
        return self._body(rest)

    def _body(self, text: str) -> str:
        """ラベルのあとの空白や改行は、本文が始まるまで捨てる。"""
        if not self._started:
            text = text.lstrip()
            self._started = bool(text)
        return text

    def flush(self) -> str:
        """返答が終わったときに、まだ出していない文字を返す。"""
        if self.emotion is None:
            self.emotion = DEFAULT_EMOTION
            rest, self._head = self._head.strip(), ""
            # 閉じていないラベルだけで終わったときは、読み上げないよう捨てる。
            return "" if rest.startswith("<") and ">" not in rest else rest
        return ""
