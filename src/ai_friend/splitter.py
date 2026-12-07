"""LLM のストリーミング出力を、音声合成に渡す単位（文）に区切る。"""

# 文の終わりとみなす文字。改行も区切りにする。
TERMINATORS = frozenset("。！？!?\n")
# 返答の最初の文だけ、ここでも区切って声が出るまでを短くする。
FIRST_CLAUSE_BREAKS = frozenset("、,，")
# 区切り文字の直後に続いたら、同じ文に含める文字（「！？」「。」」など）。
TRAILERS = frozenset("。！？!?、,，」』）)…")


def _has_speakable(text: str) -> bool:
    return any(ch not in TERMINATORS and ch not in TRAILERS and not ch.isspace() for ch in text)


class SentenceSplitter:
    """少しずつ届く文字列を受け取り、区切りがついた文から順に返す。

    区切り文字の直後に「！？」や「」」が続くことがあるので、区切り文字の次に
    別の文字が届くまで（または flush されるまで）その文は確定させない。
    """

    def __init__(self, split_first_clause: bool = True) -> None:
        self._buffer = ""
        self._emitted_any = False
        self._split_first_clause = split_first_clause

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        sentences: list[str] = []
        while True:
            end = self._find_end()
            if end is None:
                break
            piece, self._buffer = self._buffer[:end], self._buffer[end:]
            self._push(piece, sentences)
        return sentences

    def flush(self) -> list[str]:
        piece, self._buffer = self._buffer, ""
        sentences: list[str] = []
        self._push(piece, sentences)
        return sentences

    def _push(self, piece: str, out: list[str]) -> None:
        piece = piece.strip()
        if piece and _has_speakable(piece):
            out.append(piece)
            self._emitted_any = True

    def _is_break(self, ch: str) -> bool:
        if ch in TERMINATORS:
            return True
        return self._split_first_clause and not self._emitted_any and ch in FIRST_CLAUSE_BREAKS

    def _find_end(self) -> int | None:
        """確定できる文の終わりの位置（その位置の手前までが1文）を返す。"""
        buf = self._buffer
        for i, ch in enumerate(buf):
            if not self._is_break(ch):
                continue
            j = i + 1
            while j < len(buf) and buf[j] in TRAILERS:
                j += 1
            if j == len(buf):
                # 後ろにまだ「！」などが続くかもしれないので待つ。
                return None
            if not _has_speakable(buf[:j]):
                # 先頭の改行や記号だけの部分は、次の文に含めずに捨てる。
                self._buffer = buf[j:]
                return self._find_end()
            return j
        return None
