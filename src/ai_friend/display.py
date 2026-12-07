"""ターミナルへの逐次表示。複数のスレッドから呼ばれるのでロックで守る。"""

import sys
import threading

CLEAR_LINE = "\r\033[K"
DIM = "\033[2m"
RESET = "\033[0m"


class Display:
    def __init__(self, ai_name: str) -> None:
        self._lock = threading.Lock()
        self._ai_name = ai_name
        self._partial = ""  # 表示中の、確定前のユーザーの発言
        self._ai_open = False  # AI の返答を行の途中まで書いている
        self._pending_info: list[str] = []

    def _write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def user_partial(self, text: str) -> None:
        with self._lock:
            if self._ai_open:
                return
            self._partial = text
            self._write(f"{CLEAR_LINE}あなた: {text}")

    def user_final(self, text: str) -> None:
        with self._lock:
            self._close_ai_line()
            self._partial = ""
            self._write(f"{CLEAR_LINE}あなた: {text}\n")

    def ai_start(self) -> None:
        with self._lock:
            if self._partial:
                self._write(CLEAR_LINE)
                self._partial = ""
            self._write(f"{self._ai_name}: ")
            self._ai_open = True

    def ai_delta(self, text: str) -> None:
        with self._lock:
            if self._ai_open:
                self._write(text.replace("\n", " "))

    def ai_end(self, interrupted: bool = False) -> None:
        with self._lock:
            if interrupted and self._ai_open:
                self._write(f"{DIM}（中断）{RESET}")
            self._close_ai_line()

    def info(self, message: str) -> None:
        """遅延などの補足。AI の返答を書いている途中なら、その行が終わってから出す。"""
        with self._lock:
            if self._ai_open:
                self._pending_info.append(message)
                return
            self._write(f"{CLEAR_LINE}{DIM}{message}{RESET}\n")
            if self._partial:
                self._write(f"あなた: {self._partial}")

    def _close_ai_line(self) -> None:
        if self._ai_open:
            self._write("\n")
            self._ai_open = False
        for message in self._pending_info:
            self._write(f"{DIM}{message}{RESET}\n")
        self._pending_info.clear()
