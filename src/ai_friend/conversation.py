"""会話の流れ：話し終わり → DeepSeek → 文ごとに音声合成、と割り込みの処理。

返答の先頭の感情ラベル（<happy> など）は EmotionReader で取り除き、読み上げのタグにする。

マイクのイベントはすべてキューに積み、状態の変更はメインスレッドだけで行う。
LLM の呼び出しはターンごとのスレッドで動かし、文ができるたびに TTS に渡す。
"""

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from moonshine_voice.transcriber import LineCompleted, LineTextChanged

from ai_friend.display import Display
from ai_friend.emotion import EMOTION_TAGS, EmotionReader
from ai_friend.llm import DeepSeekChat
from ai_friend.splitter import SentenceSplitter
from ai_friend.speech import Speaker

MAX_EXCHANGES = 20


@dataclass
class Timing:
    speech_end: float | None = None  # 話し終わり（音声の時刻からの推定）
    line_completed: float | None = None  # 認識の確定を受け取った
    first_token: float | None = None  # LLM の最初の1文字
    first_sentence: float | None = None  # 最初の文を TTS に渡した
    playback_start: float | None = None  # 最初の音声の再生開始

    def report(self) -> dict:
        base = self.speech_end if self.speech_end is not None else self.line_completed

        def since(t: float | None, origin: float | None) -> float | None:
            if t is None or origin is None:
                return None
            return round(t - origin, 3)

        return {
            "speech_end_to_line_completed": since(self.line_completed, self.speech_end),
            "line_completed_to_first_token": since(self.first_token, self.line_completed),
            "first_token_to_first_sentence": since(self.first_sentence, self.first_token),
            "first_sentence_to_playback": since(self.playback_start, self.first_sentence),
            "speech_end_to_playback": since(self.playback_start, base),
        }


@dataclass
class Turn:
    timing: Timing
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    text: list[str] = field(default_factory=list)
    emotion: str | None = None  # 返答の先頭のラベルから決まる
    finished: bool = False  # 履歴に記録済み
    thread: threading.Thread | None = None


class Conversation:
    def __init__(
        self,
        llm: DeepSeekChat,
        tts: Speaker,
        display: Display,
        system_prompt: str,
        latency_log: Path | None = None,
    ) -> None:
        self._llm = llm
        self._tts = tts
        self._display = display
        self._system_prompt = system_prompt
        self._latency_log = latency_log
        self._events: queue.Queue = queue.Queue()
        self._history: list[dict] = []
        self._history_lock = threading.Lock()
        # say() と stop() が入れ違わないようにする。
        self._tts_lock = threading.Lock()
        self._turn: Turn | None = None
        self._completed_lines: set[int] = set()
        self._stream_started_at: float | None = None
        self._tts.on_playback_start = self._on_playback_start

    # ---- マイク側（moonshine のワーカースレッドから呼ばれる）

    def mark_stream_started(self) -> None:
        self._stream_started_at = time.perf_counter()

    def on_transcript_event(self, event) -> None:  # noqa: ANN001
        if isinstance(event, LineCompleted):
            self._events.put(("final", event.line, time.perf_counter()))
        elif isinstance(event, LineTextChanged):
            self._events.put(("partial", event.line, time.perf_counter()))

    # ---- メインスレッド

    def run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                kind, line, received_at = self._events.get(timeout=0.1)
            except queue.Empty:
                continue
            if kind == "partial":
                self._handle_partial(line)
            else:
                self._handle_final(line, received_at)

    def _turn_active(self) -> bool:
        turn = self._turn
        if turn is None:
            return False
        generating = turn.thread is not None and turn.thread.is_alive()
        return generating or self._tts.is_talking()

    def _handle_partial(self, line) -> None:  # noqa: ANN001
        if line.line_id in self._completed_lines:
            return
        text = line.text.strip()
        if not text:
            return
        if self._turn_active():
            self._interrupt()
        self._display.user_partial(text)

    def _handle_final(self, line, received_at: float) -> None:  # noqa: ANN001
        self._completed_lines.add(line.line_id)
        text = line.text.strip()
        if not text:
            return
        if self._turn_active():
            self._interrupt()
        self._display.user_final(text)

        timing = Timing(line_completed=received_at)
        if self._stream_started_at is not None:
            timing.speech_end = self._stream_started_at + line.start_time + line.duration
        self._append_history("user", text)
        self._start_turn(timing)

    def _interrupt(self) -> None:
        turn = self._turn
        if turn is None:
            return
        with self._tts_lock:
            turn.cancel.set()
            self._tts.stop()
        self._finish_turn(turn, interrupted=True)

    def _finish_turn(self, turn: Turn, interrupted: bool) -> None:
        """ターンの返答を履歴に入れる。割り込みでも、それまでに生成した分を残す。"""
        with turn.lock:
            if turn.finished:
                return
            turn.finished = True
            text = "".join(turn.text).strip()
            emotion = turn.emotion
        self._display.ai_end(interrupted=interrupted)
        if text:
            # ラベルも履歴に残し、次の返答でも LLM がラベルを書き続けるようにする。
            label = f"<{emotion}>" if emotion else ""
            self._append_history("assistant", label + text)

    # ---- 履歴

    def _append_history(self, role: str, content: str) -> None:
        with self._history_lock:
            if self._history and self._history[-1]["role"] == role:
                # 割り込みで返答が空だったときなど、同じ役割が続いたらまとめる。
                self._history[-1]["content"] += "\n" + content
            else:
                self._history.append({"role": role, "content": content})
            # 直近 MAX_EXCHANGES 往復だけ残す。先頭は user にそろえる。
            excess = len(self._history) - MAX_EXCHANGES * 2
            if excess > 0:
                del self._history[:excess]
            while self._history and self._history[0]["role"] != "user":
                del self._history[0]

    def _messages(self) -> list[dict]:
        with self._history_lock:
            return [{"role": "system", "content": self._system_prompt}, *self._history]

    # ---- 返答の生成

    def _start_turn(self, timing: Timing) -> None:
        turn = Turn(timing=timing)
        self._turn = turn
        turn.thread = threading.Thread(target=self._generate, args=(turn, self._messages()), daemon=True)
        turn.thread.start()

    def _generate(self, turn: Turn, messages: list[dict]) -> None:
        splitter = SentenceSplitter()
        reader = EmotionReader()
        started = False
        try:
            for raw in self._llm.stream(messages, turn.cancel):
                if turn.cancel.is_set():
                    return
                if not started:
                    started = True
                    turn.timing.first_token = time.perf_counter()
                    self._display.ai_start()
                self._take_delta(turn, splitter, reader, reader.feed(raw))
            self._take_delta(turn, splitter, reader, reader.flush())
            for sentence in splitter.flush():
                self._speak(turn, sentence)
        except Exception as e:  # noqa: BLE001 - 会話は続けたいので表示して終える
            self._display.info(f"[エラー] DeepSeek の呼び出しに失敗しました: {e}")
        finally:
            if not turn.cancel.is_set():
                self._finish_turn(turn, interrupted=False)

    def _take_delta(self, turn: Turn, splitter: SentenceSplitter, reader: EmotionReader, delta: str) -> None:
        if not delta:
            return
        with turn.lock:
            if turn.finished:
                return
            turn.emotion = reader.emotion
            turn.text.append(delta)
        self._display.ai_delta(delta)
        for sentence in splitter.feed(delta):
            self._speak(turn, sentence)

    def _speak(self, turn: Turn, sentence: str) -> None:
        with self._tts_lock:
            if turn.cancel.is_set():
                return
            if turn.timing.first_sentence is None:
                turn.timing.first_sentence = time.perf_counter()
            self._tts.say(sentence, EMOTION_TAGS.get(turn.emotion or "", ""))

    def _on_playback_start(self, at: float) -> None:
        turn = self._turn
        if turn is None or turn.cancel.is_set() or turn.timing.playback_start is not None:
            return
        turn.timing.playback_start = at
        self._report_latency(turn.timing)

    def _report_latency(self, timing: Timing) -> None:
        r = timing.report()

        def fmt(v: float | None) -> str:
            return "-" if v is None else f"{v:.2f}"

        self._display.info(
            "[遅延 秒] 話し終わり(推定)→確定 {a} / 確定→LLM最初の文字 {b} / →最初の文 {c} / →再生開始 {d}"
            " / 合計 {e}".format(
                a=fmt(r["speech_end_to_line_completed"]),
                b=fmt(r["line_completed_to_first_token"]),
                c=fmt(r["first_token_to_first_sentence"]),
                d=fmt(r["first_sentence_to_playback"]),
                e=fmt(r["speech_end_to_playback"]),
            )
        )
        if self._latency_log is not None:
            with self._latency_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"at": time.time(), **r}, ensure_ascii=False) + "\n")
