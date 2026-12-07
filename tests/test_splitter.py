from ai_friend.splitter import SentenceSplitter


def feed_all(pieces, split_first_clause=True):
    s = SentenceSplitter(split_first_clause=split_first_clause)
    out = []
    for p in pieces:
        out += s.feed(p)
    out += s.flush()
    return out


def test_splits_on_terminators():
    assert feed_all(["今日寒いね。", "バス遅れてた？", "まじか！"], split_first_clause=False) == [
        "今日寒いね。",
        "バス遅れてた？",
        "まじか！",
    ]


def test_token_by_token_reassembles():
    text = "おはよう。元気？うん！"
    assert feed_all(list(text), split_first_clause=False) == ["おはよう。", "元気？", "うん！"]


def test_first_clause_splits_on_comma_only_once():
    assert feed_all(list("うん、わかる。でも、寒いよね。")) == ["うん、", "わかる。", "でも、寒いよね。"]


def test_trailing_punctuation_stays_with_sentence():
    assert feed_all(list("ほんと！？それな。」次ね"), split_first_clause=False) == [
        "ほんと！？",
        "それな。」",
        "次ね",
    ]


def test_waits_for_possible_trailer_before_emitting():
    s = SentenceSplitter(split_first_clause=False)
    assert s.feed("ほんと！") == []
    assert s.feed("？") == []
    assert s.feed("で") == ["ほんと！？"]


def test_newline_is_a_break_and_blank_lines_are_dropped():
    assert feed_all(list("\n\nやあ\n\nまたね"), split_first_clause=False) == ["やあ", "またね"]


def test_punctuation_only_pieces_are_dropped():
    assert feed_all(["。", "…", "！"]) == []


def test_flush_returns_unterminated_tail():
    s = SentenceSplitter()
    assert s.feed("それな") == []
    assert s.flush() == ["それな"]
    assert s.flush() == []
