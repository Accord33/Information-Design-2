from ai_friend.emotion import DEFAULT_EMOTION, EmotionReader


def read_all(pieces):
    r = EmotionReader()
    out = "".join(r.feed(p) for p in pieces) + r.flush()
    return r.emotion, out


def test_reads_label_at_start():
    assert read_all(["<sleepy>ねむ…", "もう寝よ。"]) == ("sleepy", "ねむ…もう寝よ。")


def test_label_split_across_chunks():
    assert read_all(["<sy", "mpa", "thetic>", "うわ、しんどいね。"]) == ("sympathetic", "うわ、しんどいね。")


def test_no_text_until_label_finishes():
    r = EmotionReader()
    assert r.feed("<hap") == ""
    assert r.emotion is None
    assert r.feed("py>えー！") == "えー！"
    assert r.emotion == "happy"


def test_without_label_uses_default():
    assert read_all(["まじで？", "それはない。"]) == (DEFAULT_EMOTION, "まじで？それはない。")


def test_unknown_label_is_dropped_and_uses_default():
    assert read_all(["<angry>は？"]) == (DEFAULT_EMOTION, "は？")


def test_leading_whitespace_before_label():
    assert read_all(["\n", " <tease>", " ほんとは期待してたでしょ。"]) == ("tease", "ほんとは期待してたでしょ。")


def test_short_reply_ends_inside_label():
    assert read_all(["<calm"]) == (DEFAULT_EMOTION, "")
