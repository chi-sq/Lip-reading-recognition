import tempfile
import os
from src.utils.pinyin_tokenizer import PinyinTokenizer


def test_tokenizer_specials():
    t = PinyinTokenizer()
    assert t.PAD == 0
    assert t.BOS == 1
    assert t.EOS == 2
    assert t.BLANK == 3


def test_encode_decode():
    t = PinyinTokenizer()
    ids = t.encode(["wo", "ai", "ni"])
    assert len(ids) == 3
    decoded = t.decode(ids)
    assert decoded == ["wo", "ai", "ni"]


def test_vocab_size():
    t = PinyinTokenizer()
    assert len(t) > 400


def test_save_load():
    t = PinyinTokenizer()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        t.save(f.name)
        path = f.name
    t2 = PinyinTokenizer.load(path)
    assert t2.encode(["ni", "hao"]) == t.encode(["ni", "hao"])
    os.unlink(path)


def test_unknown_pinyin():
    t = PinyinTokenizer()
    ids = t.encode(["xyzzy"])
    decoded = t.decode(ids)
    assert decoded == []
