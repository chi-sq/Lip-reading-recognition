from src.lm.pinyin_decoder import PinyinToChineseDecoder


def test_build_pinyin_map():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    assert "我" in decoder.get_candidates("wo")
    assert "你" in decoder.get_candidates("ni")
    assert decoder.get_candidates("xyzzy123") == []


def test_greedy_decode():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    result = decoder.decode_greedy(["wo", "ai", "ni"])
    assert "我" in result
    assert "你" in result


def test_empty_input():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    assert decoder.decode_greedy([]) == ""
    assert decoder.decode_beam_search([]) == ""


def test_unknown_pinyin_fallback():
    decoder = PinyinToChineseDecoder(beam_size=2, device="cpu")
    result = decoder.decode_greedy(["xyzzy"])
    assert result == "xyzzy"
