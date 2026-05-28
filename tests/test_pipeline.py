import torch
from src.utils.config import Config
from src.inference.pipeline import LipReadingModel


def test_lip_reading_model_forward():
    config = Config()
    model = LipReadingModel(config)
    x = torch.randn(1, 1, 75, 96, 96)
    logits = model(x)
    assert logits.dim() == 3
    assert logits.shape[0] == 1
    assert logits.shape[2] == config.model.decoder.num_pinyin_tokens


def test_ctc_greedy_decode():
    config = Config()
    model = LipReadingModel(config)
    logits = torch.zeros(1, 10, 420)
    logits[:, :, 10] = 10.0
    result = model.decode_ctc_greedy(logits, blank_id=3)
    assert result[0] == [10]


def test_ctc_decode_collapse_repeats():
    config = Config()
    model = LipReadingModel(config)
    logits = torch.zeros(1, 8, 420)
    logits[0, 0, 5] = 10.0
    logits[0, 1, 5] = 10.0
    logits[0, 2, 3] = 10.0  # blank
    logits[0, 3, 5] = 10.0
    logits[0, 4, 3] = 10.0  # blank
    logits[0, 5, 10] = 10.0
    logits[0, 6, 10] = 10.0
    logits[0, 7, 3] = 10.0
    result = model.decode_ctc_greedy(logits, blank_id=3)
    assert result[0] == [5, 5, 10]
