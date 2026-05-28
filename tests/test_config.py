import tempfile
from pathlib import Path
from src.utils.config import load_config, Config


def test_load_default_config():
    cfg = load_config("configs/default.yaml")
    assert cfg.model.encoder.feature_dim == 512
    assert cfg.training.device == "mps"
    assert cfg.data.fps == 25


def test_config_defaults():
    cfg = Config()
    assert cfg.model.decoder.hidden_dim == 256
    assert cfg.model.lm.beam_size == 5
