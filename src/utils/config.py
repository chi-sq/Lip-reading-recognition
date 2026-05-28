from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class EncoderConfig:
    input_size: list = field(default_factory=lambda: [96, 96])
    in_channels: int = 1
    clip_length: int = 75
    feature_dim: int = 512


@dataclass
class DecoderConfig:
    hidden_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    conv_kernel_size: int = 31
    dropout: float = 0.1
    num_pinyin_tokens: int = 420


@dataclass
class LMConfig:
    model_name: str = "bert-base-chinese"
    beam_size: int = 5


@dataclass
class DataConfig:
    fps: int = 25
    clip_duration: int = 3
    lip_size: list = field(default_factory=lambda: [96, 96])
    lrw1000_path: str = "data/LRW-1000"
    cmlr_path: str = "data/CMLR"


@dataclass
class TrainingConfig:
    batch_size: int = 4
    learning_rate: float = 0.0001
    num_epochs: int = 50
    warmup_steps: int = 1000
    device: str = "mps"


@dataclass
class InferenceConfig:
    device: str = "mps"
    real_time_fps: int = 25
    confidence_threshold: float = 0.6


@dataclass
class ModelConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    lm: LMConfig = field(default_factory=LMConfig)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        model_cfg = ModelConfig(
            encoder=EncoderConfig(**raw.get("model", {}).get("encoder", {})),
            decoder=DecoderConfig(**raw.get("model", {}).get("decoder", {})),
            lm=LMConfig(**raw.get("model", {}).get("lm", {})),
        )

        return cls(
            model=model_cfg,
            data=DataConfig(**raw.get("data", {})),
            training=TrainingConfig(**raw.get("training", {})),
            inference=InferenceConfig(**raw.get("inference", {})),
        )


def load_config(path: str = "configs/default.yaml") -> Config:
    return Config.from_yaml(path)
