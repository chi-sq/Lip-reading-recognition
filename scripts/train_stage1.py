"""Stage 1: Train video encoder on LRW-1000 word-level dataset."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
from src.utils.config import load_config
from src.utils.dataset import LipReadingDataset
from src.utils.pinyin_tokenizer import PinyinTokenizer
from src.utils.trainer import LipReadingTrainer, pad_collate
from src.inference.pipeline import LipReadingModel


def build_label_map(data_root: str) -> dict[str, list[int]]:
    tokenizer = PinyinTokenizer()
    root = Path(data_root)
    label_map = {}
    for label_dir in sorted(root.iterdir()):
        if label_dir.is_dir():
            pinyin_label = label_dir.name.lower()
            label_map[pinyin_label] = tokenizer.encode([pinyin_label])
    return label_map


def main():
    config = load_config("configs/default.yaml")
    device = config.training.device

    label_map = build_label_map(config.data.lrw1000_path)

    dataset = LipReadingDataset(
        data_root=config.data.lrw1000_path,
        label_map=label_map,
        clip_length=config.model.encoder.clip_length,
        lip_size=tuple(config.data.lip_size),
        fps=config.data.fps,
        augment=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=pad_collate,
    )

    model = LipReadingModel(config)
    trainer = LipReadingTrainer(
        model,
        device=device,
        lr=config.training.learning_rate,
        warmup_steps=config.training.warmup_steps,
    )

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    for epoch in range(1, config.training.num_epochs + 1):
        metrics = trainer.train_epoch(dataloader, epoch)
        print(f"Epoch {epoch}: loss={metrics['loss']:.4f}")

        if epoch % 5 == 0:
            trainer.save_checkpoint(str(models_dir / f"stage1_epoch{epoch}.pt"))

    trainer.save_encoder_decoder(
        str(models_dir / "encoder_stage1.pt"),
        str(models_dir / "decoder_stage1.pt"),
    )
    print("Training complete.")


if __name__ == "__main__":
    main()
