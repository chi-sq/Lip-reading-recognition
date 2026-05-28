"""Dry-run training with synthetic data to validate the pipeline on M5 MPS.

Generates random video-like tensors and fake pinyin labels, then runs
a short training loop to verify: data loading, forward pass, CTC loss,
backward pass, gradient flow, MPS device, and checkpoint saving.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import Dataset, DataLoader
from src.utils.config import load_config
from src.utils.pinyin_tokenizer import PinyinTokenizer
from src.utils.trainer import LipReadingTrainer, pad_collate
from src.inference.pipeline import LipReadingModel


class SyntheticLipDataset(Dataset):
    """Generates random tensors shaped like lip-reading clips."""

    def __init__(self, num_samples=200, clip_length=75, lip_size=(96, 96), vocab_size=420):
        self.num_samples = num_samples
        self.clip_length = clip_length
        self.lip_size = lip_size
        self.vocab_size = vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Random "lip video": (1, T, H, W) in [0, 1]
        video = torch.rand(1, self.clip_length, *self.lip_size, dtype=torch.float32)

        # Fake pinyin label: 1-5 random token IDs
        seq_len = torch.randint(1, 6, (1,)).item()
        label = torch.randint(4, min(20, self.vocab_size), (seq_len,), dtype=torch.long)
        return video, label


def main():
    print("=== Dry-Run Training on Synthetic Data ===\n")

    # 1. Load config
    config = load_config("configs/default.yaml")
    device = config.training.device
    print(f"Device: {device}")

    # Check MPS
    if device == "mps" and torch.backends.mps.is_available():
        print("MPS is available")
    elif device == "mps":
        print("MPS not available, falling back to CPU")
        device = "cpu"
        config.training.device = "cpu"

    # 2. Create synthetic dataset
    tokenizer = PinyinTokenizer()
    print(f"Pinyin vocabulary size: {len(tokenizer)}")

    dataset = SyntheticLipDataset(
        num_samples=200,
        clip_length=config.model.encoder.clip_length,
        lip_size=tuple(config.model.encoder.input_size),
        vocab_size=len(tokenizer),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=pad_collate,
    )
    print(f"Dataset: {len(dataset)} samples, batch size: {config.training.batch_size}")
    print(f"Batches per epoch: {len(dataloader)}")

    # 3. Build model
    model = LipReadingModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # 4. Create trainer
    trainer = LipReadingTrainer(
        model,
        device=device,
        lr=config.training.learning_rate,
        warmup_steps=50,
    )

    # 5. Run a few epochs
    print("\n--- Training ---")
    num_epochs = 3
    import time

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        metrics = trainer.train_epoch(dataloader, epoch)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{num_epochs}: loss={metrics['loss']:.4f}, time={elapsed:.1f}s, "
              f"samples/s={len(dataset)/elapsed:.1f}")

    # 6. Save checkpoint
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    trainer.save_checkpoint(str(models_dir / "dryrun_checkpoint.pt"))
    trainer.save_encoder_decoder(
        str(models_dir / "dryrun_encoder.pt"),
        str(models_dir / "dryrun_decoder.pt"),
    )
    print(f"\nCheckpoints saved to models/")

    # 7. Quick inference test
    print("\n--- Inference Test ---")
    model.eval()
    with torch.no_grad():
        sample, _ = dataset[0]
        sample = sample.unsqueeze(0).to(device)  # add batch dim
        logits = model(sample)
        token_ids = model.decode_ctc_greedy(logits)[0]
        pinyins = tokenizer.decode(token_ids)
        print(f"Sample input shape: {list(sample.shape)}")
        print(f"Output logits shape: {list(logits.shape)}")
        print(f"Decoded pinyin tokens: {token_ids}")
        print(f"Decoded pinyin: {pinyins}")

    print("\n=== Dry-Run Complete ===")
    print("Pipeline validated: data → forward → loss → backward → checkpoint → inference")
    print("Ready for real data training with: python scripts/train_stage1.py")


if __name__ == "__main__":
    main()
