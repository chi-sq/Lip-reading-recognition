import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from pathlib import Path


def pad_collate(batch):
    """Collate function that pads variable-length labels for CTC loss."""
    videos, labels = zip(*batch)
    videos = torch.stack(videos, 0)
    labels = pad_sequence(labels, batch_first=True, padding_value=0)
    return videos, labels


class LipReadingTrainer:
    def __init__(
        self,
        model: nn.Module,
        device: str = "mps",
        lr: float = 1e-4,
        warmup_steps: int = 1000,
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.criterion = nn.CTCLoss(blank=3, zero_infinity=True)
        self.warmup_steps = warmup_steps
        self.current_step = 0

    def train_epoch(
        self, dataloader: DataLoader, epoch: int
    ) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for videos, labels in pbar:
            videos = videos.to(self.device)
            labels = labels.to(self.device)

            self.current_step += videos.size(0)
            self._update_lr()

            self.optimizer.zero_grad()
            logits = self.model(videos)

            log_probs = logits.log_softmax(dim=-1).permute(1, 0, 2)
            input_lengths = torch.full(
                (videos.size(0),), logits.size(1), dtype=torch.long
            )
            target_lengths = torch.tensor(
                [len(lbl) for lbl in labels], dtype=torch.long
            )

            loss = self.criterion(
                log_probs, labels, input_lengths, target_lengths
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()

            total_loss += loss.item() * videos.size(0)
            total_samples += videos.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return {"loss": total_loss / total_samples}

    def _update_lr(self):
        if self.current_step < self.warmup_steps:
            scale = self.current_step / max(1, self.warmup_steps)
            for pg in self.optimizer.param_groups:
                pg["lr"] = pg["lr"] * scale

    def save_checkpoint(self, path: str):
        torch.save(self.model.state_dict(), path)

    def save_encoder_decoder(self, encoder_path: str, decoder_path: str):
        torch.save(self.model.encoder.state_dict(), encoder_path)
        torch.save(self.model.decoder.state_dict(), decoder_path)
