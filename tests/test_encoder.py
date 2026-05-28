import torch
from src.encoder.video_encoder import VideoEncoder


def test_encoder_output_shape():
    encoder = VideoEncoder(in_channels=1, feature_dim=512)
    x = torch.randn(2, 1, 75, 96, 96)
    out = encoder(x)
    assert out.dim() == 3
    assert out.shape[0] == 2
    assert out.shape[2] == 512
    assert out.shape[1] > 0


def test_encoder_gradient_flow():
    encoder = VideoEncoder(in_channels=1, feature_dim=256)
    x = torch.randn(1, 1, 30, 96, 96)
    out = encoder(x)
    loss = out.sum()
    loss.backward()
    for name, p in encoder.named_parameters():
        if p.requires_grad and "weight" in name:
            assert p.grad is not None, f"{name} has no gradient"


def test_encoder_different_lengths():
    encoder = VideoEncoder(in_channels=1, feature_dim=256)
    for T in [15, 30, 50, 75]:
        x = torch.randn(1, 1, T, 96, 96)
        out = encoder(x)
        assert out.shape[1] > 0, f"T={T} produced empty temporal dim"
