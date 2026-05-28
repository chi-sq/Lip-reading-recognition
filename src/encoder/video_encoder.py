import torch
import torch.nn as nn
from torchvision.models.video import r3d_18


class VideoEncoder(nn.Module):
    """3D ResNet-18 backbone that maps lip video to feature sequence."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 512):
        super().__init__()
        r3d = r3d_18(weights=None)

        self.stem = nn.Conv3d(
            in_channels, 64,
            kernel_size=(5, 7, 7),
            stride=(1, 2, 2),
            padding=(2, 3, 3),
            bias=False,
        )
        self.bn_stem = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = r3d.layer1
        self.layer2 = r3d.layer2
        self.layer3 = r3d.layer3
        self.layer4 = r3d.layer4

        self.proj = nn.Linear(512, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: (B, 1, T, H, W)  Output: (B, T_out, feature_dim)"""
        x = self.relu(self.bn_stem(self.stem(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # (B, 512, T', H', W')
        x = x.mean(dim=[-2, -1])  # global spatial pool → (B, 512, T')
        x = x.permute(0, 2, 1)    # (B, T', 512)
        x = self.proj(x)           # (B, T', feature_dim)
        return x


def build_encoder(config) -> VideoEncoder:
    return VideoEncoder(
        in_channels=config.in_channels,
        feature_dim=config.feature_dim,
    )
