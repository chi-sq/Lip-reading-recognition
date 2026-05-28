import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvolutionModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 31):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, dim * 2, 1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.bn = nn.BatchNorm1d(dim)
        self.swish = nn.SiLU()
        self.pw2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = x.permute(0, 2, 1)
        x = self.pw1(x)
        x = self.glu(x)
        x = self.depthwise(x)
        x = self.bn(x)
        x = self.swish(x)
        x = self.pw2(x)
        x = x.permute(0, 2, 1)
        return residual + x


class ConformerBlock(nn.Module):
    def __init__(
        self, dim: int, num_heads: int = 4, conv_kernel_size: int = 31, dropout: float = 0.1
    ):
        super().__init__()
        self.ff1 = FeedForward(dim, dim * 4, dropout)
        self.mhsa = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.conv = ConvolutionModule(dim, conv_kernel_size)
        self.ff2 = FeedForward(dim, dim * 4, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        x = x + self.mhsa(x, x, x, need_weights=False)[0]
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        x = self.norm(x)
        return x


class ConformerDecoder(nn.Module):
    """Conformer encoder that maps visual features to pinyin token logits."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        num_tokens: int = 420,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout)
        self.blocks = nn.ModuleList([
            ConformerBlock(hidden_dim, num_heads, conv_kernel_size, dropout)
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_dim, num_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T_in, input_dim) → (B, T_in, num_tokens)"""
        x = self.input_proj(x)
        x = self.pos_encoding(x)
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)
