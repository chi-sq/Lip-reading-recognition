import torch
from src.decoder.conformer import ConformerBlock, ConformerDecoder


def test_conformer_block_shape():
    block = ConformerBlock(dim=256, num_heads=4)
    x = torch.randn(2, 50, 256)
    out = block(x)
    assert out.shape == (2, 50, 256)


def test_conformer_decoder_shape():
    decoder = ConformerDecoder(
        input_dim=512, hidden_dim=256, num_layers=2,
        num_heads=4, num_tokens=420,
    )
    x = torch.randn(2, 75, 512)
    out = decoder(x)
    assert out.shape == (2, 75, 420)


def test_conformer_decoder_gradient():
    decoder = ConformerDecoder(
        input_dim=256, hidden_dim=128, num_layers=1,
        num_heads=2, num_tokens=100,
    )
    x = torch.randn(1, 20, 256)
    out = decoder(x)
    loss = out.sum()
    loss.backward()
    assert decoder.input_proj.weight.grad is not None


def test_conformer_variable_length():
    decoder = ConformerDecoder(input_dim=128, hidden_dim=64, num_layers=1, num_tokens=50)
    for T in [10, 30, 75]:
        x = torch.randn(1, T, 128)
        out = decoder(x)
        assert out.shape[:2] == (1, T), f"T={T}: expected (1,{T},50), got {out.shape}"
