"""Bước 3 · các kiến trúc khác để thử thay CNN: RNN/LSTM/GRU (đọc ảnh từng hàng), CNN + attention, ViT, Mamba.
Cùng cỡ ~13-25k tham số. raw_mlp và cnn ở tinyarch/raw.py, tinyarch/conv.py.

Image models read x as 1x28x28. Sequence models read the image row by row: 28 steps x 28 pixels
("đọc từng hàng, trả lời ở hàng cuối"), so they must carry what they saw in a state.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import TransformerBlock
from .mamba import MambaBlock
from .raw import RawMLP
from .conv import CNN


def conv_stem(c1=16, c2=32):
    """28x28 -> 7x7 feature map with c2 channels."""
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))


class CNNAttention(nn.Module):
    """Same conv stem, then ONE self-attention block over the 7x7 = 49 positions."""
    def __init__(self, c=32):
        super().__init__()
        self.stem = conv_stem(16, c)
        self.pos = nn.Parameter(torch.zeros(1, 49, c))
        self.block = TransformerBlock(c, heads=2)
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, 10)

    def forward(self, x):
        t = self.stem(x).flatten(2).transpose(1, 2) + self.pos    # (B, 49, c)
        return self.head(self.norm(self.block(t)).mean(1))


class TinyViT(nn.Module):
    """Patches 4x4 -> 49 tokens, no convolution after the patch embedding."""
    def __init__(self, dim=32, depth=2, patch=4):
        super().__init__()
        self.embed = nn.Conv2d(1, dim, patch, stride=patch)       # = linear projection of each patch
        n = (28 // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads=2) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.norm(self.blocks(t)).mean(1))


def rows(x):
    """1x28x28 image -> sequence of 28 rows, each a 28-vector."""
    return x.squeeze(1)


class RowRNN(nn.Module):
    def __init__(self, cell="lstm", hidden=64):
        super().__init__()
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(28, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x):
        out, _ = self.rnn(rows(x))
        return self.head(out[:, -1])                              # answer after the last row


class RowMamba(nn.Module):
    def __init__(self, dim=32, depth=2, d_state=8):
        super().__init__()
        self.inp = nn.Linear(28, dim)
        self.blocks = nn.ModuleList([MambaBlock(dim, d_state) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        h = self.inp(rows(x))
        for n, b in zip(self.norms, self.blocks):
            h = h + b(n(h))                                       # residual, pre-norm
        return self.head(h[:, -1])


class RowTransformer(nn.Module):
    """Rows as tokens with a causal mask would be fairer; this one sees all rows at once."""
    def __init__(self, dim=32, depth=2):
        super().__init__()
        self.inp = nn.Linear(28, dim)
        self.pos = nn.Parameter(torch.randn(1, 28, dim) * 0.02)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads=2) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.inp(rows(x)) + self.pos)).mean(1))


class DWSepBlock(nn.Module):
    """Depthwise separable conv block with BatchNorm, SiLU and optional residual connection."""
    def __init__(self, c_in, c_out, k=3, residual=False):
        super().__init__()
        self.residual = residual and (c_in == c_out)
        self.dw = nn.Conv2d(c_in, c_in, k, padding=k // 2, groups=c_in, bias=False)
        self.bn1 = nn.BatchNorm2d(c_in)
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x):
        h = F.silu(self.bn1(self.dw(x)))
        h = self.bn2(self.pw(h))
        return F.silu(h + x) if self.residual else F.silu(h)


class MicroDWNet(nn.Module):
    """1,750 params: 5-stage depthwise-separable residual CNN (3x3) + BN + SiLU + GAP."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
        )
        self.b1 = DWSepBlock(8, 12, k=3)
        self.b2 = DWSepBlock(12, 16, k=3)
        self.b3 = DWSepBlock(16, 16, k=3, residual=True)
        self.b4 = DWSepBlock(16, 16, k=3, residual=True)
        self.head = nn.Linear(16, 10)

    def forward(self, x):
        x = self.b1(self.stem(x))          # 28x28
        x = F.max_pool2d(x, 2)             # 14x14
        x = self.b3(self.b2(x))            # 14x14
        x = F.max_pool2d(x, 2)             # 7x7
        x = self.b4(x)                     # 7x7
        return self.head(x.mean((2, 3)))


class MicroDW5Net(nn.Module):
    """1,896 params: large-kernel 5x5 depthwise-separable CNN + SE channel attention + GAP."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
        )
        self.b1 = DWSepBlock(8, 12, k=5)
        self.b2 = DWSepBlock(12, 14, k=5)
        self.b3 = DWSepBlock(14, 16, k=5)
        self.se = nn.Sequential(
            nn.Linear(16, 4),
            nn.SiLU(),
            nn.Linear(4, 16),
            nn.Sigmoid(),
        )
        self.head = nn.Linear(16, 10)

    def forward(self, x):
        x = self.b1(self.stem(x))          # 28x28
        x = F.max_pool2d(x, 2)             # 14x14
        x = self.b2(x)                     # 14x14
        x = F.max_pool2d(x, 2)             # 7x7
        x = self.b3(x)                     # 7x7
        g = x.mean((2, 3))
        return self.head(g * self.se(g))


MODELS = {
    "raw_mlp": lambda **k: RawMLP(),
    "cnn": lambda **k: CNN(**k),
    "cnn_attn": lambda **k: CNNAttention(),
    "vit": lambda **k: TinyViT(),
    "rnn": lambda **k: RowRNN("rnn", 96),
    "lstm": lambda **k: RowRNN("lstm", 64),
    "gru": lambda **k: RowRNN("gru", 72),
    "mamba": lambda **k: RowMamba(),
    "row_tf": lambda **k: RowTransformer(),
    "micro_dw": lambda **k: MicroDWNet(),
    "micro_dw5": lambda **k: MicroDW5Net(),
}

FAMILY = {"raw_mlp": "MLP", "cnn": "CNN", "cnn_attn": "CNN+attention", "vit": "Transformer",
          "rnn": "recurrence", "lstm": "recurrence", "gru": "recurrence", "mamba": "state-space",
          "row_tf": "Transformer", "micro_dw": "DW-CNN", "micro_dw5": "DW-CNN+SE"}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
