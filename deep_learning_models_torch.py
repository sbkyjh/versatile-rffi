import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Simple scaled dot-product multi-head self-attention.

    Inputs/outputs are shape: (batch, seq_len, d_model)
    """

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")

        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.dense = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len, d_model) -> (batch, num_heads, seq_len, depth)
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.num_heads, self.depth)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # q,k,v: (batch, seq_len, d_model)
        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        # scores: (batch, num_heads, seq_len_q, seq_len_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.depth)

        if mask is not None:
            # Expect mask broadcastable to scores; mask==0 means "masked out".
            scores = scores + (mask * -1e9)

        attn = torch.softmax(scores, dim=-1)

        # context: (batch, num_heads, seq_len_q, depth)
        context = torch.matmul(attn, v)

        # concat: (batch, seq_len, d_model)
        context = context.permute(0, 2, 1, 3).contiguous()
        bsz, seq_len, _, _ = context.shape
        context = context.view(bsz, seq_len, self.d_model)

        return self.dense(context)


class PositionEmbedding(nn.Module):
    def __init__(self, maxlen: int, embed_dim: int):
        super().__init__()
        self.maxlen = maxlen
        self.embed_dim = embed_dim
        self.pos_emb = nn.Embedding(input_dim=maxlen, embedding_dim=embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embed_dim)
        seq_len = x.shape[1]
        if seq_len > self.maxlen:
            raise ValueError(f"seq_len={seq_len} exceeds maxlen={self.maxlen}")
        positions = torch.arange(seq_len, device=x.device, dtype=torch.long)
        return x + self.pos_emb(positions)[None, :, :]


class TransformerEncoder(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, rate: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff

        self.mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dff),
            nn.ReLU(),
            nn.Linear(dff, d_model),
        )
        self.layernorm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.layernorm2 = nn.LayerNorm(d_model, eps=1e-6)

        # Kept for API parity; TF version had dropout commented out.
        self.rate = rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_output = self.mha(x, x, x)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2


class _TransformerRFFI(nn.Module):
    def __init__(
        self,
        maximum_position_encoding: int,
        embed_dim: int,
        num_heads: int,
        num_classes: int,
        dff: int = 256,
    ):
        super().__init__()
        self.pos_embedding_layer = PositionEmbedding(maxlen=maximum_position_encoding, embed_dim=embed_dim)
        self.encoder_layer_1 = TransformerEncoder(embed_dim, num_heads, dff)
        self.encoder_layer_2 = TransformerEncoder(embed_dim, num_heads, dff)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embed_dim)
        x = self.pos_embedding_layer(x)
        x = self.encoder_layer_1(x)
        x = self.encoder_layer_2(x)
        x = x.mean(dim=1)  # GlobalAveragePooling1D
        return self.classifier(x)  # logits


def rff_transformer(maximum_position_encoding: int, embed_dim: int, num_heads: int, num_classes: int) -> nn.Module:
    return _TransformerRFFI(
        maximum_position_encoding=maximum_position_encoding,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_classes=num_classes,
    )


class _LSTMModel(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int, hidden_size: int = 256):
        super().__init__()
        self.lstm1 = nn.LSTM(embed_dim, hidden_size, num_layers=1, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embed_dim)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x.mean(dim=1)  # GlobalAveragePooling1D
        return self.classifier(x)  # logits


def lstm_model(num_classes: int, embed_dim: int) -> nn.Module:
    return _LSTMModel(num_classes=num_classes, embed_dim=embed_dim)


class _GRUModel(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int, hidden_size: int = 256):
        super().__init__()
        self.gru1 = nn.GRU(embed_dim, hidden_size, num_layers=1, batch_first=True)
        self.gru2 = nn.GRU(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embed_dim)
        x, _ = self.gru1(x)
        x, _ = self.gru2(x)
        x = x.mean(dim=1)  # GlobalAveragePooling1D
        return self.classifier(x)  # logits


def gru_model(num_classes: int, embed_dim: int) -> nn.Module:
    return _GRUModel(num_classes=num_classes, embed_dim=embed_dim)


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, first_layer: bool = False):
        super().__init__()
        padding = kernel_size // 2  # "same" for odd kernel sizes

        self.first_layer = first_layer
        if first_layer or in_channels != out_channels:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.proj = nn.Identity()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fx = self.conv1(x)
        fx = F.relu(fx)
        fx = self.conv2(fx)

        skip = self.proj(x)
        out = F.relu(skip + fx)
        return out


class _FCNModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.res1 = ResBlock(64, 64, kernel_size=3, first_layer=False)
        self.res2 = ResBlock(64, 64, kernel_size=3, first_layer=False)
        self.res3 = ResBlock(64, 128, kernel_size=3, first_layer=True)
        self.res4 = ResBlock(128, 128, kernel_size=3, first_layer=False)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, H, W)
        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)

        x = self.gap(x).flatten(1)
        return self.classifier(x)  # logits


def FCN_model(num_classes: int) -> nn.Module:
    return _FCNModel(num_classes=num_classes)

