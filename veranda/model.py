"""Small decoder-only Transformer for next-character prediction."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    width: int = 40
    heads: int = 4
    layers: int = 1
    context: int = 64


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_output = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(),
            nn.Linear(4 * width, width, bias=False),
        )

    def forward(self, hidden):
        batch, length, width = hidden.shape
        projected = self.qkv(self.attention_norm(hidden))
        heads = projected.reshape(batch, length, 3, self.heads, width // self.heads)
        query, key, value = heads.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        hidden = hidden + self.attention_output(attended.transpose(1, 2).reshape(batch, length, width))
        return hidden + self.mlp(self.mlp_norm(hidden))


class SeedModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        if min(config.context, config.layers, config.width, config.heads) < 1 or config.width % config.heads:
            raise ValueError("Positive model dimensions and width divisible by heads required")
        if config.vocab_size <= 2:
            raise ValueError("Need ordinary characters in vocabulary")
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.positions = nn.Embedding(config.context, config.width)
        self.blocks = nn.Sequential(*(DecoderBlock(config) for _ in range(config.layers)))
        self.final_norm = nn.LayerNorm(config.width)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids):
        length = ids.shape[1]
        if not 0 < length <= self.config.context:
            raise ValueError("Input length outside model context")
        positions = torch.arange(length, device=ids.device)
        hidden = self.tokens(ids) + self.positions(positions)
        return F.linear(self.final_norm(self.blocks(hidden)), self.tokens.weight)
