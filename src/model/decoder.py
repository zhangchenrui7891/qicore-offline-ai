from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn
from torch.nn import functional as F

HARD_MAX_PARAMS = 100_000_000
HARD_MAX_SEQ_LEN = 2048


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    max_seq_len: int = 128
    dim: int = 64
    hidden_dim: int = 192
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 2

    @classmethod
    def exact_100m(cls, max_seq_len: int = 128):
        return cls(
            max_seq_len=max_seq_len,
            dim=1000,
            hidden_dim=3749,
            n_layers=7,
            n_heads=10,
            n_kv_heads=5,
        )

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer")
        if self.dim % self.n_heads or self.head_dim % 2:
            raise ValueError("dim must divide into equal, even-sized attention heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (
            self.max_seq_len > HARD_MAX_SEQ_LEN
            or self.parameter_count > HARD_MAX_PARAMS
        ):
            raise ValueError(
                "the reference model allows at most 2048 tokens and 100M parameters"
            )
        if self.n_layers > 64:
            raise ValueError("the reference model supports at most 64 decoder layers")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def parameter_count(self) -> int:
        # Tied input/output embedding, two RMSNorm scales per block, one final scale.
        kv_dim = self.head_dim * self.n_kv_heads
        attention = 2 * self.dim * (self.dim + kv_dim)
        swiglu = 3 * self.dim * self.hidden_dim
        block = attention + swiglu + 2 * self.dim
        return self.vocab_size * self.dim + self.n_layers * block + self.dim


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        value = x.float()
        normalized = value * torch.rsqrt(
            value.square().mean(dim=-1, keepdim=True) + 1e-5
        )
        return (normalized * self.weight).to(x.dtype)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate adjacent channel pairs, broadcasting position over batch and heads."""
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.groups = config.n_heads // config.n_kv_heads
        kv_dim = config.n_kv_heads * self.head_dim
        self.query = nn.Linear(config.dim, config.dim, bias=False)
        self.key = nn.Linear(config.dim, kv_dim, bias=False)
        self.value = nn.Linear(config.dim, kv_dim, bias=False)
        self.output = nn.Linear(config.dim, config.dim, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, length, dim = x.shape

        def heads(projection: nn.Linear) -> Tensor:
            return (
                projection(x).reshape(batch, length, -1, self.head_dim).transpose(1, 2)
            )

        q = apply_rope(heads(self.query), cos, sin)
        k = apply_rope(heads(self.key), cos, sin)
        v = heads(self.value)
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.output(attended.transpose(1, 2).reshape(batch, length, dim))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.dim)
        self.attention = CausalAttention(config)
        self.ffn_norm = RMSNorm(config.dim)
        self.gate = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.up = nn.Linear(config.dim, config.hidden_dim, bias=False)
        self.down = nn.Linear(config.hidden_dim, config.dim, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x), cos, sin)
        normed = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(normed)) * self.up(normed))


class DecoderOnlyTransformer(nn.Module):
    """Map batches of token IDs to causal next-token logits with tied embeddings."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList(
            DecoderBlock(config) for _ in range(config.n_layers)
        )
        self.norm = RMSNorm(config.dim)
        frequencies = 10000.0 ** (
            -torch.arange(0, config.head_dim, 2).float() / config.head_dim
        )
        angles = torch.outer(torch.arange(config.max_seq_len).float(), frequencies)
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("expected token IDs with shape [batch, sequence]")
        batch, length = input_ids.shape
        cfg = self.config
        if batch == 0 or not 1 <= length <= cfg.max_seq_len:
            raise ValueError(
                "expected a nonempty batch within the configured context length"
            )
        # Bound work even when an SDPA kernel materializes full attention scores.
        per_layer = cfg.n_heads * length + 3 * cfg.hidden_dim + 10 * cfg.dim
        if batch * length * (cfg.vocab_size + cfg.n_layers * per_layer) > 256 * 1024**2:
            raise ValueError("batch exceeds the reference model activation budget")
        x = self.embedding(input_ids)
        cos, sin = self.rope_cos[:length], self.rope_sin[:length]
        for block in self.blocks:
            x = block(x, cos, sin)
        return F.linear(self.norm(x), self.embedding.weight)
