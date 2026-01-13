import logging
import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from erl.utils import resolve_nn_activation
from typing import Optional

class Transformer(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim=None, num_layers=4, activation='elu', dropout=0.0):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(
            [VanillaTransformerBlock(hidden_dim, num_heads, ff_dim, activation, dropout) for _ in range(num_layers)]
        )
    def forward(self, x, key_padding_mask: Optional[torch.Tensor] = None, attn_mask: Optional[torch.Tensor] = None):
        for block in self.transformer_blocks:
            x = block(x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return x

class VanillaTransformerBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim=None, activation='elu', dropout=0.0):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        ff_dim = ff_dim or hidden_dim * 4
        self.linear1 = nn.Linear(hidden_dim, ff_dim)
        self.linear2 = nn.Linear(ff_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.activation = resolve_nn_activation(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask: Optional[torch.Tensor] = None, attn_mask: Optional[torch.Tensor] = None):
        attn_output, _ = self.attention(
            x, x, x,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask
        )
        x = self.norm1(x + attn_output)
        linear_output = self.linear2(self.activation(self.linear1(x)))
        linear_output = self.dropout(linear_output)
        x = self.norm2(x + linear_output)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, ff_dim=None, activation='elu', dropout=0.0):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        ff_dim = ff_dim or hidden_dim * 4
        self.linear1 = nn.Linear(hidden_dim, ff_dim)
        self.linear2 = nn.Linear(ff_dim, hidden_dim)
        self.norm1 = nn.RMSNorm(hidden_dim, eps=1e-5)
        self.norm2 = nn.RMSNorm(hidden_dim, eps=1e-5)
        self.activation = resolve_nn_activation(activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask: Optional[torch.Tensor] = None, attn_mask: Optional[torch.Tensor] = None):
        residual = x
        x_norm = self.norm1(x)
        attn_output, _ = self.attention(
            x_norm, x_norm, x_norm,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask
        )
        x = residual + attn_output

        residual = x
        x_norm = self.norm2(x)
        linear_output = self.linear2(self.activation(self.linear1(x_norm)))
        x = residual + self.dropout(linear_output)

        return x


class FeatureEmbedding(nn.Module):
    def __init__(self, input_dim, output_dim, activation="elu", use_bn=False):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.use_bn = use_bn
        if use_bn:
            self.bn = nn.BatchNorm1d(output_dim)
        self.activation = resolve_nn_activation(activation)

    def forward(self, x):
        x = self.linear(x)
        if self.use_bn:
            if x.dim() == 3:
                b, s, f = x.shape
                x = x.view(-1, f)
                x = self.bn(x)
                x = x.view(b, s, f)
            else:
                x = self.bn(x)
        return self.activation(x)

class FeatureEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, activation="elu"):
        super().__init__()
        layers = []
        current_dim = input_dim
        for dim in hidden_dims:
            layers.append(nn.Linear(current_dim, dim))
            layers.append(resolve_nn_activation(activation))
            current_dim = dim
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class RMSNorm(nn.Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-6, elementwise_affine: bool = True, memory_efficient=False, device=None,
                 dtype=None):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            # mypy error: incompatible types in assignment
            normalized_shape = (normalized_shape,)  # type: ignore[assignment]
        self.normalized_shape = tuple(normalized_shape)  # type: ignore[arg-type]
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        factory_kwargs = {"device": device, "dtype": dtype}
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.empty(self.normalized_shape, **factory_kwargs))
        else:
            self.register_parameter('weight', None)

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        if self.weight is not None:
            output = output * self.weight
        return output

    def extra_repr(self) -> str:
        return f'{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}'

class LinearAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, project_dim=None, dropout=0.0, bias=True, batch_first=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.project_dim = project_dim if project_dim is not None else embed_dim
        self.head_dim = self.project_dim // num_heads
        assert self.head_dim * num_heads == self.project_dim

        self.q_proj = nn.Linear(embed_dim, self.project_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, self.project_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, self.project_dim, bias=bias)
        self.out_proj = nn.Linear(self.project_dim, embed_dim, bias=bias)

        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.q_proj.bias is not None:
            nn.init.constant_(self.q_proj.bias, 0)
            nn.init.constant_(self.k_proj.bias, 0)
            nn.init.constant_(self.v_proj.bias, 0)
            nn.init.constant_(self.out_proj.bias, 0)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None, need_weights=False):
        batch_size, seq_len, _ = query.shape

        q = self.q_proj(query).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(key).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(value).reshape(batch_size, seq_len, self.num_heads, self.head_dim)

        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0

        k_reshaped = k.permute(0, 2, 3, 1)  # [batch_size, num_heads, head_dim, seq_len]
        v_reshaped = v.permute(0, 2, 1, 3)  # [batch_size, num_heads, seq_len, head_dim]
        kv = torch.matmul(k_reshaped, v_reshaped)  # [batch_size, num_heads, head_dim, head_dim]

        q_reshaped = q.permute(0, 2, 1, 3)  # [batch_size, num_heads, seq_len, head_dim]
        qkv = torch.matmul(q_reshaped, kv)  # [batch_size, num_heads, seq_len, head_dim]
        qkv = qkv.permute(0, 2, 1, 3)  # [batch_size, seq_len, num_heads, head_dim]

        k_sum = k.sum(dim=1)  # [batch_size, num_heads, head_dim]

        k_sum_expanded = k_sum.unsqueeze(1)  # [batch_size, 1, num_heads, head_dim]
        normalizer = torch.sum(q * k_sum_expanded, dim=-1, keepdim=True)  # [batch_size, seq_len, num_heads, 1]

        output = qkv / (normalizer + 1e-8)

        output = output.reshape(batch_size, seq_len, self.embed_dim)
        output = self.dropout(self.out_proj(output))

        return output, None