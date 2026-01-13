import torch
import torch.nn as nn
from erl.utils import resolve_nn_activation
from erl.utils import build_mlp
from typing import Optional


class StateHistoryEncoder(nn.Module):
    def __init__(self, input_channels, length, cfg):
        super(StateHistoryEncoder, self).__init__()
        self.length = length
        self._init_cnn(input_channels, **cfg)

    def _init_cnn(self, input_channels, conv_params, activation, mlp_head, flatten, **kwargs):
        activation_fn = resolve_nn_activation(activation)

        conv_layers = []
        channels = input_channels
        for conv_param in conv_params:
            conv_layers.append(nn.Conv1d(in_channels=channels, **conv_param))
            conv_layers.append(activation_fn)
            channels = conv_param['out_channels']
        if flatten:
            conv_layers.append(nn.Flatten())
        self.conv_layers = nn.Sequential(*conv_layers)

        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, self.length)  # [batch_size, channels, length]
            dummy_out = self.conv_layers(dummy_input)
            self.conv_output_dims = dummy_out.shape[1]
        if mlp_head is not None:
            self.mlp_head = build_mlp(input_dim=self.conv_output_dims, **mlp_head)
        else:
            self.mlp_head = nn.Identity()

    def forward(self, sequence, feature_end=True):
        if feature_end:
            sequence = sequence.permute((0, 2, 1))
        outputs = self.conv_layers(sequence)
        return self.mlp_head(outputs)


class ChannelAttention(nn.Module):
    """CBAM Channel Attention for 1D CNN."""
    def __init__(self, in_channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(in_channels, in_channels // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(in_channels // ratio, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, L]
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out) * x

class TemporalAttention(nn.Module):
    """CBAM Temporal (spatial) Attention for 1D CNN."""
    def __init__(self, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, L]
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv1(attn))
        return attn * x

class ConvBlock(nn.Module):
    """Conv1d + Norm + Act + CBAM (CA/TA)"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, activation='elu', norm=None, use_ca=False, use_ta=False, ca_ratio=16, ta_kernel=3):
        super().__init__()

        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride)

        self.use_ln = (norm == 'ln')
        self.use_bn = (norm == 'bn')

        if self.use_ln:
            self.norm = nn.LayerNorm(out_channels)
        elif self.use_bn:
            self.norm = nn.BatchNorm1d(out_channels)
        else:
            self.norm = nn.Identity()
        self.act = resolve_nn_activation(activation)

        self.ca = ChannelAttention(out_channels, ca_ratio) if use_ca else nn.Identity()
        self.ta = TemporalAttention(ta_kernel) if use_ta else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)

        if self.use_ln:
            x = x.permute(0, 2, 1)
            x = self.norm(x)
            x = x.permute(0, 2, 1)
        else:
            x = self.norm(x)

        x = self.act(x)
        x = self.ca(x)
        x = self.ta(x)
        return x

class CBAMStateHistoryEncoder(nn.Module):
    def __init__(self, input_channels, length, cfg):
        super(CBAMStateHistoryEncoder, self).__init__()
        self.length = length
        self._init_cnn(input_channels, **cfg)

    def _init_cnn(self, input_channels, conv_params, activation, mlp_head, flatten, **kwargs):
        conv_layers = []
        channels = input_channels
        for conv_param in conv_params:
            conv_layers.append(ConvBlock(in_channels=channels, **conv_param, activation=activation))
            channels = conv_param["out_channels"]
        if flatten:
            conv_layers.append(nn.Flatten())
        self.conv_layers = nn.Sequential(*conv_layers)

        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, self.length)  # [batch_size, channels, length]
            dummy_out = self.conv_layers(dummy_input)
            output_dim = dummy_out.shape[1]

        if mlp_head is not None:
            self.mlp_head = build_mlp(input_dim=output_dim, **mlp_head)
            output_dim = mlp_head["hidden_dims"][-1]
        else:
            self.mlp_head = nn.Identity()
        self.output_dim = output_dim

    def forward(self, sequence, feature_end: bool =True):
        if feature_end:
            sequence = sequence.permute((0, 2, 1))
        outputs = self.conv_layers(sequence)
        return self.mlp_head(outputs)
