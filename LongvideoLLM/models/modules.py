# models/modules.py

import torch
import torch.nn as nn
from torch.fft import rfft, irfft
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMQFormer, SmolVLMVisionTransformer

class TimeAwareClipEncoder(nn.Module):
    """时间感知片段编码器 (源自 TemporalVLM 思想)"""
    def __init__(self, vision_encoder: SmolVLMVisionTransformer, qformer: SmolVLMQFormer):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.qformer = qformer

    def forward(self, pixel_values):
        batch_size, num_frames, C, H, W = pixel_values.shape
        pixel_values = pixel_values.view(-1, C, H, W)
        frame_features = self.vision_encoder(pixel_values)[0]
        # QFormer接收(batch*frames, seq_len, dim)，输出(batch*frames, num_queries, dim)
        clip_features = self.qformer(frame_features)[0]
        # 将多帧的查询结果在序列维度上平均，得到片段的最终表示
        clip_features = clip_features.view(batch_size, num_frames, -1, clip_features.shape[-1]).mean(dim=1)
        return clip_features

class AdaptiveSpectralBlock(nn.Module):
    """自适应频谱块 (源自 TSLANet 思想)"""
    def __init__(self, hidden_size, num_frequency_bands, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        # 使用 Xavier 初始化以获得更好的初始权重
        self.global_filter = nn.Parameter(torch.empty(hidden_size, num_frequency_bands, dtype=torch.cfloat))
        self.local_filter = nn.Parameter(torch.empty(hidden_size, num_frequency_bands, dtype=torch.cfloat))
        nn.init.xavier_normal_(self.global_filter.real)
        nn.init.zeros_(self.global_filter.imag)
        nn.init.xavier_normal_(self.local_filter.real)
        nn.init.zeros_(self.local_filter.imag)
        self.adaptive_threshold = nn.Parameter(torch.tensor(0.1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x.permute(0, 2, 1) # (batch, hidden_size, sequence_length)
        x_fft = rfft(x, n=x.size(-1), dim=-1)
        power_spectrum = x_fft.abs().pow(2)
        threshold_val = torch.quantile(power_spectrum.flatten(1), self.adaptive_threshold.clamp(0.01, 0.99), dim=1, keepdim=True).unsqueeze(-1)
        mask = (power_spectrum >= threshold_val).to(x_fft.dtype)
        x_fft_filtered = x_fft * mask
        x_global = self.global_filter * x_fft
        x_local = self.local_filter * x_fft_filtered
        x_integrated = x_global + x_local
        x_time_domain = irfft(x_integrated, n=x.size(-1), dim=-1)
        x_time_domain = x_time_domain.permute(0, 2, 1) # (batch, sequence_length, hidden_size)
        return self.dropout(x_time_domain)