# Patched stub: satisfies transformers import check without flash_attn on aarch64.
import torch
import torch.nn as nn


class FlashAttention(nn.Module):
    """Unused when config.use_flash_attn=False; present only for import compatibility."""

    def __init__(self, softmax_scale=None, attention_dropout=0.0, device=None, dtype=None):
        super().__init__()
