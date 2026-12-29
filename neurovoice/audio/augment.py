"""Light augmentation, used on training batches only.

You won't find time-stretching or pitch-shifting here, and that's on purpose.
Both would change speech rate, pauses or pitch, which are exactly the things
that might signal disease.
"""
from __future__ import annotations

import torch


def augment(x: torch.Tensor, time_mask: int = 30, feat_mask: int = 4,
            noise_std: float = 0.05) -> torch.Tensor:
    """Add a little noise, then blank out one stretch of time and a few features.

    `x` is a standardised batch of shape (batch, frames, features).
    """
    x = x + noise_std * torch.randn_like(x)
    batch_size, n_frames, n_features = x.shape

    for i in range(batch_size):
        # hide a random stretch of time
        width = int(torch.randint(0, min(time_mask, n_frames // 4) + 1, (1,)))
        start = int(torch.randint(0, n_frames - width + 1, (1,)))
        x[i, start: start + width] = 0.0

        # hide a random band of features
        height = int(torch.randint(0, feat_mask + 1, (1,)))
        first = int(torch.randint(0, n_features - height + 1, (1,)))
        x[i, :, first: first + height] = 0.0

    return x
