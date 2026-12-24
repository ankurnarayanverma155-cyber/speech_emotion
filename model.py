"""Temporal CNN and batch preparation for speech features."""
import numpy as np
import torch
from torch import nn

from audio_features import N_FEATURES


def collate_examples(examples):
    features, labels = zip(*examples)
    lengths = torch.tensor([len(item) for item in features])
    timesteps = (int(lengths.max()) + 3) // 4 * 4
    padded = np.zeros((len(features), N_FEATURES, timesteps), dtype=np.float32)
    for index, item in enumerate(features):
        padded[index, :, :len(item)] = item.T
    mask = torch.arange(timesteps)[None, None, :] < lengths[:, None, None]
    return torch.from_numpy(padded), mask, torch.tensor(labels)


def block(in_channels, out_channels, kernel):
    return nn.Sequential(
        nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
    )


class EmotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([block(N_FEATURES, 48, 7), block(48, 72, 5), block(72, 96, 3)])
        self.pool = nn.MaxPool1d(2)
        self.classifier = nn.Sequential(
            nn.Linear(192, 96), nn.ReLU(), nn.Dropout(0.30), nn.Linear(96, 8),
        )

    def forward(self, features, mask):
        for index, conv in enumerate(self.blocks):
            features = conv(features) * mask
            if index < 2:
                features = self.pool(features)
                mask = mask[..., ::2] | mask[..., 1::2]
        average = features.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        peak = features.masked_fill(~mask, float("-inf")).amax(dim=-1)
        return self.classifier(torch.cat([average, peak], dim=1))
