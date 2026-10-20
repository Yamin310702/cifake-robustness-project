"""Our simple CNN for classifying CIFAKE images as FAKE or REAL."""

import torch
from torch import nn


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Each block learns image features and reduces image size by half.
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # The 32x32 image becomes 128 feature maps of size 4x4.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2),  # 0 = FAKE, 1 = REAL
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)


def prepare_batch(images, labels, device):
    # Convert pixel values from 0-255 to -1 to 1 for both splits.
    images = images.to(device=device, dtype=torch.float32)
    images = images / 127.5 - 1.0
    labels = labels.to(device)
    return images, labels
