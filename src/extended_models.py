"""Additional CIFAKE transfer baselines with frozen ImageNet backbones."""
import os
from common import ROOT
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))

import torch
from torch import nn
from torchvision.models import (resnet18, ResNet18_Weights,
                                efficientnet_b0, EfficientNet_B0_Weights)

WEIGHTS = {"resnet18": ResNet18_Weights.IMAGENET1K_V1,
           "efficientnet_b0": EfficientNet_B0_Weights.IMAGENET1K_V1}


class FrozenTransferModel(nn.Module):
    def __init__(self, name, pretrained=True):
        super().__init__()
        self.name = name
        weights = WEIGHTS[name] if pretrained else None
        if name == "resnet18":
            base = resnet18(weights=weights)
            self.features = nn.Sequential(*list(base.children())[:-2])
            self.pool = base.avgpool
            self.feature_dim = base.fc.in_features
            self.head = nn.Linear(self.feature_dim, 2)
        elif name == "efficientnet_b0":
            base = efficientnet_b0(weights=weights)
            self.features = base.features
            self.pool = base.avgpool
            self.feature_dim = base.classifier[-1].in_features
            self.head = nn.Sequential(nn.Dropout(base.classifier[0].p), nn.Linear(self.feature_dim, 2))
        else:
            raise ValueError(f"Unknown model: {name}")
        for parameter in self.features.parameters():
            parameter.requires_grad = False
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        # Training the classifier must not update frozen BatchNorm buffers.
        self.features.eval()
        self.pool.eval()
        return self

    def prepare(self, images, device):
        images = images.to(device=device, dtype=torch.float32).div(255)
        return WEIGHTS[self.name].transforms()(images)

    def extract(self, images, device):
        return self.pool(self.features(self.prepare(images, device))).flatten(1)

    def forward(self, prepared_images):
        return self.head(self.pool(self.features(prepared_images)).flatten(1))

    def reset_head(self, seed):
        torch.manual_seed(seed)
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                module.reset_parameters()
