"""Frozen ImageNet MobileNetV3-Small features with a trainable binary head."""
import os
from common import ROOT
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1


def build_model(pretrained=True):
    model = mobilenet_v3_small(weights=WEIGHTS if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    model.features.eval()
    return model


def extract_batch(model, images, device):
    # Apply the weights' documented resize, crop, rescaling, and normalization.
    images = images.to(device=device, dtype=torch.float32).div(255)
    images = WEIGHTS.transforms()(images)
    return model.avgpool(model.features(images)).flatten(1)
