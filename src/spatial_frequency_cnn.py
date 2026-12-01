"""Small CIFAKE RGB/frequency fusion experiment; trained from random weights.

This is a project-specific implementation, not a claim of a novel research method.
FFT preprocessing runs on CPU; learned convolutional branches support MPS.
"""
import numpy as np
import torch
from torch import nn


def spectrum_from_uint8(images):
    """CPU NCHW uint8 RGB -> standardized, centered log-magnitude luminance FFT.

    Compute from the supplied pixels, including any evaluation degradation.
    No dataset statistics, labels, or phase information enter this transform.
    """
    values = np.asarray(images)
    if values.ndim != 4 or values.shape[1:] != (3, 32, 32) or values.dtype != np.uint8:
        raise ValueError('Expected uint8 [N,3,32,32] RGB images')
    gray = np.sum(values.astype(np.float32) / 255 * np.array([.299, .587, .114], dtype=np.float32)[None, :, None, None], axis=1)
    gray -= gray.mean(axis=(-2, -1), keepdims=True)
    magnitude = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray, norm='ortho'), axes=(-2, -1))))
    magnitude -= magnitude.mean(axis=(-2, -1), keepdims=True)
    magnitude /= np.maximum(magnitude.std(axis=(-2, -1), keepdims=True), 1e-6)
    return torch.from_numpy(magnitude[:, None].astype(np.float32))


def branch(channels):
    blocks = []
    for cin, cout in zip(channels[:-1], channels[1:]):
        blocks.extend([nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
    blocks.extend([nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(channels[-1] * 4, 128), nn.ReLU()])
    return nn.Sequential(*blocks)


class SpatialFrequencyCNN(nn.Module):
    def __init__(self, variant='rgb_frequency'):
        super().__init__()
        if variant not in ('rgb_only', 'rgb_frequency'):
            raise ValueError(f'Unknown variant: {variant}')
        self.variant = variant
        self.rgb_branch = branch([3, 32, 64, 128])
        if variant == 'rgb_frequency':
            self.frequency_branch = branch([1, 16, 32, 64])
            self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 2))

    def forward(self, rgb, spectrum=None):
        spatial = self.rgb_branch(rgb)
        if self.variant == 'rgb_frequency':
            if spectrum is None:
                raise ValueError('Frequency branch requires a spectrum of the same images')
            frequency = self.frequency_branch(spectrum)
            gate = self.gate(torch.cat([spatial, frequency], dim=1))
            spatial = gate * spatial + (1 - gate) * frequency
        return self.classifier(spatial)  # logits: index 0 FAKE, index 1 REAL


def prepare_inputs(images, device, spectrum=None):
    if spectrum is None:
        spectrum = spectrum_from_uint8(images)
    return images.to(device=device, dtype=torch.float32).div(127.5).sub(1), spectrum.to(device)
