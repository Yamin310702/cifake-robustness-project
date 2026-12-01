"""Matched clean/blur views and differentiable paired losses for CIFAKE."""
import numpy as np
from PIL import Image, ImageFilter
import torch
from torch import nn
from torch.nn import functional as F
from spatial_frequency_cnn import SpatialFrequencyCNN, spectrum_from_uint8


class PairedSpatialFrequencyCNN(SpatialFrequencyCNN):
    """Same parameters/checkpoint keys as SpatialFrequencyCNN; exposes fusion features."""
    def forward_with_features(self, rgb, spectrum):
        spatial = self.rgb_branch(rgb)
        frequency = self.frequency_branch(spectrum)
        gate = self.gate(torch.cat([spatial, frequency], dim=1))
        fused = gate * spatial + (1 - gate) * frequency
        return self.classifier(fused), fused


def blur_view(images, rng, radius_min=.2, radius_max=1.5):
    """Fresh per-image Pillow blur at native 32x32, independent of class labels."""
    radii = rng.uniform(radius_min, radius_max, size=len(images))
    output = np.empty(tuple(images.shape), dtype=np.uint8)
    for i, (pixels, radius) in enumerate(zip(images.numpy(), radii)):
        picture = Image.fromarray(pixels.transpose(1, 2, 0))
        output[i] = np.asarray(picture.filter(ImageFilter.GaussianBlur(float(radius)))).transpose(2, 0, 1)
    result = torch.from_numpy(output)
    return result, spectrum_from_uint8(result), radii


def paired_losses(clean_logits, altered_logits, clean_features, altered_features, labels,
                  feature_weight=0., prediction_weight=0.):
    """Both strategies have exactly the same 50/50 clean/altered CE supervision."""
    ce = .5 * (F.cross_entropy(clean_logits, labels) + F.cross_entropy(altered_logits, labels))
    feature = (1 - F.cosine_similarity(clean_features, altered_features, dim=1)).mean()
    logp, logq = F.log_softmax(clean_logits, dim=1), F.log_softmax(altered_logits, dim=1)
    # Symmetric KL; gradients flow through both views, with no teacher or labels from validation.
    prediction = .5 * ((logp.exp() * (logp - logq)).sum(1) + (logq.exp() * (logq - logp)).sum(1)).mean()
    return ce + feature_weight * feature + prediction_weight * prediction, ce, feature, prediction
