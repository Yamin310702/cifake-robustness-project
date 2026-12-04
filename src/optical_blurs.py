"""Deterministic synthetic motion/defocus blur at CIFAKE's native resolution."""
import numpy as np
from scipy.ndimage import convolve

CONDITIONS = [{'name': 'original', 'family': 'original', 'strength': 0}] + [
    {'name': f'motion_l{length}_a{angle}', 'family': 'motion', 'strength': length, 'angle': angle}
    for length in [3, 5, 7] for angle in [0, 45, 90]
] + [{'name': f'defocus_r{r}', 'family': 'defocus', 'strength': r} for r in [1, 2, 3]]


def kernel(condition):
    family = condition['family']
    if family == 'original':
        return np.ones((1, 1), np.float32)
    if family == 'motion':
        length = int(condition['strength'])
        center = (length - 1) / 2
        theta = np.deg2rad(condition['angle'])
        t = np.linspace(-center, center, 257)
        x, y = center + t * np.cos(theta), center + t * np.sin(theta)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        result = np.zeros((length, length), np.float64)
        for dx in [0, 1]:
            for dy in [0, 1]:
                xx, yy = x0 + dx, y0 + dy
                weight = (1 - np.abs(x - xx)) * (1 - np.abs(y - yy))
                ok = (xx >= 0) & (xx < length) & (yy >= 0) & (yy < length)
                np.add.at(result, (yy[ok], xx[ok]), weight[ok])
    elif family == 'defocus':
        radius = int(condition['strength'])
        size = 2 * radius + 1
        # Pixel-area integration of a uniform circular disk, 32x32 subpixels/pixel.
        offsets = (np.arange(32) + .5) / 32 - .5
        centers = np.arange(size) - radius
        coords = (centers[:, None] + offsets).reshape(-1)
        yy, xx = np.meshgrid(coords, coords, indexing='ij')
        disk = (xx * xx + yy * yy <= radius * radius).astype(float)
        result = disk.reshape(size, 32, size, 32).mean(axis=(1, 3))
    else:
        raise ValueError(f'Unknown blur family: {family}')
    return (result / result.sum()).astype(np.float32)


def apply_blur(images, condition):
    """NCHW uint8 -> NCHW uint8; reflect padding, no channel/batch mixing."""
    values = np.asarray(images)
    if values.ndim != 4 or values.shape[1:] != (3, 32, 32) or values.dtype != np.uint8:
        raise ValueError('Expected uint8 [N,3,32,32]')
    if condition['family'] == 'original':
        return values.copy()
    psf = kernel(condition)
    blurred = convolve(values.astype(np.float32), psf[None, None], mode='reflect')
    return np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
