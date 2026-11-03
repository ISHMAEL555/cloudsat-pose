"""Numpy-only image maths for the synthetic data: space backgrounds, compositing, sensor effects.

Images are float arrays in [0, 1] with shape (height, width, channels).
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

BLACK_PROBABILITY = 0.3
STAR_COUNT_RANGE = (40, 900)
PEAK_BRIGHTNESS_RANGE = (0.3, 1.0)
BLURRED_STAR_FRACTION = 0.05
BLURRED_STAR_SIGMA_RANGE = (0.6, 1.2)
BLUR_SIGMA_RANGE = (0.3, 0.8)
NOISE_SIGMA_RANGE = (0.002, 0.01)


def gaussian_blur(image: FloatArray, sigma: float) -> FloatArray:
    """Blur each channel with a separable Gaussian, renormalised at the edges."""
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    def convolve(array: FloatArray, axis: int) -> FloatArray:
        padded = np.apply_along_axis(np.convolve, axis, array, kernel, mode="same")
        weight = np.convolve(np.ones(array.shape[axis]), kernel, mode="same")
        shape = [1] * array.ndim
        shape[axis] = -1
        return padded / weight.reshape(shape)

    return convolve(convolve(image, 0), 1)


def star_layer(
    rng: np.random.Generator, height: int, width: int, count: int, peak: float
) -> FloatArray:
    """Return a single-channel image of point stars with random brightness up to a peak."""
    layer = np.zeros((height, width))
    rows = rng.integers(0, height, count)
    cols = rng.integers(0, width, count)
    # Most stars are faint: squaring a uniform draw skews the distribution low.
    np.add.at(layer, (rows, cols), peak * rng.random(count) ** 2)
    return np.clip(layer, 0.0, 1.0)


def space_background(rng: np.random.Generator, height: int, width: int) -> FloatArray:
    """Return an RGB background: pure black, or a star field with a few blurred stars."""
    if rng.random() < BLACK_PROBABILITY:
        return np.zeros((height, width, 3))
    count = int(rng.integers(*STAR_COUNT_RANGE))
    peak = float(rng.uniform(*PEAK_BRIGHTNESS_RANGE))
    blurred_count = int(round(count * BLURRED_STAR_FRACTION))
    sharp = star_layer(rng, height, width, count - blurred_count, peak)
    # Blurring spreads a star's energy, so the blurred layer is scaled up to stay visible.
    sigma = float(rng.uniform(*BLURRED_STAR_SIGMA_RANGE))
    soft = gaussian_blur(star_layer(rng, height, width, blurred_count, peak)[..., None], sigma)
    soft = soft[..., 0] * (2.0 * np.pi * sigma**2)
    return np.repeat(np.clip(sharp + soft, 0.0, 1.0)[..., None], 3, axis=2)


def composite(rgba: FloatArray, background: FloatArray) -> FloatArray:
    """Return a straight-alpha RGBA image laid over an RGB background."""
    alpha = rgba[..., 3:]
    return alpha * rgba[..., :3] + (1.0 - alpha) * background


def apply_sensor_effects(image: FloatArray, rng: np.random.Generator) -> FloatArray:
    """Return the image with mild Gaussian blur and noise, clipped to [0, 1]."""
    blurred = gaussian_blur(image, float(rng.uniform(*BLUR_SIGMA_RANGE)))
    noise = rng.normal(0.0, float(rng.uniform(*NOISE_SIGMA_RANGE)), image.shape)
    return np.clip(blurred + noise, 0.0, 1.0)
