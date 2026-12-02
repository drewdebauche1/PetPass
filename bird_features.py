"""Color and feather-texture descriptors; colors alone never identify a pet."""
import numpy as np
from PIL import Image


def color_masks(image):
    hsv = np.asarray(image.convert('HSV'), dtype=float) / 255
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    chromatic = (saturation > .25) & (value > .15)
    return dict(green=chromatic & (hue >= .18) & (hue < .48),
                yellow=chromatic & (hue >= .10) & (hue < .18),
                red=chromatic & ((hue < .07) | (hue > .93)),
                pale=(saturation < .20) & (value > .65),
                dark=value < .25)


def describe_colors(image):
    small = image.resize((64, 64), Image.Resampling.BICUBIC)
    return {name: round(float(mask.mean()), 4) for name, mask in color_masks(small).items()}


def extract(image):
    image = image.resize((48, 48), Image.Resampling.BICUBIC)
    hsv = np.asarray(image.convert('HSV'), dtype=float) / 255
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Saturation weighting reduces the influence of gray walls and white bedding.
    histogram = np.histogram(hue, bins=12, range=(0, 1), weights=sat)[0]
    histogram /= max(histogram.sum(), 1e-8)
    parts = [histogram, np.quantile(sat, [.1, .25, .5, .75, .9])]
    masks = color_masks(image)
    for mask in masks.values():
        parts.append(np.array([mask.mean(), mask[8:40, 8:40].mean(),
                               mask[:24].mean(), mask[24:].mean()]))
    # Local contrast / edge directions describe feather pattern beyond color.
    gray = np.asarray(image.convert('L'), dtype=float) / 255
    dy, dx = np.gradient(gray)
    magnitude = np.sqrt(dx * dx + dy * dy)
    orientation = np.arctan2(dy, dx) % np.pi
    edges = np.histogram(orientation, bins=8, range=(0, np.pi), weights=magnitude)[0]
    edges /= max(edges.sum(), 1e-8)
    parts.extend([edges, np.quantile(magnitude, [.25, .5, .75, .9])])
    # Symmetric bands retain head/chest color layout across left/right views.
    for band in range(3):
        section = hsv[band*16:(band+1)*16]
        parts.append(np.array([section[..., 1].mean(), section[..., 2].mean()]))
    return np.concatenate(parts)
