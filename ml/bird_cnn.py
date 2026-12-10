"""Lazy, cached local CNN inference used only by Milo-specific mode."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


@lru_cache(maxsize=2)
def load_backbone(path, expected_sha256):
    import torch
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Bird backbone does not match metadata; deploy the update files together.')
    torch.set_num_threads(2)
    return torch.jit.load(str(path), map_location='cpu').eval()


def extract(image, path, expected_sha256):
    import torch
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255
    rgb = (rgb - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
    with torch.inference_mode():
        return load_backbone(str(Path(path).resolve()), expected_sha256)(tensor)[0].numpy().copy()
