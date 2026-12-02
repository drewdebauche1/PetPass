"""Classify a manually selected pet head using a PetPass model."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from bird_features import extract as bird_descriptor, describe_colors


def load_crop(path, box=None):
    if isinstance(path, Image.Image):
        image = ImageOps.exif_transpose(path).convert('RGB')
    else:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    if box is not None:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("Crop must be x1 y1 x2 y2, in ascending order within [0, 1].")
        width, height = image.size
        image = image.crop((round(x1 * width), round(y1 * height),
                            round(x2 * width), round(y2 * height)))
    if min(image.size) < 2:
        raise ValueError('Crop is too small.')
    return image


def features(path, box=None, *, spatial=False, bird_features=False,
             cnn_features=False, backbone_path=None, backbone_sha256=None):
    image = load_crop(path, box)
    rgb = np.asarray(image.resize((48, 48), Image.Resampling.BICUBIC)) / 255.0
    axis = np.linspace(-1, 1, 48)
    center = axis[:, None] ** 2 + axis[None, :] ** 2 < .65
    pixels = rgb[center]
    brightness = pixels.mean(axis=1)
    warmth = (pixels[:, 0] - pixels[:, 2]) / (brightness + .12)
    quantiles = [.25, .50, .75]
    summary = [np.quantile(brightness, quantiles), np.quantile(warmth, quantiles)]
    if spatial:
        small = image.resize((32, 32), Image.Resampling.BICUBIC)
        rgb_grid = (np.asarray(small) / 255.0).reshape(4, 8, 4, 8, 3).mean(axis=(1, 3))
        color_contrast = rgb_grid[:, :, :2] - rgb_grid[:, :, 2:]
        saturation = np.asarray(image.resize((32, 32)).convert("HSV"))[:, :, 1] / 255.0
        summary.extend([color_contrast.ravel(), np.quantile(saturation, [.25, .50, .75, .90])])
    if bird_features:
        summary.append(bird_descriptor(image))
    if cnn_features:
        from bird_cnn import extract
        summary.append(extract(image, backbone_path, backbone_sha256))
    return np.concatenate(summary)


def predict(model, vector):
    if not np.isfinite(vector).all():
        raise ValueError('Image features must be finite.')
    if len(vector) != len(model['weights'][0]):
        raise ValueError('Model feature mismatch. Deploy bird_recognize.py, bird_features.py, bird_cnn.py, bird-model.json, and bird-backbone.pt together; use predict_image for integration.')
    logits = np.asarray(model["weights"]) @ vector + model["bias"]
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    order = np.argsort(scores)[::-1]
    first, second = order[:2]
    best = model["labels"][first]
    accepted = scores[first] >= model.get('threshold', .65) and scores[first] - scores[second] >= model.get('margin', .20)
    return {
        "prediction": best if accepted else "Unknown",
        "closest_label": best,
        "scores": dict(zip(model["labels"], scores.tolist())),
    }


def predict_image(model, path, box=None, *, bird_only=False):
    vector = features(path, box, spatial=model.get('spatial_features', False),
                      bird_features=model.get('bird_features', False),
                      cnn_features=model.get('bird_cnn_features', False),
                      backbone_path=model.get('_backbone_path', Path(__file__).resolve().parent / 'bird-backbone.pt'),
                      backbone_sha256=model.get('backbone_sha256'))
    result = predict(model, vector)
    default_allowed = [] if model.get('bird_features') else model['labels']
    accepted = result['prediction'] in model.get('allowed_pet_labels', default_allowed)
    result['reason'] = 'recognized_pet' if accepted else ('uncertain' if result['prediction'] == 'Unknown' else 'not_allowed')
    if bird_only and result['prediction'] != 'Milo':
        result['reason'] = 'uncertain' if result['prediction'] == 'Unknown' else 'not_milo'
        result['prediction'] = 'Unknown'
        accepted = False
    result['identity_allows_access'] = bool(accepted)
    result['mode'] = 'milo_only' if bird_only else 'all_pets'
    result['model_version'] = model.get('model_version', 'legacy')
    result['color_fractions'] = describe_colors(load_crop(path, box))
    return result


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Tightly cropped head photo, or use --box.")
    parser.add_argument("--box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument('--bird-only', action='store_true', help='Only an accepted Milo identity is eligible for access.')
    args = parser.parse_args()
    model_path = args.model or root / ('bird-model.json' if args.bird_only else 'model.json')
    model = json.loads(model_path.read_text(encoding="utf-8"))
    model['_backbone_path'] = model_path.resolve().parent / 'bird-backbone.pt'
    if args.bird_only and not model.get('bird_features'):
        raise ValueError('--bird-only requires the bird-specific model; omit --model or use bird-model.json.')
    print(json.dumps(predict_image(model, args.image, args.box, bird_only=args.bird_only), indent=2))


if __name__ == "__main__":
    main()
