"""Recognize a manually cropped pet head with the saved CNN."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from access_policy import classify_scores

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def load_image(path, box=None):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    if box is not None:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError('Box coordinates must be ordered fractions between 0 and 1.')
        width, height = image.size
        image = image.crop((round(x1*width), round(y1*height), round(x2*width), round(y2*height)))
    return TRANSFORM(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--box', nargs=4, type=float)
    parser.add_argument('--bird-only', action='store_true',
                        help='Use the separate Milo-only CNN plus color model.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.bird_only:
        from bird_recognize import predict_image
        metadata = json.loads((root / 'bird-model.json').read_text())
        print(json.dumps(predict_image(metadata, args.image, args.box, bird_only=True), indent=2))
        return
    metadata = json.loads((root/'model.json').read_text())
    model_path = root / 'petpass-cnn.pt'
    if metadata.get('model_sha256') != hashlib.sha256(model_path.read_bytes()).hexdigest():
        raise ValueError('Model and metadata do not match; deploy them together.')
    torch.set_num_threads(2)
    model = torch.jit.load(str(model_path), map_location='cpu').eval()
    with torch.inference_mode():
        scores = model(load_image(args.image, args.box).unsqueeze(0)).softmax(1)[0]
    print(json.dumps(classify_scores(scores.tolist(), metadata), indent=2))


if __name__ == '__main__':
    main()
