"""Recognize a manually cropped pet head with the saved CNN."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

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
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    metadata = json.loads((root/'model.json').read_text())
    torch.set_num_threads(2)
    model = torch.jit.load(str(root/'petpass-cnn.pt'), map_location='cpu').eval()
    with torch.inference_mode():
        scores = model(load_image(args.image, args.box).unsqueeze(0)).softmax(1)[0]
    values, indices = scores.topk(2)
    label = metadata['labels'][indices[0].item()]
    accepted = values[0] >= .65 and values[0]-values[1] >= .20
    print(json.dumps(dict(prediction=label if accepted else 'Unknown', closest_label=label,
                         scores=dict(zip(metadata['labels'], scores.tolist()))), indent=2))


if __name__ == '__main__':
    main()
