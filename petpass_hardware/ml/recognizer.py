"""
Wraps Drew's pet-recognition model for use on live camera frames.
Needs access_policy.py, model.json, and petpass-cnn.pt in the same folder
(all three come from the PetPass ML repo).
"""
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from access_policy import classify_scores

_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


class PetRecognizer:
    def __init__(self, model_dir="."):
        model_dir = Path(model_dir)
        self.metadata = json.loads((model_dir / "model.json").read_text())
        model_path = model_dir / "petpass-cnn.pt"
        actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        expected_hash = self.metadata.get("model_sha256")
        if expected_hash and actual_hash != expected_hash:
            raise ValueError(
                "petpass-cnn.pt does not match model.json's recorded checksum - "
                "make sure both files came from the same export from Drew."
            )
        torch.set_num_threads(2)
        self.model = torch.jit.load(str(model_path), map_location="cpu").eval()

    def recognize_frame(self, frame_bgr, box=None):
        """
        frame_bgr: a BGR numpy array, the same format OpenCV's
                   cv2.VideoCapture.read() returns.
        box: optional (x1, y1, x2, y2) normalized crop fractions. None
             classifies the whole frame, since there's no automatic pet
             detector yet.
        """
        rgb = frame_bgr[:, :, ::-1]  # BGR -> RGB
        image = Image.fromarray(rgb)
        if box is not None:
            x1, y1, x2, y2 = box
            width, height = image.size
            image = image.crop((
                round(x1 * width), round(y1 * height),
                round(x2 * width), round(y2 * height),
            ))
        tensor = _TRANSFORM(image).unsqueeze(0)
        with torch.inference_mode():
            scores = self.model(tensor).softmax(1)[0]
        return classify_scores(scores.tolist(), self.metadata)
