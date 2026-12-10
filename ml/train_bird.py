"""Train a separate Milo-only color/pattern classifier, preserving all-pet weights."""
import json
import hashlib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from bird_recognize import features, predict

BACKBONE_SHA = None


def fit(x, y, groups):
    # CNN features already have a useful learned scale; do not whiten them.
    # Give each pet equal total weight and each session equal weight within a pet.
    # Seven correlated video snippets must not count as seven independent sessions.
    groups = np.asarray(groups)
    sample_weights = np.empty(len(y))
    for label in np.unique(y):
        sessions = np.unique(groups[y == label])
        for session in sessions:
            mask = (y == label) & (groups == session)
            sample_weights[mask] = len(y) / (len(np.unique(y)) * len(sessions) * mask.sum())
    classifier = LogisticRegression(C=1, max_iter=2000)
    classifier.fit(x, y, sample_weight=sample_weights)
    weights = classifier.coef_
    bias = classifier.intercept_
    return {"labels": classifier.classes_.tolist(), "weights": weights.tolist(),
            "bias": bias.tolist(), "spatial_features": True,
            "bird_features": True, "threshold": .65, "margin": .20,
            "bird_cnn_features": True, "backbone_sha256": BACKBONE_SHA,
            "allowed_pet_labels": ['Milo'],
            "wildlife_labels": ['Opossum', 'Rabbit', 'Raccoon', 'Skunk', 'Squirrel'],
            "feature_count": len(weights[0]),
            "model_version": "v3-milo-cnn-color-2026-12-02",
            "training_weighting": "Equal pet weight, equal session weight within each pet"}


def main():
    global BACKBONE_SHA
    root = Path(__file__).resolve().parent
    import torch
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    torch.manual_seed(42)
    torch.set_num_threads(2)
    backbone_path = root / 'bird-backbone.pt'
    if not backbone_path.exists():
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        backbone.classifier = torch.nn.Identity()
        backbone.eval()
        torch.jit.trace(backbone, torch.zeros(1, 3, 224, 224)).save(str(backbone_path))
    BACKBONE_SHA = hashlib.sha256(backbone_path.read_bytes()).hexdigest()
    rows = json.loads((root / "bird-dataset.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / 'wildlife_dataset.json').read_text())
    wildlife = [r for r in manifest['rows'] if r['split'] == 'train']
    test_locations = {r['location'] for r in manifest['rows'] if r['split'] == 'test'}
    assert not ({r['location'] for r in wildlife} & test_locations)
    all_rows = rows + wildlife
    vectors = []
    for i, r in enumerate(all_rows):
        vectors.append(features(root / r['photo'], r['box'], spatial=True,
            bird_features=True, cnn_features=True, backbone_path=backbone_path,
            backbone_sha256=BACKBONE_SHA))
        if (i + 1) % 100 == 0:
            print(f'Extracted {i + 1}/{len(all_rows)} features', flush=True)
    x = np.stack(vectors)
    y = np.array([r["pet"] for r in all_rows])
    groups = np.array([r["scene"] for r in all_rows])
    held_out = []
    for train, test in LeaveOneGroupOut().split(x[:len(rows)], y[:len(rows)], groups[:len(rows)]):
        indices = np.concatenate([train, np.arange(len(rows), len(all_rows))])
        model = fit(x[indices], y[indices], groups[indices])
        for i in test:
            result = predict(model, x[i])
            result['raw_prediction'] = result['prediction']
            result['prediction'] = 'Milo' if result['prediction'] == 'Milo' else 'Unknown'
            result['identity_allows_access'] = result['prediction'] == 'Milo'
            held_out.append({**rows[i], **result})
    report = {
        "method": "Leave one whole capture session out at a time; all IMG_7083 frames in one session. Equal session weight within each pet.",
        "photos": len(rows),
        "groups": len(set(groups[:len(rows)])),
        "wildlife_training_observations": len(wildlife),
        "closest_label_correct": sum(r["closest_label"] == r["pet"] for r in held_out),
        "accepted_correct": sum(r["prediction"] == r["pet"] for r in held_out),
        "accepted_incorrect": sum(r["prediction"] not in (r["pet"], "Unknown") for r in held_out),
        "rejected": sum(r["prediction"] == "Unknown" for r in held_out),
        "bird_mode": {
            "milo_observations": sum(r['pet'] == 'Milo' for r in held_out),
            "milo_accepted": sum(r['pet'] == 'Milo' and r['identity_allows_access'] for r in held_out),
            "other_pet_observations": sum(r['pet'] != 'Milo' for r in held_out),
            "other_pets_falsely_accepted_as_milo": sum(r['pet'] != 'Milo' and r['identity_allows_access'] for r in held_out),
            "video_observations": sum(r['scene'] == 'milo_IMG_7083' for r in held_out),
            "video_accepted_with_whole_clip_withheld": sum(r['scene'] == 'milo_IMG_7083' and r['identity_allows_access'] for r in held_out),
        },
        "by_pet": {label: {
            "observations": sum(r['pet'] == label for r in held_out),
            "accepted_correct": sum(r['pet'] == label and r['prediction'] == label for r in held_out),
        } for label in sorted(set(y))},
        "limitations": "Development cross-validation and wildlife challenge results informed model development; neither is a final acceptance set. Same-video frames are one session. No unfamiliar-bird acceptance test. Non-Milo labels are deliberately denied in bird mode.",
        "held_out": held_out,
    }
    for name, obj in [("bird-evaluation.json", report), ("bird-model.json", fit(x, y, groups))]:
        (root / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in report.items() if key != "held_out"})


if __name__ == "__main__":
    main()
