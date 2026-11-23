"""Train pet identity and always-denied wildlife classes on frozen CNN features."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from access_policy import classify_scores
from recognize import load_image


def new_head(x, y):
    return LogisticRegression(C=1, max_iter=2000, class_weight='balanced').fit(x, y)


def metadata_for(labels, pets, wildlife):
    return dict(labels=list(labels), allowed_pet_labels=sorted(set(pets)),
                wildlife_labels=sorted(set(wildlife)), model_version='v2-wildlife',
                architecture='MobileNetV3 Small',
                training='Frozen ImageNet CNN with multinomial logistic regression head',
                threshold=.65, margin=.20, input_size=224,
                acceptance_status='development_only; doorway acceptance testing remains')


def main():
    root = Path(__file__).resolve().parent
    torch.manual_seed(42)
    torch.set_num_threads(2)
    pets = json.loads((root / 'dataset.json').read_text())
    manifest = json.loads((root / 'wildlife_dataset.json').read_text())
    wildlife_train = [r for r in manifest['rows'] if r['split'] == 'train']
    wildlife_test = [r for r in manifest['rows'] if r['split'] == 'test']
    assert not ({r['location'] for r in wildlife_train} & {r['location'] for r in wildlife_test})
    assert not ({r['scene'] for r in wildlife_train} & {r['scene'] for r in wildlife_test})
    allowed = {r['pet'] for r in pets}
    blocked = {r['pet'] for r in manifest['rows']}
    assert not (allowed & blocked)
    rows = pets + wildlife_train + wildlife_test
    backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    backbone.classifier = torch.nn.Identity()
    backbone.eval()
    vectors = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            tensor = load_image(root / row['photo'], row['box']).unsqueeze(0)
            vectors.append(backbone(tensor)[0].numpy().copy())
            if (i + 1) % 100 == 0:
                print(f'Extracted {i + 1}/{len(rows)} features', flush=True)
    x = np.stack(vectors)
    y = np.array([r['pet'] for r in rows])
    pet_count = len(pets)
    train_count = pet_count + len(wildlife_train)
    wildlife_indices = np.arange(pet_count, train_count)
    groups = np.array([r['scene'] for r in pets])
    results = []
    for train, test in LeaveOneGroupOut().split(x[:pet_count], y[:pet_count], groups):
        indices = np.concatenate([train, wildlife_indices])
        head = new_head(x[indices], y[indices])
        metadata = metadata_for(head.classes_, allowed, blocked)
        for i, scores in zip(test, head.predict_proba(x[test])):
            result = classify_scores(scores.tolist(), metadata)
            results.append(dict(**pets[i], **result))
    head = new_head(x[:train_count], y[:train_count])
    metadata = metadata_for(head.classes_, allowed, blocked)
    test_results = []
    for row, scores in zip(wildlife_test, head.predict_proba(x[train_count:])):
        test_results.append(dict(**row, **classify_scores(scores.tolist(), metadata)))
    by_species = {}
    for species in sorted(blocked):
        subset = [r for r in test_results if r['pet'] == species]
        by_species[species] = dict(observations=len(subset),
            correctly_named=sum(r['prediction'] == species for r in subset),
            denied=sum(not r['identity_allows_access'] for r in subset),
            false_pet_accepts=sum(r['identity_allows_access'] for r in subset))
    report = dict(model_version=metadata['model_version'], photos=pet_count,
        scenes=len(set(groups)), training_wildlife=len(wildlife_train),
        method='Pet leave-one-scene-out with wildlife training set in each fold; wildlife evaluation on separate camera locations.',
        closest_correct=sum(r['closest_label'] == r['pet'] for r in results),
        accepted_correct=sum(r['prediction'] == r['pet'] for r in results),
        accepted_wrong=sum(r['identity_allows_access'] and r['prediction'] != r['pet'] for r in results),
        unknown=sum(r['prediction'] == 'Unknown' for r in results),
        pets_by_label={pet: dict(observations=sum(r['pet'] == pet for r in results),
            accepted_correct=sum(r['pet'] == pet and r['prediction'] == pet for r in results)) for pet in sorted(allowed)},
        wildlife_test=dict(observations=len(test_results), by_species=by_species,
            false_pet_accepts=sum(r['identity_allows_access'] for r in test_results)),
        limitations='Development crops, limited species and camera coverage; not doorway or end-to-end acceptance. Thresholds unchanged from previous model.',
        results=results, wildlife_results=test_results)
    layer = torch.nn.Linear(x.shape[1], len(head.classes_))
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(head.coef_, dtype=torch.float32))
        layer.bias.copy_(torch.tensor(head.intercept_, dtype=torch.float32))
    model = torch.nn.Sequential(backbone, layer).eval()
    exported = torch.jit.trace(model, torch.zeros(1, 3, 224, 224))
    temporary = root / 'work/petpass-cnn.pt'
    temporary.parent.mkdir(exist_ok=True)
    exported.save(str(temporary))
    reloaded = torch.jit.load(str(temporary)).eval()
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch = torch.stack([load_image(root / r['photo'], r['box']) for r in rows[start:start+16]])
            actual = reloaded(batch).softmax(1).numpy()
            expected = head.predict_proba(x[start:start+16])
            assert np.allclose(expected, actual, atol=1e-4), 'Saved export verification failed'
    metadata['model_sha256'] = hashlib.sha256(temporary.read_bytes()).hexdigest()
    report['model_sha256'] = metadata['model_sha256']
    (root / 'petpass-cnn.pt').write_bytes(temporary.read_bytes())
    (root / 'model.json').write_text(json.dumps(metadata, indent=2) + '\n')
    (root / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['results', 'wildlife_results']}, indent=2))


if __name__ == '__main__':
    main()
