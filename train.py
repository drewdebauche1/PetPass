"""Train a pet identity head on frozen pretrained MobileNetV3 Small features."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from recognize import load_image


def main():
    root = Path(__file__).resolve().parent
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rows = json.loads((root/'dataset.json').read_text())
    backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    backbone.classifier = torch.nn.Identity()
    backbone.eval()
    vectors = []
    with torch.inference_mode():
        for row in rows:
            tensor = load_image(root/row['photo'], row['box']).unsqueeze(0)
            vectors.append(backbone(tensor)[0].numpy().copy())
    x = np.stack(vectors)
    y = np.array([r['pet'] for r in rows])
    groups = np.array([r['scene'] for r in rows])
    results = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        head = LogisticRegression(C=1, max_iter=2000, class_weight='balanced').fit(x[train], y[train])
        for i, scores in zip(test, head.predict_proba(x[test])):
            order = np.argsort(scores)[::-1]
            label = head.classes_[order[0]]
            accepted = scores[order[0]] >= .65 and scores[order[0]]-scores[order[1]] >= .20
            results.append({**rows[i], 'closest_label': label,
                            'prediction': label if accepted else 'Unknown',
                            'scores': dict(zip(head.classes_, scores.tolist()))})
    report = dict(photos=len(rows), scenes=len(set(groups)),
                  method='Leave one manually grouped scene out. Frozen CNN, trained identity head.',
                  closest_correct=sum(r['closest_label']==r['pet'] for r in results),
                  accepted_correct=sum(r['prediction']==r['pet'] for r in results),
                  accepted_wrong=sum(r['prediction'] not in [r['pet'],'Unknown'] for r in results),
                  unknown=sum(r['prediction']=='Unknown' for r in results), results=results)
    (root/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    head = LogisticRegression(C=1, max_iter=2000, class_weight='balanced').fit(x,y)
    layer = torch.nn.Linear(x.shape[1], len(head.classes_))
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(head.coef_,dtype=torch.float32))
        layer.bias.copy_(torch.tensor(head.intercept_,dtype=torch.float32))
    model = torch.nn.Sequential(backbone, layer).eval()
    exported = torch.jit.trace(model, torch.zeros(1,3,224,224))
    exported.save(str(root/'petpass-cnn.pt'))
    with torch.inference_mode():
        expected = head.predict_proba(x)
        actual = model(torch.stack([load_image(root/r['photo'],r['box']) for r in rows])).softmax(1).numpy()
    assert np.allclose(expected,actual,atol=1e-4), 'Export verification failed'
    (root/'model.json').write_text(json.dumps(dict(labels=head.classes_.tolist(),
        architecture='MobileNetV3 Small', training='Frozen ImageNet CNN with custom trained identity head',
        threshold=.65, margin=.20, input_size=224),indent=2)+'\n')
    print({k:v for k,v in report.items() if k!='results'})


if __name__ == '__main__':
    main()
