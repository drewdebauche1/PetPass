"""Check the saved bird model against local wildlife challenge images."""
import json
from pathlib import Path

from bird_recognize import predict_image


def main():
    root = Path(__file__).resolve().parent
    model = json.loads((root / 'bird-model.json').read_text())
    manifest = json.loads((root / 'wildlife_dataset.json').read_text())
    train_locations = {r['location'] for r in manifest['rows'] if r['split'] == 'train'}
    rows = [r for r in manifest['rows'] if r['split'] == 'test']
    assert not train_locations & {r['location'] for r in rows}
    results = []
    for r in rows:
        result = predict_image(model, root / r['photo'], r['box'], bird_only=True)
        results.append(dict(species=r['pet'], photo=r['photo'], **result))
    species = sorted({r['species'] for r in results})
    pets = json.loads((root / 'bird-dataset.json').read_text())
    replay = [dict(photo=r['photo'], **predict_image(model, root / r['photo'], r['box'], bird_only=True))
              for r in pets if r['scene'] == 'milo_IMG_7083']
    report = dict(model_version=model['model_version'],
        observations=len(results), false_milo_accepts=sum(r['identity_allows_access'] for r in results),
        by_species={s: dict(observations=sum(r['species'] == s for r in results),
            false_milo_accepts=sum(r['species'] == s and r['identity_allows_access'] for r in results)) for s in species},
        video_replay=dict(observations=len(replay), accepted=sum(r['identity_allows_access'] for r in replay),
                          note='Same-session training replay, not independent validation', results=replay),
        limitations='The wildlife challenge set informed development, so a fresh acceptance set is still required. No unfamiliar birds tested.',
        results=results)
    (root / 'bird-challenge-results.json').write_text(json.dumps(report, indent=2) + '\n')
    print({k: v for k, v in report.items() if k not in ['results', 'video_replay']})
    print('Video replay:', report['video_replay']['accepted'], '/', len(replay))


if __name__ == '__main__':
    main()
