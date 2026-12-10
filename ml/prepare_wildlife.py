"""Download a deterministic, camera-separated subset of Caltech Camera Traps."""
import hashlib
import json
import random
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ANNOTATIONS = 'https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json'
IMAGES = 'https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/'
SPECIES = ['squirrel', 'rabbit', 'raccoon', 'skunk', 'opossum']


def download(url, destination):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
            destination.write_bytes(content)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def main():
    cache = ROOT / 'work/cct_boxes.json'
    download(ANNOTATIONS, cache)
    data = json.loads(cache.read_text())
    categories = {c['id']: c['name'] for c in data['categories']}
    images = {i['id']: i for i in data['images']}
    counts = Counter(a['image_id'] for a in data['annotations'])
    groups = defaultdict(lambda: defaultdict(list))
    seen_sequences = set()
    annotations = sorted(data['annotations'], key=lambda a: str(a['id']))
    for annotation in annotations:
        species = categories[annotation['category_id']]
        image = images[annotation['image_id']]
        if species not in SPECIES or not annotation.get('bbox') or counts[image['id']] != 1:
            continue
        sequence = image['seq_id']
        if sequence in seen_sequences:
            continue
        seen_sequences.add(sequence)
        location = str(image['location'])
        # Same camera always goes into the same partition, across all species.
        split = 'test' if int(hashlib.sha256(location.encode()).hexdigest(), 16) % 4 == 0 else 'train'
        x, y, w, h = annotation['bbox']
        width, height = image['width'], image['height']
        box = [max(0, x / width), max(0, y / height),
               min(1, (x + w) / width), min(1, (y + h) / height)]
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        groups[(species, split)][location].append(dict(
            pet=species.title(), kind='wildlife', split=split,
            photo='data/wildlife/' + image['file_name'], box=box,
            scene='cct_' + sequence, location=location,
            source_url=IMAGES + image['file_name'],
            rights_holder=image.get('rights_holder', 'Caltech Camera Traps'),
        ))
    rows = []
    rng = random.Random(42)
    for species in SPECIES:
        for split, target in [('train', 80), ('test', 40)]:
            buckets = groups[(species, split)]
            for bucket in buckets.values():
                rng.shuffle(bucket)
            selected = []
            # Round-robin across locations avoids one camera dominating a class.
            while len(selected) < target and any(buckets.values()):
                for location in sorted(buckets):
                    if buckets[location] and len(selected) < target:
                        selected.append(buckets[location].pop())
            if len(selected) != target:
                raise ValueError(f'Insufficient {species} {split} examples: {len(selected)}')
            rows.extend(selected)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda r: download(r['source_url'], ROOT / r['photo']), rows))
    # Verify readable images before publishing the manifest.
    from PIL import Image
    for row in rows:
        with Image.open(ROOT / row['photo']) as image:
            image.verify()
    (ROOT / 'wildlife_dataset.json').write_text(json.dumps(dict(
        source='Caltech Camera Traps', source_page='https://lila.science/datasets/caltech-camera-traps',
        source_info=data['info'],
        modification_notice='PetPass subset with normalized boxes, species names, and train/test assignments; original annotation files were not modified.',
        annotation_url=ANNOTATIONS, annotation_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        license='Community Data License Agreement - Permissive 1.0',
        license_url='https://cdla.dev/permissive-1-0/',
        split_method='SHA256(camera location) modulo 4; zero is test. One frame per sequence.',
        seed=42, rows=rows), indent=2) + '\n')
    print(dict(Counter((r['pet'], r['split']) for r in rows)), flush=True)


if __name__ == '__main__':
    main()
