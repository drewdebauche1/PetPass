"""Identity eligibility only; hardware and owner permissions must also allow access."""
import math


def classify_scores(scores, metadata):
    labels = metadata['labels']
    if len(labels) < 2 or len(labels) != len(scores):
        raise ValueError('Expected matching labels and at least two scores.')
    if len(set(labels)) != len(labels):
        raise ValueError('Labels must be unique.')
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
        raise ValueError('Scores must be finite probabilities.')
    threshold = metadata['threshold']
    margin = metadata['margin']
    if not 0 <= threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError('Invalid acceptance thresholds.')
    allowed = set(metadata.get('allowed_pet_labels', []))
    wildlife = set(metadata.get('wildlife_labels', []))
    if allowed & wildlife or not (allowed | wildlife).issubset(labels):
        raise ValueError('Invalid access label configuration.')
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    best, second = order[:2]
    label = labels[best]
    if label == 'Squirrel':
        threshold = max(threshold, 0.90)
    accepted = scores[best] >= threshold and scores[best] - scores[second] >= margin
    eligible = accepted and label in allowed
    reason = ('wildlife' if label in wildlife else 'unregistered') if accepted else 'uncertain'
    if eligible:
        reason = 'recognized_pet'
    return dict(prediction=label if accepted else 'Unknown', closest_label=label,
                animal_type='wildlife' if accepted and label in wildlife else
                ('registered_pet' if eligible else 'unknown'),
                identity_allows_access=bool(eligible), reason=reason,
                scores=dict(zip(labels, scores)))
