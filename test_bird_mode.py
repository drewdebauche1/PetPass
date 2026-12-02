import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from bird_recognize import features, predict_image, predict


class BirdModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.image = Path(self.temp.name) / 'green.png'
        Image.new('RGB', (120, 120), (60, 150, 30)).save(self.image)

    def model(self, best, allowlist=('Milo',)):
        return dict(labels=['Milo', 'Emma', 'Squirrel'], weights=np.zeros((3, 97)).tolist(),
                    bias=[10 if name == best else 0 for name in ['Milo', 'Emma', 'Squirrel']],
                    spatial_features=True, bird_features=True, allowed_pet_labels=list(allowlist))

    def test_old_feature_interface_retained(self):
        self.assertEqual(len(features(self.image, spatial=True)), 42)
        self.assertEqual(len(features(self.image, spatial=True, bird_features=True)), 97)

    def test_confident_dog_is_denied_in_bird_mode(self):
        result = predict_image(self.model('Emma'), self.image, bird_only=True)
        self.assertEqual(result['prediction'], 'Unknown')
        self.assertFalse(result['identity_allows_access'])

    def test_confident_wildlife_is_denied_in_bird_mode(self):
        result = predict_image(self.model('Squirrel'), self.image, bird_only=True)
        self.assertFalse(result['identity_allows_access'])

    def test_milo_requires_allowlist(self):
        self.assertFalse(predict_image(self.model('Milo', ()), self.image, bird_only=True)['identity_allows_access'])

    def test_missing_allowlist_fails_closed_for_new_model(self):
        model = self.model('Milo')
        del model['allowed_pet_labels']
        self.assertFalse(predict_image(model, self.image, bird_only=True)['identity_allows_access'])

    def test_matching_milo_can_be_eligible(self):
        self.assertTrue(predict_image(self.model('Milo'), self.image, bird_only=True)['identity_allows_access'])

    def test_wrong_feature_version_is_rejected(self):
        with self.assertRaises(ValueError):
            predict(self.model('Milo'), np.zeros(42))

    def test_invalid_features_are_rejected(self):
        with self.assertRaises(ValueError):
            predict(self.model('Milo'), np.full(97, float('nan')))

    def test_live_pil_frame_matches_file_input(self):
        model = self.model('Milo')
        from_file = predict_image(model, self.image, bird_only=True)
        with Image.open(self.image) as frame:
            from_frame = predict_image(model, frame, bird_only=True)
        self.assertEqual(from_frame, from_file)


if __name__ == '__main__':
    unittest.main()
