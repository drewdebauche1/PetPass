import unittest
from access_policy import classify_scores


class AccessPolicyTests(unittest.TestCase):
    def setUp(self):
        self.metadata = dict(labels=['Benny', 'Rabbit', 'Squirrel'],
                             allowed_pet_labels=['Benny'], wildlife_labels=['Rabbit', 'Squirrel'],
                             threshold=.65, margin=.20)

    def test_confident_wildlife_is_always_denied(self):
        for scores in ([.001, .998, .001], [.001, .001, .998]):
            result = classify_scores(scores, self.metadata)
            self.assertFalse(result['identity_allows_access'])
            self.assertEqual(result['reason'], 'wildlife')

    def test_uncertain_pet_is_denied(self):
        self.assertFalse(classify_scores([.6, .3, .1], self.metadata)['identity_allows_access'])

    def test_small_margin_is_denied(self):
        metadata = dict(self.metadata, threshold=.4)
        self.assertFalse(classify_scores([.5, .45, .05], metadata)['identity_allows_access'])

    def test_confident_allowed_pet_is_eligible(self):
        self.assertTrue(classify_scores([.9, .05, .05], self.metadata)['identity_allows_access'])

    def test_missing_allowlist_fails_closed(self):
        del self.metadata['allowed_pet_labels']
        self.assertFalse(classify_scores([.9, .05, .05], self.metadata)['identity_allows_access'])

    def test_conflicting_configuration_is_rejected(self):
        self.metadata['allowed_pet_labels'].append('Rabbit')
        with self.assertRaises(ValueError):
            classify_scores([.01, .98, .01], self.metadata)

    def test_invalid_score_is_rejected(self):
        with self.assertRaises(ValueError):
            classify_scores([float('nan'), .5, .5], self.metadata)


if __name__ == '__main__':
    unittest.main()
