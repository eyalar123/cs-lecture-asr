import unittest

from lecture_asr.normalize import normalize, tokens


class NormalizeTest(unittest.TestCase):
    def test_removes_niqqud(self):
        self.assertEqual(normalize("שָׁלוֹם"), "שלום")

    def test_lowercases_and_strips_punctuation(self):
        self.assertEqual(normalize("Hash-Table, STACK!"), "hash table stack")

    def test_splits_hebrew_prefix_glued_to_latin(self):
        self.assertEqual(normalize("הstack"), "ה stack")

    def test_empty(self):
        self.assertEqual(tokens("  ...  "), [])


if __name__ == "__main__":
    unittest.main()
