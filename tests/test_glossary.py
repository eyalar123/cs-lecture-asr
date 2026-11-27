import tempfile
import unittest
from pathlib import Path

from lecture_asr.glossary import Glossary
from lecture_asr.metrics import term_recall, word_errors

ROOT = Path(__file__).resolve().parent.parent
GLOSSARY = ROOT / "data" / "glossary" / "cs_terms.csv"


class GlossaryTest(unittest.TestCase):
    def setUp(self):
        self.g = Glossary.from_csv(GLOSSARY)

    def test_loads_terms(self):
        self.assertIn("hash table", self.g.terms)

    def test_exact_multiword_variant(self):
        self.assertEqual(self.g.correct("נדבר על האש טייבל"), "נדבר על hash table")

    def test_hebrew_prefix_is_kept(self):
        self.assertEqual(self.g.correct("על הסטאק"), "על ה stack")

    def test_fuzzy_variant(self):
        # one letter off from "פוינטר"
        self.assertEqual(self.g.correct("פוינטרר"), "pointer")

    def test_unrelated_words_unchanged(self):
        self.assertEqual(self.g.correct("היום נדבר על מבחן"), "היום נדבר על מבחן")

    def test_prompt_is_bounded(self):
        p = self.g.prompt(max_chars=60)
        self.assertLessEqual(len(p), 61)
        self.assertIn("hash table", p)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            Glossary.from_csv(ROOT / "nope.csv")

    def test_missing_term_column(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.csv"
            bad.write_text("word\nstack\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                Glossary.from_csv(bad)

    def test_correction_improves_sample(self):
        """End-to-end on the bundled sample: post-correction must lower WER
        and raise term recall (acceptance check for R4 on toy data)."""
        ref = (ROOT / "data/samples/ref_sample.txt").read_text(encoding="utf-8")
        hyp = (ROOT / "data/samples/hyp_sample.txt").read_text(encoding="utf-8")
        fixed = self.g.correct(hyp)
        self.assertLess(word_errors(ref, fixed).wer, word_errors(ref, hyp).wer)
        self.assertGreater(term_recall(ref, fixed, self.g.terms)["recall"],
                           term_recall(ref, hyp, self.g.terms)["recall"])


if __name__ == "__main__":
    unittest.main()
