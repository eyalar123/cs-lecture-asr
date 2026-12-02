import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from lecture_asr.cli import main
from lecture_asr.metrics import confusion_matrix, per_class_scores
from lecture_asr.terms import CLASSES, Lexicon, parse_annotated

ROOT = Path(__file__).resolve().parent.parent
LEXICON = ROOT / "data" / "lexicon" / "ml_terms.csv"
ANNOTATED = ROOT / "data" / "samples" / "terms_annotated.txt"


class LexiconTest(unittest.TestCase):
    def setUp(self):
        self.lex = Lexicon.from_csv(LEXICON)

    def _ids(self, text):
        _, mentions = self.lex.detect(text)
        return [(m.cls, m.sense.id) for m in mentions]

    def test_hebrew_term_gets_english_gloss(self):
        self.assertEqual(self.lex.render("נחשב את מטריצת הבלבול"),
                         "נחשב את מטריצת הבלבול (confusion matrix)")

    def test_english_term_unchanged(self):
        self.assertEqual(self.lex.render("we use gradient descent"), "we use gradient descent")

    def test_loanword_with_prefix(self):
        self.assertEqual(self._ids("נכפיל בוקטור"), [("LOAN", "vector")])

    def test_ambiguous_term_resolved_by_context(self):
        self.assertEqual(self._ids("הדיוק על סט הבדיקה"), [("HE", "accuracy")])
        self.assertEqual(self._ids("הדיוק נמוך כי יש חיובי שגוי"), [("HE", "precision")])

    def test_ambiguous_without_cues_is_flagged(self):
        _, mentions = self.lex.detect("הדיוק טוב")
        self.assertTrue(mentions[0].ambiguous)

    def test_homophone_needs_context(self):
        self.assertEqual(self._ids("דיברו על טיל שנורה"), [])
        self.assertEqual(self._ids("ברשימה מקושרת נוסיף לטיל"), [("LOAN", "tail")])

    def test_missing_columns(self):
        bad = ROOT / "tests" / "_bad_lexicon.csv"
        bad.write_text("term\nx\n", encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                Lexicon.from_csv(bad)
        finally:
            bad.unlink()


class AnnotationTest(unittest.TestCase):
    def test_glued_prefix_matches_system_tokens(self):
        words, labels, ids = parse_annotated("ה[דיוק|HE|accuracy] טוב")
        self.assertEqual(words, ["הדיוק", "טוב"])
        self.assertEqual(labels, ["HE", "O"])
        self.assertEqual(ids, ["accuracy", None])

    def test_bad_class_rejected(self):
        with self.assertRaises(ValueError):
            parse_annotated("[x|XX|y]")

    def test_sample_file_is_fully_correct(self):
        lex = Lexicon.from_csv(LEXICON)
        for line in ANNOTATED.read_text(encoding="utf-8").splitlines():
            gw, gl, gi = parse_annotated(line)
            self.assertEqual(lex.labels(" ".join(gw)), (gw, gl, gi), line)


class ConfusionMatrixTest(unittest.TestCase):
    def test_counts_and_scores(self):
        gold = ["HE", "HE", "O", "EN"]
        pred = ["HE", "O", "O", "EN"]
        m = confusion_matrix(gold, pred, CLASSES)
        self.assertEqual(m["HE"]["O"], 1)
        s = per_class_scores(m)
        self.assertEqual(s["HE"]["precision"], 1.0)
        self.assertEqual(s["HE"]["recall"], 0.5)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            confusion_matrix(["O"], [], CLASSES)

    def test_cli_evaluate_terms(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["evaluate-terms", str(ANNOTATED), "--lexicon", str(LEXICON)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue())["linking_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
