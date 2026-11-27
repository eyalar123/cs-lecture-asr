import unittest

from lecture_asr.metrics import term_recall, word_errors


class WerTest(unittest.TestCase):
    def test_identical_is_zero(self):
        self.assertEqual(word_errors("אחת שתיים שלוש", "אחת שתיים שלוש").wer, 0.0)

    def test_counts_sub_del_ins(self):
        # ref: a b c d ; hyp: a x c d e -> 1 substitution, 1 insertion
        r = word_errors("a b c d", "a x c d e")
        self.assertEqual((r.substitutions, r.deletions, r.insertions), (1, 0, 1))
        self.assertAlmostEqual(r.wer, 2 / 4)

    def test_deletion(self):
        r = word_errors("a b c", "a c")
        self.assertEqual(r.deletions, 1)

    def test_formatting_is_not_an_error(self):
        self.assertEqual(word_errors("Hash table.", "hash, TABLE").wer, 0.0)

    def test_empty_reference_raises(self):
        with self.assertRaises(ValueError):
            _ = word_errors("", "something").wer


class TermRecallTest(unittest.TestCase):
    def test_multiword_term(self):
        r = term_recall("נדבר על hash table ועל stack", "נדבר על hash table ועל סטאק",
                        ["hash table", "stack"])
        self.assertEqual((r["found"], r["total"]), (1, 2))
        self.assertAlmostEqual(r["recall"], 0.5)

    def test_extra_hypothesis_occurrences_are_capped(self):
        r = term_recall("stack", "stack stack stack", ["stack"])
        self.assertEqual(r["recall"], 1.0)

    def test_no_terms_in_reference(self):
        self.assertIsNone(term_recall("שלום", "שלום", ["stack"])["recall"])


if __name__ == "__main__":
    unittest.main()
