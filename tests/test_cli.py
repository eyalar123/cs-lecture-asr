import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from lecture_asr.cli import EXIT_USER_ERROR, main

ROOT = Path(__file__).resolve().parent.parent
REF = str(ROOT / "data/samples/ref_sample.txt")
HYP = str(ROOT / "data/samples/hyp_sample.txt")
GLOSSARY = str(ROOT / "data/glossary/cs_terms.csv")


class CliTest(unittest.TestCase):
    def test_evaluate_prints_json(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["evaluate", REF, HYP, "--glossary", GLOSSARY])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertIn("wer", report)
        self.assertIn("term_recall", report)

    def test_missing_file_is_controlled_error(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["evaluate", "missing.txt", HYP])
        self.assertEqual(code, EXIT_USER_ERROR)
        self.assertIn("File not found", err.getvalue())

    def test_transcribe_missing_audio(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = main(["transcribe", "missing.wav"])
        self.assertEqual(code, EXIT_USER_ERROR)
        self.assertIn("Audio file not found", err.getvalue())


if __name__ == "__main__":
    unittest.main()
