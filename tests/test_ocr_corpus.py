import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.ocr_corpus import promote, validation, write_new


class OcrCorpusTests(unittest.TestCase):
    def test_format_failures_are_quarantined(self):
        self.assertTrue(validation("", "stop")["errors"])
        self.assertTrue(validation("text", "length")["errors"])
        self.assertTrue(validation("<table><tr><td>x", "stop")["errors"])
        self.assertTrue(validation(("Repeated lengthy line with more than forty characters.\n") * 10, "stop")["errors"])
        self.assertFalse(validation("plain text", "stop")["training_eligible"])

    def test_repeated_passage_across_reflowed_columns(self):
        words = [f"artículo{i}" for i in range(64)]
        original = " ".join(words)
        duplicate = "**RESULTANDO**\n" + "\n".join(words).upper()
        self.assertFalse(validation(original, "stop")["review_flags"])
        self.assertFalse(validation("ley " * 127, "stop")["review_flags"])
        check = validation(original + "\nOtra columna.\n" + duplicate, "stop")
        self.assertFalse(check["errors"])
        self.assertIn("repeated 64-word passage; verify against scan", check["review_flags"])

    def test_exclusive_write_preserves_human_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "page.md"
            write_new(path, b"human correction")
            with self.assertRaises(FileExistsError):
                write_new(path, b"model")
            self.assertEqual(path.read_bytes(), b"human correction")

    def test_commit_anchors_and_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            corpus.mkdir()

            def git(*args):
                return subprocess.check_output(["git", "-C", str(corpus), *args], text=True).strip()

            git("init", "-q")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.test")
            (corpus / "README").write_text("initial")
            git("add", "README")
            git("commit", "-qm", "initial")
            (corpus / "README").write_text("uncommitted human work")
            attempt = root / "attempt"
            attempt.mkdir()
            pdf = root / "source.pdf"
            pdf.write_bytes(b"fixture pdf")
            image = attempt / "image.png"
            image.write_bytes(b"fixture image")

            def digest(path):
                return hashlib.sha256(path.read_bytes()).hexdigest()

            config = {"repository": "fixture", "revision": "pin", "prompt": "extract"}
            item = {"id": "testpage", "image": str(image), "image_sha256": digest(image)}
            plan = {"corpus_source": {"edition_id": "05011920-MAT", "year": "1920", "page": 1,
                                      "pdf": str(pdf), "pdf_sha256": digest(pdf)},
                    "inputs": [item], "configs": {"document_markdown": config},
                    "generation": {}, "runtime_settings": {}}
            (attempt / "plan.json").write_text(json.dumps(plan))
            output = attempt / "document_markdown"
            output.mkdir()
            raw = output / "testpage.txt"
            raw.write_bytes(b"original exact bytes\r\n")
            metadata = {**config, "image_sha256": item["image_sha256"], "raw_sha256": digest(raw),
                        "finish_reason": "stop", "generation": {}, "runtime_settings": {}}
            (output / "testpage.json").write_text(json.dumps(metadata))
            commit = promote(attempt, corpus)
            anchor = json.loads((corpus / "extractions/1920/05011920-MAT/p0001.json").read_text())
            self.assertEqual(anchor["extraction_commit"], commit)
            md = corpus / "pages/1920/05011920-MAT/p0001.md"
            self.assertEqual(md.read_bytes(), raw.read_bytes())
            self.assertEqual((corpus / "README").read_text(), "uncommitted human work")
            md.write_text("human corrected")
            with self.assertRaises(FileExistsError):
                promote(attempt, corpus)
            self.assertEqual(md.read_text(), "human corrected")
            (corpus / "staged").write_text("user staged")
            git("add", "staged")
            with self.assertRaises(RuntimeError):
                promote(attempt, corpus)
            self.assertEqual(git("diff", "--cached", "--name-only"), "staged")
