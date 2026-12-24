import hashlib
import json
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.ocr_corpus_batch import import_agentic, import_batch


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class CorpusBatchTest(unittest.TestCase):
    def test_import_preserves_exact_bytes_failures_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot = root / "pilot"
            (pilot / "batch" / "primary").mkdir(parents=True)
            (pilot / "batch" / "full").mkdir()
            (root / "archive").mkdir()
            (root / "images").mkdir()
            pdf = b"fake pdf"
            (root / "archive" / "src.pdf").write_bytes(pdf)
            dump(pilot / "preparation.json", {"renderer": "pdftoppm test"})
            dump(pilot / "engine.json", {})
            dump(pilot / "plan.json", {})
            settings = b"{}"
            (pilot / "batch" / "primary" / "settings.json").write_bytes(settings)
            (pilot / "batch" / "full" / "settings.json").write_bytes(settings)
            prov = {"spark": {"settings": sha(settings), "prompt": "p", "dtype_manifest": "d"}}
            dump(pilot / "batch" / "provenance.json", prov)

            ids = ["01011930-MAT-p0001", "01011930-MAT-p0002"]
            inputs = {}
            for index, pid in enumerate(ids):
                image = root / "images" / f"{pid}.png"
                image.write_bytes(f"img{index}".encode())
                page = {"id": pid, "year": 1930, "page": index + 1, "source": "src.pdf",
                        "source_sha256": sha(pdf), "image_sha256": sha(image.read_bytes())}
                row = {"input_sha256": page["image_sha256"], "clockwise": 0,
                       "image": str(image)}
                inputs[pid] = row
                text = f"# {pid}\nexact <b>bytes</b>\n"
                pdir = pilot / "batch" / "primary" / pid
                pdir.mkdir()
                resp = {"text": text, "finish": "length" if index == 1 else "stop",
                        "tokens": 10, "input_sha256": row["input_sha256"], "clockwise": 0}
                if index == 1:
                    resp["rejected"] = "length"
                else:
                    (pdir / "page.md").write_text(text)
                dump(pdir / "response.json", resp)
                dump(pilot / "batch" / f"{pid}.json", {
                    "page": page, "input_sha256": row["input_sha256"],
                    "response_sha256": sha((pdir / "response.json").read_bytes()),
                    "state": "unverified", "level": "unchecked", "flags": [], "reasons": [],
                    "counts": {}, "findings": [], "priority": 0, "retry": False,
                })
            fdir = pilot / "batch" / "full" / ids[0]
            fdir.mkdir()
            dump(fdir / "response.json", {"text": "# retry\n", "finish": "stop", "tokens": 3,
                                          "input_sha256": inputs[ids[0]]["input_sha256"], "clockwise": 0})
            (fdir / "page.md").write_text("# retry\n")
            dump(pilot / "inputs.json", inputs)

            corpus = root / "corpus"
            corpus.mkdir()
            subprocess.run(["git", "-C", str(corpus), "init", "-q"], check=True)
            for key, value in (("user.email", "test@example.com"), ("user.name", "Test")):
                subprocess.run(["git", "-C", str(corpus), "config", key, value], check=True)
            (corpus / "provenance" / "1930" / "01011930-MAT").mkdir(parents=True)
            (corpus / "provenance" / "1930" / "01011930-MAT" / "source.json").write_text("{}")

            result = import_batch(pilot, corpus, root / "archive", "pilot-test")
            md = corpus / "pages/1930/01011930-MAT/p0001.md"
            self.assertEqual(md.read_text(), "# 01011930-MAT-p0001\nexact <b>bytes</b>\n")
            self.assertFalse((corpus / "pages/1930/01011930-MAT/p0002.md").exists())
            self.assertEqual((corpus / f"attempts/pilot-test/primary/{ids[1]}.txt").read_text(),
                             "# 01011930-MAT-p0002\nexact <b>bytes</b>\n")
            self.assertTrue((corpus / f"attempts/pilot-test/full/{ids[0]}.md").exists())
            anchor = json.loads((corpus / "extractions/1930/01011930-MAT/p0001.json").read_text())
            self.assertEqual(anchor["extraction_commit"], result["extraction_commit"])
            prov = json.loads((corpus / "provenance/1930/01011930-MAT/p0001.json").read_text())
            self.assertEqual(prov["attempt"], "pilot-test")
            self.assertFalse(prov["input"]["image"].startswith("/"))
            self.assertFalse(prov["source"]["path"].startswith("/"))
            status = subprocess.check_output(["git", "-C", str(corpus), "status", "--porcelain"], text=True)
            self.assertEqual(status.strip(), "?? provenance/1930/01011930-MAT/source.json")
            with self.assertRaises(FileExistsError):
                import_batch(pilot, corpus, root / "archive", "pilot-test")

    def test_import_agentic_preserves_primary_and_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            subprocess.run(["git", "-C", str(corpus), "init", "-q"], check=True)
            for key, value in (("user.email", "test@example.com"), ("user.name", "Test")):
                subprocess.run(["git", "-C", str(corpus), "config", key, value], check=True)
            pid = "01011930-MAT-p0001"
            digest = "a" * 64
            page_path = corpus / "pages/1930/01011930-MAT/p0001.md"
            prov_path = corpus / "provenance/1930/01011930-MAT/p0001.json"
            src_path = corpus / "provenance/1930/01011930-MAT/source.json"
            page_path.parent.mkdir(parents=True)
            prov_path.parent.mkdir(parents=True)
            page_path.write_text("# primary\n")
            dump(prov_path, {"input": {"input_sha256": digest}})
            subprocess.run(["git", "-C", str(corpus), "add", str(page_path), str(prov_path)], check=True)
            subprocess.run(["git", "-C", str(corpus), "commit", "-q", "-m", "base"], check=True)
            src_path.write_text("{}")

            agentic_dir = root / "agentic"
            agentic_dir.mkdir()
            md_text = "# agentic\nexact bytes\n"
            (agentic_dir / f"{pid}.md").write_text(md_text)
            dump(agentic_dir / "manifest.json", {"excluded": [{"id": "01011930-MAT-p0002", "reasons": ["failed"]}]})
            payload = json.dumps({
                "job": {"id": "job-1", "status": "COMPLETED", "tier": "agentic", "usage": {"credits": 10}},
                "markdown": {"pages": [{"markdown": md_text}]},
            }).encode()
            db = sqlite3.connect(agentic_dir / "ledger.sqlite")
            db.execute(
                "CREATE TABLE queue(id TEXT PRIMARY KEY, image TEXT, digest TEXT, risk INT, reason TEXT, "
                "state TEXT, reserved INT, charged INT, job TEXT, response BLOB)"
            )
            db.execute(
                "INSERT INTO queue VALUES(?,?,?,?,?,?,?,?,?,?)",
                (pid, "img.png", digest, 4, "table", "done", 0, 10, "job-1", payload),
            )
            db.commit()
            db.close()

            dry = import_agentic(agentic_dir, corpus, "pilot-test", dry_run=True)
            self.assertEqual(dry, {"attempt_id": "pilot-test", "candidates": 1, "credits_charged": 10})
            self.assertFalse((corpus / "attempts").exists())

            (agentic_dir / f"{pid}.md").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "Markdown mismatch"):
                import_agentic(agentic_dir, corpus, "pilot-test")
            (agentic_dir / f"{pid}.md").write_text(md_text)

            result = import_agentic(agentic_dir, corpus, "pilot-test")
            self.assertEqual(result["candidates"], 1)
            self.assertEqual(result["credits_charged"], 10)
            self.assertEqual(page_path.read_text(), "# primary\n")
            self.assertEqual((corpus / f"attempts/pilot-test/agentic/{pid}.md").read_text(), md_text)
            anchor = json.loads((corpus / "extractions/batches/pilot-test-agentic.json").read_text())
            self.assertEqual(anchor["candidates_commit"], result["candidates_commit"])
            self.assertEqual(anchor["promoted"], 0)
            self.assertEqual(len(anchor["excluded"]), 1)
            status = subprocess.check_output(["git", "-C", str(corpus), "status", "--porcelain"], text=True)
            self.assertEqual(status.strip(), "?? provenance/1930/01011930-MAT/source.json")
            with self.assertRaises(FileExistsError):
                import_agentic(agentic_dir, corpus, "pilot-test")


if __name__ == "__main__":
    unittest.main()
