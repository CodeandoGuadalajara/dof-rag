import tempfile
import unittest
from pathlib import Path

from scripts.ocr_phase1 import build, inspect, reconcile, review, save, sha256


class PhaseOneTests(unittest.TestCase):
    def test_no_majority_vote_on_multiline_cells(self):
        t = "<table><tr><th>No.</th><th>5,000.00</th></tr><tr><td>1288</td><td>46{}</td></tr><tr><td>1289</td><td>{}</td></tr></table>"
        a = t.format("<br>66—67", "")
        level, _, findings = reconcile(
            dict(spark=a, agentic=a, full=t.format("", "66—67"))
        )
        self.assertEqual(level, "red")
        self.assertIn(
            [
                "placement",
                "full",
                ["66—67", [(1, "1288", "5,000.00")], [(1, "1289", "5,000.00")]],
            ],
            findings,
        )

    def test_shared_arithmetic_error(self):
        t = "<table><tr><td>Inversiones</td><td>$ 2.720,204.25</td></tr><tr><td>Reserva para Baja de Valores</td><td>69,977.36</td></tr><tr><td></td><td>2.720,226.89</td></tr></table>"
        self.assertEqual(reconcile(dict(spark=t, agentic=t))[1]["arithmetic"], 2)
        self.assertEqual(
            reconcile(
                dict(
                    spark=t.replace("2.720,204", "2,790,204").replace(
                        "2.720,226", "2,720,226"
                    )
                )
            )[0],
            "green",
        )

    def test_hybrid_number_and_figure_review_only(self):
        issues, *_ = inspect(
            "$2,790,204.25 $2.790.204,25 1.468,697 $1.386,744.39 ![drawing: urban map]"
        )
        kinds = dict(issues)
        self.assertEqual(kinds["number-format"], ["1.386,744.39"])
        self.assertEqual(kinds["figure"], ["![drawing: urban map]"])
        self.assertFalse({"invalid", "date", "legal"} & set(kinds))
        self.assertEqual(reconcile(dict(spark="$2,790,204.25"))[0], "green")

    def test_blank_sentinel_is_non_critical_orange(self):
        issues, *_ = inspect("```markdown\nNO_CONTENT_HERE\n```")
        kinds = dict(issues)
        self.assertIn("blank", kinds)
        self.assertFalse({"invalid", "date", "legal"} & set(kinds))
        self.assertEqual(
            reconcile(dict(spark="```markdown\nNO_CONTENT_HERE\n```"))[0], "orange"
        )
        self.assertEqual(
            reconcile(dict(spark="Texto ordinario sobre el Diario Oficial"))[0], "green"
        )

    def test_reordered_and_repeated_passages(self):
        a, b = (" ".join(f"{s}{i}" for i in range(70)) for s in ["primero", "segundo"])
        flags = reconcile(
            dict(spark=a + " " + b, agentic=b + " " + a, full=a + " " + b + " " + b)
        )[1]
        self.assertTrue({"order", "repeat", "block"} <= flags.keys())

    def test_legal_and_date(self):
        flags = reconcile(
            dict(
                spark="Artículo 974. 31 de febrero de 1950",
                agentic="Artículo 975. 28 de febrero de 1950",
            )
        )[1]
        self.assertTrue({"number", "legal", "date"} <= flags.keys())
        self.assertEqual(
            reconcile(dict(spark="## Ley\n\n**Federal**", full="Ley Federal"))[0],
            "green",
        )

    def test_review_preserves_attempt_and_checks_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(FileExistsError):
                build(out)
            draft = out / "a.md"
            draft.write_bytes(b"raw")
            scan = out / "scan.png"
            scan.write_bytes(b"scan")
            save(
                out / "a.json",
                dict(
                    links={"scan": scan.name},
                    input_sha256=sha256(scan),
                    hashes={"spark": sha256(draft)},
                ),
            )
            args = out, "a", "uncertain", "Reviewer", "faint ink"
            review(*args)
            review(*args)
            self.assertEqual(len(list((out / "decisions/a").glob("*.json"))), 2)
            self.assertEqual(draft.read_bytes(), b"raw")
            draft.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                review(*args)
