import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ocr_pleias_cpu import CODE, MODEL
from scripts.ocr_route import cached, pilot, plan, reconcile, route, run, save, sha256


class RoutingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "primary"
        self.full = self.base / "full"
        self.cache = self.base / "cache"
        self.digest = "a" * 64

    def page(self, root, key, text, digest=None):
        folder = root / key
        folder.mkdir(parents=True)
        (folder / "page.md").write_text(text)
        save(folder / "result.json", dict(md_sha=sha256(folder / "page.md")))
        save(
            folder / "response.json",
            dict(
                input_sha256=digest or self.digest,
                text=text,
                finish="stop",
                rejected=None,
            ),
        )

    def batch(self):
        self.page(self.root, "date", "31 de febrero de 1940")
        self.page(self.root, "dense", "12 " * 301)
        for i in range(18):
            self.page(self.root, str(i), "normal")
        return plan(self.root)

    def test_bound_and_missing_evidence(self):
        rows = self.batch()
        self.assertEqual([r["id"] for r in rows if r["retry"]], ["date"])
        self.assertEqual(
            route(rows[0], self.root, self.full, self.cache)["state"], "awaiting-retry"
        )
        self.assertEqual(
            route(rows[1], self.root, self.full, self.cache)["state"], "manual"
        )
        self.assertEqual(
            route(rows[-1], self.root, self.full, self.cache)["level"], "unchecked"
        )
        self.page(self.full, "date", "28 de febrero de 1940")
        with patch.object(pilot, "submit", side_effect=AssertionError):
            self.assertEqual(
                route(rows[0], self.root, self.full, self.cache)["state"],
                "api-approval-required",
            )
        self.assertEqual(plan(self.root), rows)

    def test_hybrid_format_routes_to_manual_without_retry_or_api_hold(self):
        self.page(self.root, "money", "$1.386,744.39")
        for i in range(19):
            self.page(self.root, f"p{i}", "normal text")
        with patch.object(pilot, "submit", side_effect=AssertionError):
            rows = plan(self.root)
            item = next(r for r in rows if r["id"] == "money")
            self.assertFalse(item["retry"])
            result = route(item, self.root, self.full, self.cache)
        self.assertEqual(result["state"], "manual")
        self.assertIn("number-format", result["reasons"])

    def test_blank_sentinel_routes_to_manual_without_retry_or_api_hold(self):
        self.page(self.root, "blank", "```markdown\nNO_CONTENT_HERE\n```")
        for i in range(19):
            self.page(self.root, f"p{i}", "normal text")
        with patch.object(pilot, "submit", side_effect=AssertionError):
            rows = plan(self.root)
            item = next(r for r in rows if r["id"] == "blank")
            self.assertFalse(item["retry"])
            result = route(item, self.root, self.full, self.cache)
        self.assertEqual(result["state"], "manual")
        self.assertEqual(result["level"], "orange")
        self.assertIn("blank", result["reasons"])

    def test_tightened_escalation_policy(self):
        # 1. Blind control stays manual (no API hold).
        self.page(self.root, "ctrl", "plain text")
        item_ctrl = dict(
            id="ctrl",
            digest=self.digest,
            response_sha256=sha256(self.root / "ctrl/response.json"),
            priority=0,
            flags=["control"],
            retry=False,
        )
        res_ctrl = route(item_ctrl, self.root, self.full, self.cache)
        self.assertEqual(res_ctrl["state"], "manual")

        # 2a. Priority-3 table with plain-identical full retry stays manual.
        tbl_a = "<table><tr><th>DIAS HABLES</th></tr><tr><td>100</td></tr></table>"
        tbl_b = "<table><tr><th>DIAS HABILES</th></tr><tr><td>100</td></tr></table>"
        tbl_c = "<table><tr><th>DIAS HABLES</th></tr><tr><td>100</td><td>x</td></tr></table>"
        tbl_d = "<table><tr><th>DIAS HABLES</th></tr><tr><td>—</td></tr><tr><td>100</td></tr></table>"
        self.page(self.root, "same", tbl_a)
        self.page(self.full, "same", f"```markdown\n{tbl_a}\n```")
        item_same = dict(
            id="same",
            digest=self.digest,
            response_sha256=sha256(self.root / "same/response.json"),
            priority=3,
            flags=["table"],
            retry=True,
        )
        self.assertEqual(
            route(item_same, self.root, self.full, self.cache)["state"], "manual"
        )

        # 2b. Priority-3 table with text-only diff (same shape) stays manual.
        self.page(self.root, "txtonly", tbl_a)
        self.page(self.full, "txtonly", tbl_b)
        item_txtonly = dict(
            id="txtonly",
            digest=self.digest,
            response_sha256=sha256(self.root / "txtonly/response.json"),
            priority=3,
            flags=["table"],
            retry=True,
        )
        self.assertEqual(
            route(item_txtonly, self.root, self.full, self.cache)["state"], "manual"
        )

        # 2c. +1 decorative dash row with same column count stays manual.
        self.page(self.root, "dashrow", tbl_a)
        self.page(self.full, "dashrow", tbl_d)
        item_dashrow = dict(
            id="dashrow",
            digest=self.digest,
            response_sha256=sha256(self.root / "dashrow/response.json"),
            priority=2,
            flags=["dense"],
            retry=True,
        )
        self.assertEqual(
            route(item_dashrow, self.root, self.full, self.cache)["state"], "manual"
        )

        # 3. Priority-3 table where full changes table shape escalates.
        self.page(self.root, "shape", tbl_a)
        self.page(self.full, "shape", tbl_c)
        item_shape = dict(
            id="shape",
            digest=self.digest,
            response_sha256=sha256(self.root / "shape/response.json"),
            priority=3,
            flags=["table"],
            retry=True,
        )
        self.assertEqual(
            route(item_shape, self.root, self.full, self.cache)["state"],
            "api-approval-required",
        )

        # 4a. Header-typo-only placement cascade stays manual (no other crit/number/shape diff).
        p_hdr = "<table><tr><th>No.</th><th>DIAS HABLES</th></tr><tr><td>1288</td><td>46</td></tr></table>"
        f_hdr = "<table><tr><th>No.</th><th>DIAS HABILES</th></tr><tr><td>1288</td><td>46</td></tr></table>"
        self.page(self.root, "htypo", p_hdr)
        self.page(self.full, "htypo", f_hdr)
        item_htypo = dict(
            id="htypo",
            digest=self.digest,
            response_sha256=sha256(self.root / "htypo/response.json"),
            priority=3,
            flags=["table"],
            retry=True,
        )
        self.assertEqual(
            route(item_htypo, self.root, self.full, self.cache)["state"], "manual"
        )

        # 4b. Genuine row shift (1288 vs 1289) still escalates.
        p_shift = "<table><tr><th>No.</th><th>5,000.00</th></tr><tr><td>1288</td><td>46<br>66-67</td></tr><tr><td>1289</td><td></td></tr></table>"
        f_shift = "<table><tr><th>No.</th><th>5,000.00</th></tr><tr><td>1288</td><td>46</td></tr><tr><td>1289</td><td>66-67</td></tr></table>"
        self.page(self.root, "shift", p_shift)
        self.page(self.full, "shift", f_shift)
        item_shift = dict(
            id="shift",
            digest=self.digest,
            response_sha256=sha256(self.root / "shift/response.json"),
            priority=3,
            flags=["table"],
            retry=True,
        )
        self.assertEqual(
            route(item_shift, self.root, self.full, self.cache)["state"],
            "api-approval-required",
        )

        # 5. Un-retried priority-3 table still escalates.
        self.page(self.root, "unretried", tbl_a)
        item_unretried = dict(
            id="unretried",
            digest=self.digest,
            response_sha256=sha256(self.root / "unretried/response.json"),
            priority=3,
            flags=["table"],
            retry=False,
        )
        self.assertEqual(
            route(item_unretried, self.root, self.full, self.cache)["state"],
            "api-approval-required",
        )

    def test_wrong_image_and_changed_batch(self):
        rows = self.batch()
        self.page(self.full, "date", "wrong", "b" * 64)
        with self.assertRaisesRegex(ValueError, "Unmatched retry"):
            route(rows[0], self.root, self.full, self.cache)
        frozen = self.base / "plan.json"
        save(frozen, rows)
        self.page(self.root, "extra", "changed")
        with self.assertRaisesRegex(ValueError, "selection changed"):
            run(self.root, self.base / "out", None, self.cache, frozen)

    def test_cache_requires_exact_image(self):
        save(self.cache / "date.json", dict(input_sha256="b" * 64))
        self.assertIsNone(cached("date", self.digest, self.cache))

    def test_optional_cpu_review_is_hash_bound_and_never_submits(self):
        self.page(self.root, "a", "12 12 34 56 7 89")
        self.page(self.root, "b", "89 56 34 12 12")
        for key, text in [
            ("a", "89 22 22 33 44"),
            ("b", '<td colspan="66">12 12 34 56 89</td>'),
        ]:
            folder = self.cache / key
            folder.mkdir(parents=True)
            (folder / "page.md").write_text(text)
            save(
                folder / "result.json",
                dict(
                    md_sha=sha256(folder / "page.md"),
                    hash=self.digest,
                    code_revision=CODE,
                    model_revision=MODEL,
                    device="cpu",
                    include_furniture=True,
                ),
            )
        self.assertEqual(plan(self.root)[0]["flags"], [])
        a, b = plan(self.root, self.cache)
        self.assertEqual(a["pleias"]["spark_only"]["12"], 2)
        self.assertEqual(a["flags"], ["cpu-numbers"])
        self.assertEqual(route(a, self.root, self.full, self.cache)["state"], "manual")
        self.assertEqual(b["pleias"]["score"], 0)
        self.assertEqual(b["flags"], [])
        (self.cache / "b/page.md").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Hash mismatch"):
            plan(self.root, self.cache)

    def test_ordinal_before_fraction(self):
        level, flags, _ = reconcile(
            dict(spark="5o. Fracción XXI", full="50. Fracción XXI")
        )
        self.assertEqual(level, "red")
        self.assertIn("legal", flags)
