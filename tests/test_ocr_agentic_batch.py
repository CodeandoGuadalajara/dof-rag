import hashlib
import json
import sqlite3
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import ocr_agentic_batch as batch


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class AgenticBatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.batch_dir = self.root / "pilot"
        self.out = self.root / "out"
        self.out.mkdir(mode=0o700)
        (self.batch_dir / "images").mkdir(parents=True)
        (self.batch_dir / "batch/primary").mkdir(parents=True)
        (self.batch_dir / "batch/full").mkdir(parents=True)

        self.inputs = {}
        self.plan_rows = []
        self._add_page(
            "01011990-MAT-p0001",
            "31 de febrero de 1990",
            "28 de febrero de 1990",
            priority=4,
            flags=["date"],
            retry=True,
        )
        self._add_page(
            "01011990-MAT-p0002",
            None,
            "TOTAL $100.00",
            priority=5,
            flags=["failed"],
            retry=True,
            primary_rejected="length",
        )
        self._add_page(
            "01011990-MAT-p0003",
            None,
            None,
            priority=5,
            flags=["failed"],
            retry=True,
            primary_rejected="length",
            full_rejected="length",
        )
        (self.batch_dir / "inputs.json").write_text(json.dumps(self.inputs))
        (self.batch_dir / "batch/plan.json").write_text(json.dumps(self.plan_rows))

        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.session = Mock(headers={"Authorization": "Bearer llx-mock-secret"})
        self.session.post.return_value.status_code = 202
        self.session.post.return_value.json.return_value = {"id": "job-1"}
        self.now = batch.CUTOFF - timedelta(days=1)

    def _add_page(
        self,
        key,
        primary_text,
        full_text,
        *,
        priority,
        flags,
        retry,
        primary_rejected=None,
        full_rejected=None,
    ):
        raw_png = b"\x89PNG\r\n\x1a\n" + key.encode()
        img_path = self.batch_dir / "images" / f"{key}.png"
        img_path.write_bytes(raw_png)
        digest = _sha(raw_png)
        self.inputs[key] = {
            "image": f"pilot/images/{key}.png",
            "input_sha256": digest,
            "clockwise": 0,
        }
        pdir = self.batch_dir / "batch/primary" / key
        pdir.mkdir(parents=True)
        if primary_rejected is None:
            (pdir / "page.md").write_text(primary_text)
            (pdir / "result.json").write_text(
                json.dumps({"md_sha": _sha(primary_text.encode())})
            )
        p_resp = {
            "input_sha256": digest,
            "text": primary_text or "",
            "finish": "length" if primary_rejected else "stop",
            "rejected": primary_rejected,
        }
        (pdir / "response.json").write_text(json.dumps(p_resp))
        self.plan_rows.append(
            {
                "id": key,
                "digest": digest,
                "response_sha256": _sha((pdir / "response.json").read_bytes()),
                "priority": priority,
                "flags": flags,
                "retry": retry,
            }
        )
        if retry:
            fdir = self.batch_dir / "batch/full" / key
            fdir.mkdir(parents=True)
            if full_rejected is None:
                (fdir / "page.md").write_text(full_text)
                (fdir / "result.json").write_text(
                    json.dumps({"md_sha": _sha(full_text.encode())})
                )
            f_resp = {
                "input_sha256": digest,
                "text": full_text or "",
                "finish": "length" if full_rejected else "stop",
                "rejected": full_rejected,
            }
            (fdir / "response.json").write_text(json.dumps(f_resp))

    def _process(self, key):
        row = self.db.execute(
            "SELECT id,image,digest,state,job FROM queue WHERE id=?", (key,)
        ).fetchone()
        with (
            patch.object(batch.time, "sleep"),
            patch.object(batch, "datetime") as clock,
        ):
            clock.now.return_value = self.now
            batch.process(self.db, self.session, self.batch_dir, row)

    def test_prepare_frozen_plan_and_exclude(self):
        manifest = batch.prepare(
            self.db,
            self.batch_dir,
            self.out,
            limit=20,
            opening_balance=18000,
            exclude=["01011990-MAT-p0003"],
        )
        self.assertEqual(manifest["total_holds"], 3)
        self.assertEqual(manifest["queued_count"], 2)
        self.assertEqual([e["id"] for e in manifest["excluded"]], ["01011990-MAT-p0003"])
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM queue").fetchone(), (2,)
        )

    def test_prepare_enforces_cap(self):
        with self.assertRaisesRegex(ValueError, "exceeds cap"):
            batch.prepare(
                self.db,
                self.batch_dir,
                self.out,
                limit=10,
                opening_balance=18000,
                exclude=["01011990-MAT-p0003"],
            )

    def test_ambiguous_post_and_resume_and_credit_guard(self):
        batch.prepare(
            self.db,
            self.batch_dir,
            self.out,
            limit=20,
            opening_balance=18000,
            exclude=["01011990-MAT-p0003"],
        )
        key = "01011990-MAT-p0001"
        self.session.post.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self._process(key)
        with self.assertRaisesRegex(RuntimeError, "unknown upload outcome"):
            self._process(key)
        self.session.post.assert_called_once()
        self.assertEqual(
            self.db.execute("SELECT sum(reserved) FROM queue").fetchone(), (10,)
        )

        # Resume polling directly once job ID is known, and guard unexpected credits.
        with self.db:
            self.db.execute(
                "UPDATE queue SET state='polling', job='job-1' WHERE id=?", (key,)
            )
        bad = {
            "job": {
                "id": "job-1",
                "status": "COMPLETED",
                "tier": "agentic",
                "usage": {"credits": 11},
            },
            "markdown": {"pages": [{"markdown": "28 de febrero de 1990"}]},
        }
        get_resp = self.session.get.return_value
        get_resp.status_code = 200
        get_resp.json.return_value = bad
        get_resp.content = json.dumps(bad).encode()
        with self.assertRaises(ValueError):
            self._process(key)

        bad["job"]["usage"]["credits"] = 10
        get_resp.content = json.dumps(bad).encode()
        self._process(key)
        self.assertEqual(
            self.db.execute("SELECT sum(reserved), sum(charged) FROM queue").fetchone(),
            (0, 10),
        )

    def test_report_handles_normal_and_primary_failed_pages(self):
        batch.prepare(
            self.db,
            self.batch_dir,
            self.out,
            limit=20,
            opening_balance=18000,
            exclude=["01011990-MAT-p0003"],
        )
        for key, md in [
            ("01011990-MAT-p0001", "28 de febrero de 1990"),
            ("01011990-MAT-p0002", "TOTAL $100.00"),
        ]:
            payload = {
                "job": {
                    "id": f"job-{key}",
                    "status": "COMPLETED",
                    "tier": "agentic",
                    "usage": {"credits": 10},
                },
                "markdown": {"pages": [{"markdown": md}]},
            }
            with self.db:
                self.db.execute(
                    "UPDATE queue SET state='done', charged=10, reserved=0, job=?, response=? WHERE id=?",
                    (f"job-{key}", json.dumps(payload).encode(), key),
                )
        summary = batch.report(self.db, self.batch_dir, self.out)
        self.assertEqual(summary["charged"], 20)
        self.assertEqual(summary["projected_balance"], 17980)
        self.assertEqual(summary["digit_agreement"], {"full": 2})
        by_id = {p["id"]: p for p in summary["pages"]}
        self.assertEqual(by_id["01011990-MAT-p0001"]["base"], "spark")
        self.assertEqual(by_id["01011990-MAT-p0002"]["base"], "full")
        self.assertTrue((self.out / "index.md").is_file())
        self.assertTrue((self.out / "summary.json").is_file())
        self.assertIn("base=full", (self.out / "index.md").read_text())
