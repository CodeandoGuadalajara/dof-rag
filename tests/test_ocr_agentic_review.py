import hashlib
import json
import sqlite3
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import ocr_agentic_review as review


class AgenticPilotTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.key = "19021975-MAT-p0013"
        name = f"native-v1/holdout/{self.key}.png"
        file = self.root / name
        file.parent.mkdir(parents=True)
        raw = b"\x89PNG\r\n\x1a\nfixture"
        file.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        review.initialize(
            self.db,
            [
                (self.key, name, digest, 5, "numbers", "queued"),
                ("old", "old", "old", 0, "control", "cached"),
            ],
        )
        self.session = Mock(headers={"Authorization": "Bearer mock-secret"})
        self.session.post.return_value.status_code = 202
        self.session.post.return_value.json.return_value = {"id": "job-1"}
        self.now = review.CUTOFF - timedelta(days=1)

    def process(self):
        row = self.db.execute(
            "SELECT id,image,digest,state,job FROM queue WHERE id=?", (self.key,)
        ).fetchone()
        with (
            patch.object(review, "B", self.root),
            patch.object(review.time, "sleep"),
            patch.object(review, "datetime") as clock,
        ):
            clock.now.return_value = self.now
            review.process(self.db, self.session, row)

    def test_private_key_file(self):
        with (
            patch.object(Path, "home", return_value=self.root),
            patch.object(review.getpass, "getpass", return_value="prompt"),
        ):
            self.assertEqual(review.api_key(), "prompt")
            path = self.root / ".config/dof-rag/llamaparse/.env"
            path.parent.mkdir(parents=True)
            path.write_text("LLAMA_CLOUD_API_KEY=llx-example\n")
            path.chmod(0o600)
            self.assertEqual(review.api_key(), "llx-example")
            path.chmod(0o644)
            with self.assertRaises(PermissionError):
                review.api_key()

    def test_expiry_cache_and_cap(self):
        for key, now in [("old", self.now), (self.key, review.CUTOFF)]:
            with self.assertRaises(RuntimeError):
                review.reserve(self.db, key, now)
        with self.db:
            self.db.execute("UPDATE queue SET charged=700 WHERE id='old'")
        with self.assertRaises(RuntimeError):
            self.process()
        self.session.post.assert_not_called()

    def test_ambiguous_post_never_retried(self):
        self.session.post.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.process()
        with self.assertRaises(RuntimeError):
            self.process()
        self.session.post.assert_called_once()
        self.assertEqual(
            self.db.execute("SELECT sum(reserved) FROM queue").fetchone(), (10,)
        )

    def test_resume_poll_and_guard_price(self):
        data = {
            "job": {
                "id": "job-1",
                "status": "COMPLETED",
                "tier": "agentic",
                "usage": {"credits": 11},
            },
            "markdown": {"pages": [{"markdown": "text"}]},
        }
        response = self.session.get.return_value
        response.status_code = 200
        response.json.return_value = data
        with self.assertRaises(ValueError):
            self.process()
        data["job"]["usage"]["credits"] = 10
        response.content = json.dumps(data).encode()
        self.process()
        self.session.post.assert_called_once()
        self.assertEqual(
            self.db.execute("SELECT sum(reserved),sum(charged) FROM queue").fetchone(),
            (0, 10),
        )
        with self.assertRaises(RuntimeError):
            self.process()

    def test_modified_input_not_sent(self):
        next(self.root.rglob("*.png")).write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            self.process()
        self.session.post.assert_not_called()
