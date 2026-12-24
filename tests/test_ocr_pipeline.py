import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import ocr_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "out"
        self.pages = {}
        for n in range(20):
            key = f"p{n}"
            text = "31 de febrero de 1960" if n == 0 else f"Diario {n}"
            digest = f"{n:064x}"
            self.pages[key] = dict(image=f"{key}.png", input_sha256=digest, clockwise=0)
            self.page("primary", key, text, digest)
        self.page("full", "p0", "28 de febrero de 1960", "0" * 64)
        for target, kwargs in [
            ("inputs", dict(return_value=self.pages)),
            ("validate_arm", dict(return_value={"test": True})),
            ("cached", dict(return_value=None)),
        ]:
            p = (
                patch("scripts.ocr_route.cached", **kwargs)
                if target == "cached"
                else patch.object(pipeline, target, **kwargs)
            )
            p.start()
            self.addCleanup(p.stop)

    def page(self, stage, key, text, digest):
        folder = self.base / stage / key
        folder.mkdir(parents=True)
        pipeline.publish(folder / "page.md", text.encode())
        pipeline.publish(
            folder / "response.json",
            dict(text=text, finish="stop", rejected=None, input_sha256=digest),
        )
        pipeline.publish(
            folder / "result.json", dict(md_sha=pipeline.sha256(folder / "page.md"))
        )

    def test_pause_and_resume_with_only_selected_retries(self):
        self.assertEqual(
            pipeline.coordinate("dev", self.out, lambda *_: None), "awaiting-primary"
        )

        def ready(stage, pages):
            if stage == "full":
                self.assertEqual(list(pages), ["p0"])
            return self.base / stage

        self.assertEqual(
            pipeline.coordinate(
                "dev", self.out, lambda s, p: ready(s, p) if s == "primary" else None
            ),
            "awaiting-retry",
        )
        self.assertFalse((self.out / "summary.json").exists())
        summary = pipeline.coordinate("dev", self.out, ready)
        self.assertEqual(summary["retries"], 1)
        self.assertEqual(summary["api_submissions"], 0)
        self.assertEqual(summary["states"]["api-approval-required"], 1)
        self.assertEqual((self.out / "p0.md").read_text(), "31 de febrero de 1960")
        self.assertEqual(summary, pipeline.coordinate("dev", self.out, ready))
        (self.out / "p0.md").write_text("human edit")
        with self.assertRaisesRegex(ValueError, "Changed attempt"):
            pipeline.coordinate("dev", self.out, ready)
        self.assertEqual((self.out / "p0.md").read_text(), "human edit")

    def test_staged_requires_complete_exact_batches(self):
        self.assertEqual(pipeline.staged("dev", self.out), "awaiting-primary")
        with self.assertRaisesRegex(ValueError, "Changed attempt"):
            pipeline.replay("dev", self.out)
        (self.base / "primary").rename(self.out / "primary")
        self.assertEqual(pipeline.staged("dev", self.out), "awaiting-primary")
        pipeline.publish(self.out / "primary/wall.json", {})
        self.assertEqual(pipeline.staged("dev", self.out), "awaiting-retry")
        (self.base / "full").rename(self.out / "full")
        pipeline.publish(self.out / "full/wall.json", {})
        self.assertEqual(pipeline.staged("dev", self.out)["pages"], 20)
        self.page("out/full", "extra", "unexpected", "f" * 64)
        with self.assertRaisesRegex(ValueError, "wrong page set"):
            pipeline.staged("dev", self.out)

    def test_input_drift_stops_before_worker(self):
        pipeline.coordinate("dev", self.out, lambda *_: None)
        self.pages["p1"]["clockwise"] = 90
        with self.assertRaisesRegex(ValueError, "Changed attempt"):
            pipeline.coordinate("dev", self.out, lambda *_: self.fail("worker started"))

    def test_reject_unrelated_output(self):
        with self.assertRaisesRegex(ValueError, "pipeline directory"):
            pipeline.coordinate("dev", self.base, lambda *_: None)
