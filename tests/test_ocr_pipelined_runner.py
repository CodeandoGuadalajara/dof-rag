#!/usr/bin/env python3
"""Offline unit and synthetic overlap tests for the reusable pipelined OCR runner."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from scripts import (
    ocr_corpus_batch,
    ocr_gpu_worker,
    ocr_pipeline,
    ocr_prep_worker,
    ocr_run_batch,
)

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "var/ocr100-v1"
MODEL_DIR = B / "native-v7/model"
PRECISION_REF = B / "native-v10/k3-c32"


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_png(key: str) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + key.encode("utf-8")


def _build_fake_queue(
    tmp: Path, specs: list[tuple[str, str, int, str]]
) -> tuple[Path, Path, dict[str, str]]:
    """Create queue.sqlite + fake PDF archive. spec = (edition, rel_path, pages, route)."""
    archive = tmp / "archive"
    db_path = tmp / "queue.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE editions (edition TEXT, path TEXT, sha256 TEXT, pages INTEGER)"
    )
    conn.execute("CREATE TABLE pages (edition TEXT, page INTEGER, route TEXT)")
    shas = {}
    for edition, rel_path, pages, route in specs:
        pdf_path = archive / rel_path
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"%PDF-1.4 fake {edition}\n".encode()
        pdf_path.write_bytes(payload)
        digest = _sha_bytes(payload)
        shas[edition] = digest
        conn.execute(
            "INSERT INTO editions VALUES (?, ?, ?, ?)",
            (edition, rel_path, digest, pages),
        )
        for p in range(1, pages + 1):
            r = "embedded" if (route != "ocr" and p == 1) else "ocr"
            conn.execute("INSERT INTO pages VALUES (?, ?, ?)", (edition, p, r))
    conn.commit()
    conn.close()
    return db_path, archive, shas


def _fake_worker_factory(attempt_dir: Path, rotate_keys: set[str] | None = None):
    rotate_keys = rotate_keys or set()

    def worker(task: dict) -> dict:
        ed = task["edition"]
        num = task["page_num"]
        key = f"{ed['edition']}-p{num:04d}"
        images_dir = attempt_dir / "images"
        cpu_dir = attempt_dir / "cpu"
        images_dir.mkdir(parents=True, exist_ok=True)
        cpu_dir.mkdir(parents=True, exist_ok=True)
        orig = images_dir / f"{key}.png"
        orig_bytes = _make_png(key)
        orig.write_bytes(orig_bytes)
        orig_sha = _sha_bytes(orig_bytes)
        angle = 90 if key in rotate_keys else 0
        if angle:
            actual = images_dir / f"{key}-cw{angle}.png"
            rot_bytes = orig_bytes + f"-rot{angle}".encode()
            actual.write_bytes(rot_bytes)
            input_sha = _sha_bytes(rot_bytes)
        else:
            actual = orig
            input_sha = orig_sha
        (cpu_dir / f"{key}.md").write_text(f"cpu text {key}\n")
        rec = {
            "page": {
                "id": key,
                "source": ed["source"],
                "source_sha256": ed["source_sha256"],
                "year": int(ed["edition"][4:8]),
                "page": num,
                "image_sha256": orig_sha,
            },
            "clockwise": angle,
            "screen": {"cached": angle, "votes": [[angle, 0.99]] * 4, "majority": angle},
            "image": str(actual.relative_to(attempt_dir.parent)),
            "input_sha256": input_sha,
            "render_seconds": 0.01,
            "screen_seconds": 0.01,
        }
        ocr_prep_worker.publish_json(cpu_dir / f"{key}.json", rec)
        return rec

    return worker


class FakeMetric:
    def __init__(self, name: str, value: int):
        self.name = name
        self.value = value


class FakeOutput:
    def __init__(self, text: str, finish_reason: str = "stop", tokens: int = 20):
        self.text = text
        self.finish_reason = finish_reason
        self.stop_reason = None
        self.token_ids = list(range(tokens))


class FakeResult:
    def __init__(self, text: str, prompt_tokens: int, finish_reason: str = "stop"):
        self.outputs = [FakeOutput(text, finish_reason=finish_reason)]
        self.prompt_token_ids = list(range(prompt_tokens))


class FakeLLM:
    def __init__(self, dtypes: dict[str, str], *, rejected_id: str | None = None):
        self._dtypes = dtypes
        self._rejected_id = rejected_id
        self._drafts = 100
        self._accepted = 80
        self.call_log: list[tuple[int, object]] = []
        self._primary_seen = 0

    def apply_model(self, fn):
        return [self._dtypes]

    def get_metrics(self):
        return [
            FakeMetric("vllm:spec_decode_num_draft_tokens", self._drafts),
            FakeMetric("vllm:spec_decode_num_accepted_tokens", self._accepted),
        ]

    def chat(self, msgs, sampling_params, mm_processor_kwargs=None, **kwargs):
        self.call_log.append((len(msgs), mm_processor_kwargs))
        self._drafts += 10 * len(msgs)
        self._accepted += 8 * len(msgs)
        if len(msgs) == 1 and mm_processor_kwargs is not None and self._primary_seen == 0:
            # Smoke call
            self._primary_seen += 1
            return [FakeResult("DIARIO OFICIAL DE LA FEDERACION " + ("texto " * 120), 5104)]
        out = []
        for idx in range(len(msgs)):
            if mm_processor_kwargs is not None:
                # Primary 4K call
                self._primary_seen += 1
                if self._rejected_id and idx == 0 and self._primary_seen == 2:
                    out.append(FakeResult("partial table", 4100, finish_reason="length"))
                else:
                    out.append(FakeResult(f"Texto legal pagina {self._primary_seen}.", 4100))
            else:
                # Full-res retry call
                out.append(FakeResult("Texto legal recuperado completo.", 8200))
        return out


class TestOcrPipelinedRunner(unittest.TestCase):
    def test_select_editions_disjoint_and_chunked(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path, archive, _ = _build_fake_queue(
                tmp,
                [
                    ("01011950-MAT", "1950/01011950-MAT.pdf", 4, "ocr"),
                    ("02011950-MAT", "1950/02011950-MAT.pdf", 5, "ocr"),
                    ("03011960-MAT", "1960/03011960-MAT.pdf", 6, "ocr"),
                    ("04011960-MAT", "1960/04011960-MAT.pdf", 4, "mixed"),
                    ("03031963-MAT", "1963/03031963-MAT.pdf", 4, "ocr"),
                    ("05011970-VES", "1970/05011970-VES.pdf", 3, "ocr"),
                    ("06011970-MAT", "1970/06011970-MAT.pdf", 5, "ocr"),
                ],
            )
            corpus = tmp / "corpus"
            (corpus / "pages/1950/01011950-MAT").mkdir(parents=True)
            prior_dir = tmp / "prior"
            prior_dir.mkdir()
            (prior_dir / "selection.json").write_text(
                json.dumps({"editions": [{"edition": "02011950-MAT"}]})
            )

            # Explicit mode refuses corpus-excluded, prior-excluded, non-OCR, and duplicate editions.
            for bad in ("01011950-MAT", "02011950-MAT", "04011960-MAT", "03031963-MAT"):
                with self.assertRaises(ValueError):
                    ocr_prep_worker.select_editions(
                        tmp / f"bad-{bad}",
                        queue_db=db_path,
                        archive=archive,
                        corpus=corpus,
                        editions=[bad],
                        exclude_dirs=[prior_dir],
                        include_default_exclusions=False,
                        pin_paths=[],
                    )

            # Seeded target_pages picks only remaining eligible MAT editions (6 + 5 = 11).
            attempt = tmp / "sel-target"
            sel = ocr_prep_worker.select_editions(
                attempt,
                queue_db=db_path,
                archive=archive,
                corpus=corpus,
                target_pages=11,
                seed=42,
                chunk_size=4,
                exclude_dirs=[prior_dir],
                include_default_exclusions=False,
                pin_paths=[ROOT / "scripts/ocr_pipeline.py"],
            )
            self.assertEqual(sel["total_pages"], 11)
            self.assertEqual(
                {e["edition"] for e in sel["editions"]}, {"03011960-MAT", "06011970-MAT"}
            )
            self.assertEqual([len(c) for c in sel["chunks"]], [4, 4, 3])
            plan_map = json.loads((attempt / "plan.json").read_text())
            self.assertEqual(len(plan_map), 1)

            # Tampered PDF hash is rejected.
            (archive / "1960/03011960-MAT.pdf").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                ocr_prep_worker.select_editions(
                    tmp / "sel-tampered",
                    queue_db=db_path,
                    archive=archive,
                    corpus=corpus,
                    editions=["03011960-MAT"],
                    include_default_exclusions=False,
                    pin_paths=[],
                )

    def test_prep_worker_chunk_publishing_recycle_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path, archive, _ = _build_fake_queue(
                tmp,
                [
                    ("01011955-MAT", "1955/01011955-MAT.pdf", 6, "ocr"),
                    ("02011965-MAT", "1965/02011965-MAT.pdf", 6, "ocr"),
                ],
            )
            attempt = tmp / "prep-attempt"
            ocr_prep_worker.select_editions(
                attempt,
                queue_db=db_path,
                archive=archive,
                corpus=None,
                editions=["01011955-MAT", "02011965-MAT"],
                chunk_size=5,
                include_default_exclusions=False,
                pin_paths=[],
            )
            worker = _fake_worker_factory(attempt, rotate_keys={"01011955-MAT-p0002"})
            summary = ocr_prep_worker.run_prep(
                attempt,
                archive=archive,
                workers=2,
                recycle=3,
                max_ahead=0,
                check_cuda_env=False,
                verify_pleias_lock=False,
                worker_fn=worker,
                renderer_version="pdftoppm version 24.02.0 (fake)",
            )
            # 3 chunks of sizes 5, 5, 2 with recycle=3 -> 2 + 2 + 1 = 5 pool recycles.
            self.assertEqual(summary["pool_recycles"], 5)
            self.assertEqual(summary["rotations"], {"0": 11, "90": 1})
            for idx, expected_len in enumerate((5, 5, 2)):
                ready = json.loads((attempt / f"chunks/chunk-{idx:03d}.ready.json").read_text())
                self.assertEqual(len(ready), expected_len)
            inputs_before = (attempt / "inputs.json").read_bytes()

            # Simulate interruption: drop one cpu json and leave orphan PNG + extra partial.
            (attempt / "cpu/02011965-MAT-p0006.json").unlink()
            (attempt / "cpu/02011965-MAT-p0006.md").unlink()
            (attempt / "images/02011965-MAT-p0006.png").write_bytes(b"partial-png")
            summary2 = ocr_prep_worker.run_prep(
                attempt,
                archive=archive,
                workers=2,
                recycle=3,
                max_ahead=0,
                check_cuda_env=False,
                verify_pleias_lock=False,
                worker_fn=worker,
                renderer_version="pdftoppm version 24.02.0 (fake)",
            )
            self.assertEqual(summary2["pool_recycles"], 1)
            self.assertTrue((attempt / "interrupted/02011965-MAT-p0006.png").is_file())
            self.assertEqual((attempt / "inputs.json").read_bytes(), inputs_before)

            # Tampered PNG hash must fail resume verification.
            (attempt / "images/01011955-MAT-p0001.png").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                ocr_prep_worker.run_prep(
                    attempt,
                    archive=archive,
                    check_cuda_env=False,
                    verify_pleias_lock=False,
                    worker_fn=worker,
                    renderer_version="pdftoppm version 24.02.0 (fake)",
                )

    def _init_fake_corpus(self, corpus: Path) -> None:
        corpus.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(corpus)], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(corpus), "config", "user.name", "Test"],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(corpus), "config", "user.email", "test@example.com"],
            check=True,
            capture_output=True,
        )

    def test_overlapped_cpu_gpu_end_to_end_and_corpus_import(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path, archive, _ = _build_fake_queue(
                tmp,
                [
                    ("01021955-MAT", "1955/01021955-MAT.pdf", 10, "ocr"),
                    ("02021965-MAT", "1965/02021965-MAT.pdf", 10, "ocr"),
                ],
            )
            attempt = tmp / "overlap-20"
            ocr_prep_worker.select_editions(
                attempt,
                queue_db=db_path,
                archive=archive,
                corpus=None,
                editions=["01021955-MAT", "02021965-MAT"],
                chunk_size=5,
                include_default_exclusions=False,
                pin_paths=[],
            )
            cpu_script = tmp / "mock_cpu.py"
            cpu_script.write_text(
                textwrap.dedent(
                    """
                    import hashlib, json, sys, time
                    from pathlib import Path
                    from scripts import ocr_prep_worker

                    attempt = Path(sys.argv[1])
                    archive = Path(sys.argv[2])
                    def worker(task):
                        ed, num = task["edition"], task["page_num"]
                        key = f"{ed['edition']}-p{num:04d}"
                        images = attempt / "images"; cpu = attempt / "cpu"
                        images.mkdir(exist_ok=True); cpu.mkdir(exist_ok=True)
                        data = b"\\x89PNG\\r\\n\\x1a\\n" + key.encode()
                        png = images / f"{key}.png"
                        png.write_bytes(data)
                        sha = hashlib.sha256(data).hexdigest()
                        (cpu / f"{key}.md").write_text(f"cpu {key}\\n")
                        rec = {
                            "page": {"id": key, "source": ed["source"], "source_sha256": ed["source_sha256"],
                                      "year": int(ed["edition"][4:8]), "page": num, "image_sha256": sha},
                            "clockwise": 0,
                            "screen": {"cached": 0, "votes": [[0, 0.99]]*4, "majority": 0},
                            "image": str(png.relative_to(attempt.parent)),
                            "input_sha256": sha,
                            "render_seconds": 0.01, "screen_seconds": 0.01,
                        }
                        ocr_prep_worker.publish_json(cpu / f"{key}.json", rec)
                        return rec
                    def slow_worker(task):
                        # 0.03s/page * 5 pages = 0.15s per chunk
                        time.sleep(0.03)
                        return worker(task)
                    ocr_prep_worker.run_prep(
                        attempt, archive=archive, workers=1, recycle=5, max_ahead=2,
                        poll_interval=0.05, check_cuda_env=False, verify_pleias_lock=False,
                        worker_fn=slow_worker, renderer_version="pdftoppm version 24.02.0 (mock)",
                    )
                    """
                )
            )
            gpu_script = tmp / "mock_gpu.py"
            gpu_script.write_text(
                textwrap.dedent(
                    f"""
                    import json, sys, time
                    from pathlib import Path
                    from scripts import ocr_gpu_worker, ocr_pipeline

                    attempt = Path(sys.argv[1])
                    ref_dtypes = json.loads(Path({str(PRECISION_REF / 'weights.json')!r}).read_text())

                    class M:
                        def __init__(self, n, v): self.name, self.value = n, v
                    class O:
                        def __init__(self, t, f="stop"):
                            self.text, self.finish_reason, self.stop_reason, self.token_ids = t, f, None, [1]*10
                    class R:
                        def __init__(self, t, pt, f="stop"):
                            self.outputs, self.prompt_token_ids = [O(t, f)], [1]*pt
                    class FakeEngine:
                        def __init__(self, kw):
                            time.sleep(0.15)  # simulate engine load overlapping chunk 0
                            self.d, self.a, self.seen = 100, 80, 0
                        def apply_model(self, fn): return [ref_dtypes]
                        def get_metrics(self):
                            return [M("vllm:spec_decode_num_draft_tokens", self.d),
                                    M("vllm:spec_decode_num_accepted_tokens", self.a)]
                        def chat(self, msgs, sp, mm_processor_kwargs=None, **kw):
                            self.d += 10 * len(msgs); self.a += 8 * len(msgs)
                            if len(msgs) == 1 and mm_processor_kwargs is not None and self.seen == 0:
                                self.seen += 1
                                return [R("DIARIO OFICIAL " + "texto " * 120, 5104)]
                            if mm_processor_kwargs is not None:
                                time.sleep(0.25)  # slower than 0.15s CPU chunk
                                out = []
                                for i in range(len(msgs)):
                                    self.seen += 1
                                    if self.seen == 2:
                                        out.append(R("partial", 4100, "length"))
                                    else:
                                        out.append(R(f"Articulo {{self.seen}} texto legal.", 4100))
                                return out
                            return [R("Articulo recuperado completo.", 8200) for _ in msgs]

                    ocr_gpu_worker.run_gpu_pipeline(
                        attempt,
                        model_dir=Path({str(MODEL_DIR)!r}),
                        precision_ref_dir=Path({str(PRECISION_REF)!r}),
                        smoke_image=Path({str(B / 'images/1930-p06-prose.png')!r}),
                        poll_interval=0.05,
                        llm_factory=FakeEngine,
                        sampling_params_factory=lambda: object(),
                        validate_weights=True,
                        check_systemd_env=False,
                        check_prompt_tokens=True,
                        coordinator_fn=lambda d: ocr_pipeline.staged_manifest(d, cache_root=d / "no-cache"),
                    )
                    """
                )
            )

            env = dict(os.environ, PYTHONPATH=str(ROOT))
            sup = ocr_run_batch.supervise_pipelined(
                attempt,
                [sys.executable, "-u", str(cpu_script), str(attempt), str(archive)],
                [sys.executable, "-u", str(gpu_script), str(attempt)],
                env_cpu=env,
                env_gpu=env,
                poll_interval=0.05,
            )
            primary_wall = json.loads((attempt / "batch/primary/wall.json").read_text())
            # CPU active alone ~0.6s, GPU engine+chunks ~1.15s -> serial >=1.75s; overlap <1.6s
            self.assertLess(sup["wall"], 1.7)
            for w in primary_wall["cpu_wait_seconds"][1:]:
                self.assertLess(w, 0.1)

            status = ocr_pipeline.staged_manifest(attempt, cache_root=attempt / "no-cache")
            self.assertEqual(status["pages"], 20)
            self.assertEqual(status["retries"], 1)
            self.assertFalse((attempt / "batch/01021955-MAT-p0001.md").exists())
            self.assertTrue((attempt / "batch/01021955-MAT-p0002.md").is_file())

            # Write timing.json and verify audit() without restoration proof.
            full_wall = json.loads((attempt / "batch/full/wall.json").read_text())
            routing = json.loads((attempt / "routing.json").read_text())
            timing = {
                "precheck": 0.01,
                "prepare_pause": 0.01,
                "assembly": 0.01,
                "worker_overlap_wall": sup["wall"],
                "cpu_wall": sup["cpu_wall"],
                "gpu_wall": sup["gpu_wall"],
                "routing": routing["seconds"],
                "engine_load": primary_wall["engine_load_seconds"],
                "cpu_wait_seconds": primary_wall["total_cpu_wait_seconds"],
                "primary": {"count": 20, "batch": 20 * primary_wall["seconds_per_page"]},
                "full": {"count": 1, "batch": full_wall["seconds_per_page"]},
                "until_assembly": sup["wall"] + 0.03,
            }
            ocr_pipeline.publish(attempt / "timing.json", timing)
            audit_res = ocr_run_batch.audit(attempt, require_restoration=False)
            self.assertEqual(audit_res["pages"], 20)
            self.assertEqual(audit_res["retries"], 1)
            self.assertEqual(audit_res["verified"], 0)
            self.assertEqual(audit_res["credits"], 0)

            # Verify corpus import works cleanly with relative provenance paths.
            corpus = tmp / "corpus"
            self._init_fake_corpus(corpus)
            imported = ocr_corpus_batch.import_batch(
                attempt, corpus, archive, "overlap-20"
            )
            self.assertEqual(imported["completed"], 19)
            self.assertEqual(imported["failed"], 1)
            self.assertEqual(imported["retries"], 1)
            for prov in (corpus / "provenance").rglob("*.json"):
                text = prov.read_text()
                self.assertNotIn("/home/", text)
                self.assertNotIn(str(tmp), text)

    def test_zero_retry_batch_and_corpus_import(self):
        self.assertEqual(ocr_gpu_worker.settings("full")["gpu_memory_utilization"], 0.70)
        self.assertEqual(
            ocr_gpu_worker.settings("primary")["gpu_memory_utilization"], 0.70
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db_path, archive, _ = _build_fake_queue(
                tmp, [("01031975-MAT", "1975/01031975-MAT.pdf", 4, "ocr")]
            )
            attempt = tmp / "zero-retry"
            ocr_prep_worker.select_editions(
                attempt,
                queue_db=db_path,
                archive=archive,
                corpus=None,
                editions=["01031975-MAT"],
                chunk_size=4,
                include_default_exclusions=False,
                pin_paths=[],
            )
            ocr_prep_worker.run_prep(
                attempt,
                archive=archive,
                workers=1,
                recycle=4,
                max_ahead=0,
                check_cuda_env=False,
                verify_pleias_lock=False,
                worker_fn=_fake_worker_factory(attempt),
                renderer_version="pdftoppm version 24.02.0 (mock)",
            )
            ref_dtypes = json.loads((PRECISION_REF / "weights.json").read_text())
            ocr_gpu_worker.run_gpu_pipeline(
                attempt,
                model_dir=MODEL_DIR,
                precision_ref_dir=PRECISION_REF,
                smoke_image=B / "images/1930-p06-prose.png",
                poll_interval=0.05,
                llm_factory=lambda _kw: FakeLLM(ref_dtypes),
                sampling_params_factory=lambda: object(),
                validate_weights=True,
                check_systemd_env=False,
                check_prompt_tokens=True,
                coordinator_fn=lambda d: ocr_pipeline.staged_manifest(
                    d, cache_root=d / "no-cache"
                ),
            )
            self.assertFalse((attempt / "batch/full").exists())
            corpus = tmp / "corpus"
            self._init_fake_corpus(corpus)
            imported = ocr_corpus_batch.import_batch(
                attempt, corpus, archive, "zero-retry"
            )
            self.assertEqual(imported["completed"], 4)
            self.assertEqual(imported["failed"], 0)
            self.assertEqual(imported["retries"], 0)

    def test_abort_propagation_and_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = dict(os.environ, PYTHONPATH=str(ROOT))

            # 1) Failing CPU child terminates GPU child cleanly.
            a1 = tmp / "abort-cpu"
            a1.mkdir()
            start = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "CPU worker exited"):
                ocr_run_batch.supervise_pipelined(
                    a1,
                    [sys.executable, "-c", "import sys; sys.exit(2)"],
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    env_cpu=env,
                    env_gpu=env,
                    poll_interval=0.05,
                    grace=2.0,
                )
            self.assertLess(time.monotonic() - start, 5.0)
            self.assertTrue((a1 / "stop.flag").is_file())

            # 2) Failing GPU child terminates CPU child cleanly.
            a2 = tmp / "abort-gpu"
            a2.mkdir()
            start = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "GPU worker exited"):
                ocr_run_batch.supervise_pipelined(
                    a2,
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    [sys.executable, "-c", "import sys; sys.exit(3)"],
                    env_cpu=env,
                    env_gpu=env,
                    poll_interval=0.05,
                    grace=2.0,
                )
            self.assertLess(time.monotonic() - start, 5.0)
            self.assertTrue((a2 / "stop.flag").is_file())

            # 3) Resource guard failure aborts both children.
            a3 = tmp / "abort-guard"
            a3.mkdir()
            start = time.monotonic()

            def trip():
                raise RuntimeError("guard tripped")

            with self.assertRaisesRegex(RuntimeError, "guard tripped"):
                ocr_run_batch.supervise_pipelined(
                    a3,
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    env_cpu=env,
                    env_gpu=env,
                    guard_fn=trip,
                    poll_interval=0.05,
                    grace=2.0,
                )
            self.assertLess(time.monotonic() - start, 5.0)
            self.assertTrue((a3 / "stop.flag").is_file())

            # 4) run() outside managed systemd parent refuses immediately.
            old_inv = os.environ.pop("INVOCATION_ID", None)
            try:
                with self.assertRaisesRegex(RuntimeError, "Managed systemd parent"):
                    ocr_run_batch.run(a3, "nonexistent-unit.service")
            finally:
                if old_inv is not None:
                    os.environ["INVOCATION_ID"] = old_inv

            # 5) Reused attempt directory refused by verify_attempt_ready().
            used = tmp / "used"
            (used / "batch").mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "already used"):
                ocr_run_batch.verify_attempt_ready(used)


if __name__ == "__main__":
    unittest.main()
