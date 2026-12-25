#!/usr/bin/env python3
"""Reusable edition selection and bounded chunk-publishing CPU preparation worker.

Top-level imports are stdlib-only so `prep` can run under the Pleias CPU venv
(`var/ocr100-v1/pleias-v1/venv/bin/python`) with CUDA_VISIBLE_DEVICES="".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
VAR = ROOT / "var"
B = VAR / "ocr100-v1"
ARCHIVE = ROOT.parent / "dof-pdf-archive"
CORPUS = ROOT.parent / "dof-ocr-corpus"
QUEUE_DB = VAR / "ocr-first-pass-v1/queue.sqlite"
MODEL_DIR = B / "native-v7/model"
PLEIAS_DIR = B / "pleias-v1"
ORIENT_DIR = B / "orientation-v1"
ALWAYS_EXCLUDED_EDITIONS = {"03031963-MAT", "03061963-MAT", "31081995-MAT"}

_ENGINE = None


def read_json(path: Path):
    return json.loads(path.read_bytes())


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write_json(path: Path, obj) -> None:
    """Atomically write or replace a JSON file via tempfile + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp_name = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
            tmp_name = tmp.name
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def publish_json(path: Path, obj) -> None:
    """Write an immutable JSON file once; on resume require exact byte equality."""
    data = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if path.is_symlink():
        raise ValueError(f"Unexpected output symlink: {path}")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Changed immutable artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def collect_exclusions(
    corpus_dir: Path | None = CORPUS,
    extra_selection_dirs: tuple[Path, ...] | list[Path] = (),
    *,
    include_defaults: bool = True,
) -> tuple[set[str], set[str]]:
    """Return (excluded_editions, excluded_pdf_sha256s)."""
    editions = set(ALWAYS_EXCLUDED_EDITIONS)
    sha256s: set[str] = set()

    if include_defaults:
        for pages_json in (
            B / "pages.json",
            B / "native-v1/holdout/pages.json",
            VAR / "dof-1930-1999/pages.json",
        ):
            if pages_json.is_file():
                for row in read_json(pages_json):
                    if "source_sha256" in row:
                        sha256s.add(row["source_sha256"])
                    if "source" in row:
                        editions.add(Path(row["source"]).stem)
        default_sel = B / "pipeline-1000-v1/selection.json"
        if default_sel.is_file():
            for ed in read_json(default_sel).get("editions", []):
                editions.add(ed["edition"])
                if "source_sha256" in ed:
                    sha256s.add(ed["source_sha256"])

    if corpus_dir is not None:
        pages_dir = Path(corpus_dir) / "pages"
        if pages_dir.is_dir():
            for year_dir in pages_dir.iterdir():
                if year_dir.is_dir():
                    for ed_dir in year_dir.iterdir():
                        if ed_dir.is_dir():
                            editions.add(ed_dir.name)

    for extra_dir in extra_selection_dirs:
        sel_path = Path(extra_dir) / "selection.json"
        if not sel_path.is_file():
            raise FileNotFoundError(f"Missing exclusion selection.json: {sel_path}")
        for ed in read_json(sel_path).get("editions", []):
            editions.add(ed["edition"])
            if "source_sha256" in ed:
                sha256s.add(ed["source_sha256"])

    return editions, sha256s


def _default_pin_paths(attempt_dir: Path) -> list[Path]:
    candidates = [
        attempt_dir / "selection.json",
        ROOT / "scripts/ocr_pipeline.py",
        ROOT / "scripts/ocr_route.py",
        ROOT / "scripts/ocr_phase1.py",
        ROOT / "scripts/ocr_prep_worker.py",
        ROOT / "scripts/ocr_gpu_worker.py",
        ROOT / "scripts/ocr_run_batch.py",
        MODEL_DIR / "prompt.txt",
        MODEL_DIR / "config.json",
        PLEIAS_DIR / "model-lock.json",
        B / "gpu-r1/control.py",
        ORIENT_DIR / "prepare.py",
    ]
    return [p for p in candidates if p.is_file()]


def _verify_edition_row(
    db: sqlite3.Connection,
    archive: Path,
    edition: str,
    path: str,
    digest: str,
    pages: int,
) -> dict:
    db_pages = db.execute(
        "SELECT page FROM pages WHERE edition=? ORDER BY page", (edition,)
    ).fetchall()
    if db_pages != [(i,) for i in range(1, pages + 1)]:
        raise ValueError(f"Non-contiguous page table for {edition}")
    pdf_path = (archive / path).resolve()
    if not pdf_path.is_relative_to(archive.resolve()):
        raise ValueError(f"PDF escapes archive root: {path}")
    actual_sha = sha256_file(pdf_path)
    if actual_sha != digest:
        raise ValueError(f"PDF SHA-256 mismatch for {edition}: {path}")
    return {
        "edition": edition,
        "source": path,
        "source_sha256": digest,
        "pages": pages,
    }


def select_editions(
    attempt_dir: Path,
    *,
    queue_db: Path = QUEUE_DB,
    archive: Path = ARCHIVE,
    corpus: Path | None = CORPUS,
    editions: list[str] | None = None,
    target_pages: int | None = None,
    seed: int = 20261224,
    per_decade: int = 3,
    quotas: list[int] | None = None,
    include_ves: bool = False,
    chunk_size: int = 100,
    exclude_dirs: tuple[Path, ...] | list[Path] = (),
    include_default_exclusions: bool = True,
    pin_paths: list[Path] | None = None,
) -> dict:
    """Select disjoint complete OCR editions from read-only queue.sqlite and write selection/plan."""
    attempt_dir = Path(attempt_dir).resolve()
    archive = Path(archive).resolve()
    if attempt_dir.is_symlink() or (attempt_dir.exists() and any(attempt_dir.iterdir())):
        raise ValueError(f"Expected a new or empty attempt directory: {attempt_dir}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    modes = sum([editions is not None, quotas is not None, target_pages is not None])
    if modes != 1:
        raise ValueError("Provide exactly one of editions, quotas, or target_pages")

    excluded_editions, excluded_shas = collect_exclusions(
        corpus, exclude_dirs, include_defaults=include_default_exclusions
    )

    db = sqlite3.connect(f"{Path(queue_db).resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT edition,path,sha256,pages FROM editions "
            "WHERE edition NOT IN (SELECT edition FROM pages WHERE route!='ocr') "
            "ORDER BY edition"
        ).fetchall()
        if not include_ves:
            rows = [r for r in rows if r[0].endswith("-MAT")]
        by_edition = {r[0]: r for r in rows}

        selected: list[dict] = []
        used_shas = set(excluded_shas)
        used_editions = set(excluded_editions)

        if editions is not None:
            for ed_name in editions:
                if ed_name in used_editions:
                    raise ValueError(f"Edition excluded or duplicate: {ed_name}")
                if ed_name not in by_edition:
                    raise ValueError(f"Edition not in all-OCR pool: {ed_name}")
                edition, path, digest, n = by_edition[ed_name]
                if digest in used_shas:
                    raise ValueError(f"Duplicate PDF SHA-256 excluded: {edition}")
                selected.append(
                    _verify_edition_row(db, archive, edition, path, digest, n)
                )
                used_shas.add(digest)
                used_editions.add(edition)

        elif quotas is not None:
            if len(quotas) != 7:
                raise ValueError("quotas must have 7 entries (1930s..1990s)")
            rng = random.Random(seed)
            for decade, target in enumerate(quotas, 193):
                if target == 0:
                    continue
                pool = [
                    r
                    for r in rows
                    if r[0][4:7] == str(decade)
                    and r[0] not in used_editions
                    and r[2] not in used_shas
                ]
                if len(pool) < per_decade:
                    raise ValueError(f"Insufficient pool for decade {decade}0s")
                for _ in range(100000):
                    group = rng.sample(pool, per_decade)
                    if (
                        sum(r[3] for r in group) == target
                        and len({r[0][4:8] for r in group}) == per_decade
                        and len({r[2] for r in group}) == per_decade
                    ):
                        break
                else:
                    raise ValueError(f"Could not satisfy quota {target} for {decade}0s")
                for edition, path, digest, n in sorted(group, key=lambda r: r[1]):
                    selected.append(
                        _verify_edition_row(db, archive, edition, path, digest, n)
                    )
                    used_shas.add(digest)
                    used_editions.add(edition)

        else:
            assert target_pages is not None and target_pages > 0
            rng = random.Random(seed)
            decades: dict[str, list[tuple]] = {}
            for r in rows:
                if r[0] in used_editions or r[2] in used_shas:
                    continue
                decades.setdefault(r[0][4:7], []).append(r)
            for pool in decades.values():
                rng.shuffle(pool)
            decade_keys = sorted(decades)
            if not decade_keys:
                raise ValueError("No eligible editions available")
            total = 0
            while total < target_pages:
                progress = False
                for dec in decade_keys:
                    pool = decades[dec]
                    # Prefer an edition that fits without overshooting; fall back only if empty selection.
                    pick_idx = None
                    for i, row in enumerate(pool):
                        if row[0] in used_editions or row[2] in used_shas:
                            continue
                        if total + row[3] <= target_pages:
                            pick_idx = i
                            break
                    if pick_idx is None:
                        continue
                    edition, path, digest, n = pool.pop(pick_idx)
                    selected.append(
                        _verify_edition_row(db, archive, edition, path, digest, n)
                    )
                    used_shas.add(digest)
                    used_editions.add(edition)
                    total += n
                    progress = True
                    if total >= target_pages:
                        break
                if not progress:
                    raise ValueError(
                        f"Could not reach target_pages={target_pages} with complete editions (reached {total})"
                    )
    finally:
        db.close()

    ordered_ids = [
        f"{ed['edition']}-p{num:04d}"
        for ed in selected
        for num in range(1, ed["pages"] + 1)
    ]
    chunks = [
        ordered_ids[i : i + chunk_size]
        for i in range(0, len(ordered_ids), chunk_size)
    ]
    selection = {
        "seed": seed,
        "chunk_size": chunk_size,
        "total_pages": len(ordered_ids),
        "include_ves": include_ves,
        "quotas": quotas,
        "target_pages": target_pages,
        "editions": selected,
        "chunks": chunks,
    }
    attempt_dir.mkdir(mode=0o700, exist_ok=True)
    publish_json(attempt_dir / "selection.json", selection)

    pins = _default_pin_paths(attempt_dir) if pin_paths is None else list(pin_paths)
    plan_map = {}
    for p in pins:
        p = Path(p).resolve()
        if p.is_file():
            rel = os.path.relpath(p, attempt_dir.parent)
            plan_map[rel] = sha256_file(p)
    publish_json(attempt_dir / "plan.json", plan_map)
    return selection


def init_pleias_worker(pleias_onnx_dir: str) -> None:
    global _ENGINE
    import cv2
    from pleias_ocr import PleiasOCR

    cv2.setNumThreads(1)
    _ENGINE = PleiasOCR(Path(pleias_onnx_dir), threads=1, device="cpu")


def render_page_pleias(task: dict) -> dict:
    import cv2
    import numpy as np
    from PIL import Image
    from pleias_ocr.det import orient_page

    orient_dir = task["orient_dir"]
    if orient_dir not in sys.path:
        sys.path.insert(0, orient_dir)
    from prepare import correction

    attempt_dir = Path(task["attempt_dir"])
    archive = Path(task["archive"])
    edition = task["edition"]
    num = task["page_num"]
    key = f"{edition['edition']}-p{num:04d}"
    dest = attempt_dir / "images" / key
    png = dest.with_suffix(".png")
    if png.exists():
        raise FileExistsError(f"Refusing to overwrite existing PNG: {png}")

    start = time.monotonic()
    subprocess.run(
        [
            "pdftoppm",
            "-f",
            str(num),
            "-l",
            str(num),
            "-r",
            "300",
            "-png",
            "-singlefile",
            str(archive / edition["source"]),
            str(dest),
        ],
        timeout=120,
        check=True,
    )
    rendered = time.monotonic()
    image_sha = sha256_file(png)
    result = _ENGINE.predict_file(str(png), include_furniture=True)
    raw = result["json"]["page"]
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    votes = []
    for n in range(4):
        pred, conf = orient_page(
            _ENGINE.orient_page, np.ascontiguousarray(np.rot90(gray, n))
        )
        votes.append(((-90 * (n + pred)) % 360, round(conf, 4)))
    angle, count = Counter(a for a, _ in votes).most_common(1)[0]
    screen = {
        "cached": (-raw.get("rotation", 0)) % 360,
        "votes": votes,
        "majority": angle if count >= 3 else None,
    }
    rotation = correction(screen)
    if rotation not in (0, 90, 180, 270):
        raise ValueError(f"Invalid rotation {rotation} for {key}")
    actual = png
    if rotation:
        actual = dest.with_name(f"{key}-cw{rotation}.png")
        with Image.open(png) as im:
            im.rotate(-rotation, expand=True).save(actual)
    (attempt_dir / "cpu" / f"{key}.md").write_bytes(result["markdown"].encode("utf-8"))
    page = {
        "id": key,
        "source": edition["source"],
        "source_sha256": edition["source_sha256"],
        "year": int(edition["edition"][4:8]),
        "page": num,
        "image_sha256": image_sha,
    }
    record = {
        "page": page,
        "clockwise": rotation,
        "screen": screen,
        "image": str(actual.relative_to(attempt_dir.parent)),
        "input_sha256": sha256_file(actual) if rotation else image_sha,
        "render_seconds": rendered - start,
        "screen_seconds": time.monotonic() - rendered,
    }
    publish_json(attempt_dir / "cpu" / f"{key}.json", record)
    return record


def verify_existing_and_quarantine(
    attempt_dir: Path, selection: dict
) -> tuple[dict[str, dict], list[list[tuple[dict, int]]]]:
    """Verify completed cpu/<id>.json records and move orphan PNGs to interrupted/."""
    images_dir = attempt_dir / "images"
    cpu_dir = attempt_dir / "cpu"
    image_root = attempt_dir.parent
    ed_map = {e["edition"]: e for e in selection["editions"]}

    done: dict[str, dict] = {}
    missing_by_chunk: list[list[tuple[dict, int]]] = []

    for page_ids in selection["chunks"]:
        chunk_missing: list[tuple[dict, int]] = []
        for key in page_ids:
            rec_path = cpu_dir / f"{key}.json"
            if not rec_path.is_file():
                edition_id, page_str = key.split("-p")
                # Preserve any orphan/partial PNGs from an interrupted attempt.
                for candidate in sorted(images_dir.glob(f"{key}*.png")):
                    if candidate.name == f"{key}.png" or candidate.name.startswith(
                        f"{key}-cw"
                    ):
                        quarantine = attempt_dir / "interrupted"
                        quarantine.mkdir(parents=True, exist_ok=True)
                        dest = quarantine / candidate.name
                        counter = 1
                        while dest.exists():
                            dest = quarantine / f"{candidate.stem}.{counter}.png"
                            counter += 1
                        shutil.move(str(candidate), str(dest))
                chunk_missing.append((ed_map[edition_id], int(page_str)))
                continue

            rec = read_json(rec_path)
            if rec["page"]["id"] != key:
                raise ValueError(f"Record ID mismatch: {rec_path}")
            orig_png = images_dir / f"{key}.png"
            if sha256_file(orig_png) != rec["page"]["image_sha256"]:
                raise ValueError(f"Original PNG hash mismatch: {orig_png}")
            actual_img = image_root / rec["image"]
            if sha256_file(actual_img) != rec["input_sha256"]:
                raise ValueError(f"Input image hash mismatch: {actual_img}")
            if not (cpu_dir / f"{key}.md").is_file():
                raise ValueError(f"Missing CPU markdown record: {key}.md")
            done[key] = rec
        missing_by_chunk.append(chunk_missing)
    return done, missing_by_chunk


def highest_done_chunk(chunks_dir: Path) -> int:
    done = -1
    for p in chunks_dir.glob("chunk-*.done"):
        stem = p.stem  # chunk-NNN
        try:
            idx = int(stem.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if idx > done:
            done = idx
    return done


def _detect_renderer_version() -> str:
    return subprocess.run(
        ["pdftoppm", "-v"], capture_output=True, text=True, check=True
    ).stderr


def run_prep(
    attempt_dir: Path,
    *,
    archive: Path = ARCHIVE,
    workers: int = 3,
    recycle: int = 90,
    max_ahead: int = 2,
    poll_interval: float = 0.25,
    check_cuda_env: bool = True,
    verify_pleias_lock: bool = True,
    pleias_dir: Path = PLEIAS_DIR,
    orient_dir: Path = ORIENT_DIR,
    worker_fn=None,
    renderer_version: str | None = None,
) -> dict:
    """Render and orientation-screen chunks with bounded worker recycling and backpressure."""
    attempt_dir = Path(attempt_dir).resolve()
    archive = Path(archive).resolve()
    chunks_dir = attempt_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    stop_flag = attempt_dir / "stop.flag"
    failed_marker = chunks_dir / "cpu.failed.json"
    if failed_marker.exists():
        failed_marker.unlink()

    try:
        if check_cuda_env and (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not __debug__):
            raise RuntimeError("CPU prep requires CUDA_VISIBLE_DEVICES='' and __debug__")
        if workers <= 0 or recycle <= 0 or max_ahead < 0:
            raise ValueError("Invalid workers/recycle/max_ahead configuration")

        selection = read_json(attempt_dir / "selection.json")
        for ed in selection["editions"]:
            pdf_path = (archive / ed["source"]).resolve()
            if not pdf_path.is_relative_to(archive):
                raise ValueError(f"PDF escapes archive: {ed['source']}")
            if sha256_file(pdf_path) != ed["source_sha256"]:
                raise ValueError(f"PDF SHA-256 mismatch: {ed['edition']}")

        if verify_pleias_lock:
            for item in read_json(pleias_dir / "model-lock.json")["files"]:
                if sha256_file(pleias_dir / item["file"]) != item["sha256"]:
                    raise ValueError(f"Pleias model hash mismatch: {item['file']}")

        (attempt_dir / "images").mkdir(exist_ok=True)
        (attempt_dir / "cpu").mkdir(exist_ok=True)

        start = time.monotonic()
        backpressure_wait = 0.0
        pool_recycles = 0
        done, missing_by_chunk = verify_existing_and_quarantine(attempt_dir, selection)
        if done:
            print(f"Resumed with {len(done)} verified CPU records", flush=True)

        for idx, page_ids in enumerate(selection["chunks"]):
            if stop_flag.exists():
                atomic_write_json(
                    chunks_dir / "cpu.aborted.json",
                    {"chunk": idx, "reason": "stop.flag"},
                )
                raise RuntimeError("Aborted by stop.flag")

            if max_ahead > 0:
                wait_start = time.monotonic()
                while idx >= highest_done_chunk(chunks_dir) + 1 + max_ahead:
                    if stop_flag.exists():
                        atomic_write_json(
                            chunks_dir / "cpu.aborted.json",
                            {"chunk": idx, "reason": "stop.flag"},
                        )
                        raise RuntimeError("Aborted by stop.flag")
                    time.sleep(poll_interval)
                backpressure_wait += time.monotonic() - wait_start

            chunk_missing = missing_by_chunk[idx]
            for offset in range(0, len(chunk_missing), recycle):
                sub = chunk_missing[offset : offset + recycle]
                tasks = [
                    {
                        "attempt_dir": str(attempt_dir),
                        "archive": str(archive),
                        "orient_dir": str(orient_dir),
                        "edition": ed,
                        "page_num": num,
                    }
                    for ed, num in sub
                ]
                pool_recycles += 1
                if worker_fn is not None:
                    for task in tasks:
                        if stop_flag.exists():
                            raise RuntimeError("Aborted by stop.flag")
                        row = worker_fn(task)
                        done[row["page"]["id"]] = row
                else:
                    with ProcessPoolExecutor(
                        max_workers=workers,
                        initializer=init_pleias_worker,
                        initargs=(str(pleias_dir / "onnx"),),
                    ) as pool:
                        for row in pool.map(render_page_pleias, tasks):
                            key = row["page"]["id"]
                            done[key] = row
                            if len(done) % 10 == 0 or row["clockwise"]:
                                print(
                                    f"CPU {len(done)}/{selection['total_pages']} "
                                    f"{key} cw={row['clockwise']} "
                                    f"{time.monotonic() - start:.1f}s",
                                    flush=True,
                                )

            chunk_records = {pid: done[pid] for pid in page_ids}
            ready_path = chunks_dir / f"chunk-{idx:03d}.ready.json"
            publish_json(ready_path, chunk_records)
            print(
                f"Published {ready_path.name} ({len(chunk_records)} pages)", flush=True
            )

        ordered = {
            pid: done[pid] for page_ids in selection["chunks"] for pid in page_ids
        }
        if len(ordered) != selection["total_pages"]:
            raise ValueError(
                f"Incomplete preparation: {len(ordered)} != {selection['total_pages']}"
            )
        total_seconds = time.monotonic() - start
        publish_json(attempt_dir / "inputs.json", ordered)
        summary = {
            "seconds": total_seconds,
            "active_seconds": max(0.0, total_seconds - backpressure_wait),
            "backpressure_wait_seconds": backpressure_wait,
            "workers": workers,
            "recycle": recycle,
            "max_ahead": max_ahead,
            "pool_recycles": pool_recycles,
            "rotations": dict(Counter(str(r["clockwise"]) for r in ordered.values())),
            "renderer": (
                renderer_version
                if renderer_version is not None
                else _detect_renderer_version()
            ),
        }
        if (attempt_dir / "preparation.json").is_file():
            prev = read_json(attempt_dir / "preparation.json")
            summary["seconds"] = prev.get("seconds", 0.0) + total_seconds
            summary["previous_runs"] = prev.get("previous_runs", 0) + 1
        atomic_write_json(attempt_dir / "preparation.json", summary)
        return summary
    except Exception as exc:
        atomic_write_json(
            failed_marker,
            {"error": f"{type(exc).__name__}: {exc}", "timestamp": time.time()},
        )
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select", help="Select disjoint editions from queue.sqlite")
    p_sel.add_argument("attempt_dir", type=Path)
    p_sel.add_argument("--queue-db", type=Path, default=QUEUE_DB)
    p_sel.add_argument("--archive", type=Path, default=ARCHIVE)
    p_sel.add_argument("--corpus", type=Path, default=CORPUS)
    p_sel.add_argument("--editions", nargs="+")
    p_sel.add_argument("--target-pages", type=int)
    p_sel.add_argument("--quotas", nargs=7, type=int)
    p_sel.add_argument("--per-decade", type=int, default=3)
    p_sel.add_argument("--seed", type=int, default=20261224)
    p_sel.add_argument("--include-ves", action="store_true")
    p_sel.add_argument("--chunk-size", type=int, default=100)
    p_sel.add_argument("--exclude-dir", type=Path, action="append", default=[])

    p_prep = sub.add_parser("prep", help="Render and screen chunks with backpressure")
    p_prep.add_argument("attempt_dir", type=Path)
    p_prep.add_argument("--archive", type=Path, default=ARCHIVE)
    p_prep.add_argument("--workers", type=int, default=3)
    p_prep.add_argument("--recycle", type=int, default=90)
    p_prep.add_argument("--max-ahead", type=int, default=2)
    p_prep.add_argument("--poll-interval", type=float, default=0.25)

    args = parser.parse_args(argv)
    if args.cmd == "select":
        sel = select_editions(
            args.attempt_dir,
            queue_db=args.queue_db,
            archive=args.archive,
            corpus=args.corpus,
            editions=args.editions,
            target_pages=args.target_pages,
            quotas=args.quotas,
            per_decade=args.per_decade,
            seed=args.seed,
            include_ves=args.include_ves,
            chunk_size=args.chunk_size,
            exclude_dirs=args.exclude_dir,
        )
        print(
            f"Selected {len(sel['editions'])} editions, "
            f"{sel['total_pages']} pages, {len(sel['chunks'])} chunks"
        )
    else:
        print(
            json.dumps(
                run_prep(
                    args.attempt_dir,
                    archive=args.archive,
                    workers=args.workers,
                    recycle=args.recycle,
                    max_ahead=args.max_ahead,
                    poll_interval=args.poll_interval,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
