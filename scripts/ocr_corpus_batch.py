#!/usr/bin/env python3
"""Import an immutable OCR pilot batch into the separate corpus Git repository.

Primary Markdown is committed byte-identically; failed primary output and retry
candidates live under attempts/ so pages/ never presents a failed or unapproved
rerun as an accepted extraction. Never touches untracked source.json receipts.
"""

import argparse
import fcntl
import hashlib
import json
import re
import sqlite3
import subprocess
from pathlib import Path

from scripts.ocr_agentic_review import PRICE, hosted_text
from scripts.ocr_benchmark import sha256

ID_RE = re.compile(r"(\d{8}-(?:MAT|VES))-p(\d{4})")


def git(corpus, *args):
    return subprocess.check_output(["git", "-C", str(corpus), *args], text=True).strip()


def load_attempt(directory):
    response_path = directory / "response.json"
    response = json.loads(response_path.read_text())
    raw = response["text"].encode("utf-8")
    page_path = directory / "page.md"
    rejected = response.get("rejected")
    if rejected:
        if page_path.exists():
            raise ValueError(f"Rejected response has page.md: {directory}")
        return response, raw, False
    page_bytes = page_path.read_bytes()
    if page_bytes != raw or response["finish"] != "stop":
        raise ValueError(f"Draft is not the exact stopped model text: {directory}")
    return response, raw, True


def build(pilot, corpus, archive, attempt_id):
    pilot, corpus, archive = pilot.resolve(), corpus.resolve(), archive.resolve()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", attempt_id):
        raise ValueError("Invalid attempt id")
    rows = json.loads((pilot / "inputs.json").read_text())
    batch = pilot / "batch"
    provenance_meta = json.loads((batch / "provenance.json").read_text())
    prep = json.loads((pilot / "preparation.json").read_text())
    engine = json.loads((pilot / "engine.json").read_text())
    primary_settings_path = batch / "primary" / "settings.json"
    settings_hash = sha256(primary_settings_path)
    if settings_hash != provenance_meta["spark"]["settings"]:
        raise ValueError("Primary settings hash mismatch")

    reports = {}
    for path in batch.glob("*-p*.json"):
        match = ID_RE.fullmatch(path.stem)
        if not match:
            continue
        report = json.loads(path.read_text())
        number, year = int(match.group(2)), match.group(1)[4:8]
        page = report["page"]
        if (page["id"], page["year"], page["page"]) != (path.stem, int(year), number):
            raise ValueError(f"Report identity mismatch: {path}")
        row = rows[path.stem]
        if row["input_sha256"] != report["input_sha256"]:
            raise ValueError(f"Input hash mismatch: {path.stem}")
        image = Path(row["image"])
        if not image.is_absolute():
            image = (pilot.parent / image).resolve()
        if sha256(image) != row["input_sha256"]:
            raise ValueError(f"Input image changed: {path.stem}")
        pdf = archive / page["source"]
        if sha256(pdf) != page["source_sha256"]:
            raise ValueError(f"Source PDF changed: {pdf}")
        response_path = batch / "primary" / path.stem / "response.json"
        if sha256(response_path) != report["response_sha256"]:
            raise ValueError(f"Primary response changed: {path.stem}")
        reports[path.stem] = (report, row)
    if not reports or len(reports) != len(rows):
        raise ValueError(f"Report/inventory mismatch: {len(reports)} reports, {len(rows)} inputs")

    files1, files2, anchors = {}, {}, {}
    completed = 0
    for pid in sorted(reports):
        report, row = reports[pid]
        _, number_s = ID_RE.fullmatch(pid).groups()
        edition_id = ID_RE.fullmatch(pid).group(1)
        year, number = edition_id[4:8], int(number_s)
        page_rel = Path("pages") / year / edition_id / f"p{number:04d}.md"
        prov_rel = Path("provenance") / year / edition_id / f"p{number:04d}.json"
        anchor_rel = Path("extractions") / year / edition_id / f"p{number:04d}.json"
        response, raw, ok = load_attempt(batch / "primary" / pid)
        if response["input_sha256"] != row["input_sha256"] or response["clockwise"] != row["clockwise"]:
            raise ValueError(f"Response input identity mismatch: {pid}")
        source = {
            "edition_id": edition_id,
            "year": int(year),
            "page": int(number),
            "path": report["page"]["source"],
            "pdf_sha256": report["page"]["source_sha256"],
            "url": f"https://diariooficial.gob.mx/abrirPDF.php?archivo={edition_id}.pdf&anio={year}&repo=repositorio/",
        }
        image_path = Path(row["image"])
        if image_path.is_absolute():
            try:
                image_label = str(image_path.resolve().relative_to(pilot.parent.resolve()))
            except ValueError:
                image_label = image_path.name
        else:
            image_label = str(image_path)
        input_info = {
            "image": image_label,
            "rendered_sha256": report["page"]["image_sha256"],
            "input_sha256": row["input_sha256"],
            "clockwise": row["clockwise"],
            "dpi": 300,
            "renderer": "pdftoppm (Poppler 24.02.0) -r 300 -png -singlefile",
            "renderer_version": prep["renderer"].splitlines()[0],
        }
        extraction = {
            "engine": "OCRia-1 native MLP FP8 K3 C32",
            "model_repository": "llamaindex/OCRia-1",
            "model_revision": "489f5fa8f63858545368b9aff44256bbea6e46bc",
            "prompt_sha256": provenance_meta["spark"]["prompt"],
            "settings_sha256": settings_hash,
            "dtype_manifest_sha256": provenance_meta["spark"]["dtype_manifest"],
            "response_sha256": report["response_sha256"],
            "output_sha256": hashlib.sha256(raw).hexdigest(),
            "finish_reason": response["finish"],
            "tokens": response["tokens"],
            "rejected": response.get("rejected"),
            "mm_processor_kwargs": engine.get("mm_processor_kwargs", {"images_kwargs": {"size": {"shortest_edge": 65536, "longest_edge": 4096 * 1024}}}),
        }
        review = {k: report[k] for k in ("state", "level", "priority", "flags", "reasons", "counts", "findings", "retry") if k in report}
        record = {
            "source": source,
            "input": input_info,
            "extraction": extraction,
            "review": review,
            "attempt": attempt_id,
            "plan_sha256": sha256(pilot / "plan.json"),
            "human_review": "pending",
            "quality_verified": False,
            "training_eligible": False,
        }
        files1[prov_rel] = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()
        if ok:
            files1[page_rel] = raw
            anchors[anchor_rel] = (page_rel, extraction["output_sha256"])
            completed += 1
        else:
            raw_rel = Path("attempts") / attempt_id / "primary" / f"{pid}.txt"
            files1[raw_rel] = raw
            record["failed_artifact"] = str(raw_rel)

    full_dir = batch / "full"
    for directory in sorted(full_dir.iterdir()) if full_dir.is_dir() else ():
        if not directory.is_dir():
            continue
        pid = directory.name
        if pid not in reports:
            raise ValueError(f"Retry for unrequested page: {pid}")
        response, raw, ok = load_attempt(directory)
        candidate = Path("attempts") / attempt_id / "full" / f"{pid}{'.md' if ok else '.txt'}"
        files2[candidate] = raw
        record = {
            "page_id": pid,
            "kind": "full-resolution-retry-candidate",
            "promoted": False,
            "artifact": str(candidate),
            "output_sha256": hashlib.sha256(raw).hexdigest(),
            "response_sha256": sha256(directory / "response.json"),
            "finish_reason": response["finish"],
            "tokens": response["tokens"],
            "rejected": response.get("rejected"),
            "settings_sha256": sha256(batch / "full" / "settings.json"),
            "input_sha256": reports[pid][1]["input_sha256"],
            "human_review": "pending",
            "training_eligible": False,
        }
        files2[Path("attempts") / attempt_id / "full" / f"{pid}.json"] = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()

    for rel in list(files1) + list(files2) + list(anchors):
        target = corpus / rel
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Existing corpus path preserved: {rel}")
    return {
        "attempt_id": attempt_id,
        "files1": files1,
        "files2": files2,
        "anchors": anchors,
        "completed": completed,
        "failed": len(reports) - completed,
        "retries": len(files2) // 2,
    }


def commit_files(corpus, files, message):
    paths = sorted(files)
    for rel, content in files.items():
        path = corpus / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(content)
    str_paths = [str(p) for p in paths]
    for start in range(0, len(str_paths), 200):
        git(corpus, "add", "--", *str_paths[start:start + 200])
    git(corpus, "commit", "--only", "-m", message, "--", *str_paths)
    return git(corpus, "rev-parse", "HEAD")


def import_batch(pilot, corpus, archive, attempt_id, dry_run=False):
    corpus = corpus.resolve()
    plan = build(pilot, corpus, archive, attempt_id)
    if dry_run:
        return {k: plan[k] for k in ("completed", "failed", "retries")}
    with (corpus / ".git" / "ocr-promotion.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if git(corpus, "diff", "--cached", "--name-only"):
            raise RuntimeError("User-staged changes exist; refusing commit")
        commit1 = commit_files(
            corpus, plan["files1"],
            f"Extract unreviewed primary OCR {plan['attempt_id']} ({plan['completed']} pages, {plan['failed']} failed)",
        )
        commit2 = None
        if plan["files2"]:
            commit2 = commit_files(
                corpus, plan["files2"],
                f"Preserve separate full-resolution retry candidates {plan['attempt_id']}",
            )
        anchor_files = {
            rel: (json.dumps({
                "extraction_commit": commit1,
                "markdown": str(page_rel),
                "raw_sha256": digest,
                "human_review": "pending",
                "training_eligible": False,
            }, indent=2) + "\n").encode()
            for rel, (page_rel, digest) in plan["anchors"].items()
        }
        anchor_files[Path("extractions") / "batches" / f"{plan['attempt_id']}.json"] = (
            json.dumps({
                "extraction_commit": commit1,
                "retry_candidates_commit": commit2,
                "attempted": plan["completed"] + plan["failed"],
                "primary_pages": plan["completed"],
                "failed_primary": plan["failed"],
                "retry_candidates": plan["retries"],
                "promoted_retries": 0,
                "human_review": "pending",
                "training_eligible": False,
            }, indent=2) + "\n"
        ).encode()
        commit3 = commit_files(corpus, anchor_files, f"Anchor extraction revision {plan['attempt_id']}")
        return {"extraction_commit": commit1, "retry_commit": commit2, "anchor_commit": commit3,
                "completed": plan["completed"], "failed": plan["failed"], "retries": plan["retries"]}


def import_agentic(agentic_dir, corpus, attempt_id, dry_run=False):
    """Archive completed Agentic second-opinion candidates under attempts/ without touching pages/."""
    agentic_dir, corpus = agentic_dir.resolve(), corpus.resolve()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", attempt_id):
        raise ValueError("Invalid attempt id")
    manifest = json.loads((agentic_dir / "manifest.json").read_text())
    ledger = agentic_dir / "ledger.sqlite"
    db = sqlite3.connect(f"{ledger.as_uri()}?mode=ro", uri=True)
    try:
        rows = db.execute(
            "SELECT id,image,digest,risk,reason,state,reserved,charged,job,response "
            "FROM queue ORDER BY id"
        ).fetchall()
    finally:
        db.close()
    if not rows:
        raise ValueError("No rows in Agentic ledger")
    total_reserved = sum(r[6] for r in rows)
    if total_reserved != 0:
        raise ValueError(f"Outstanding reserved credits in ledger: {total_reserved}")

    files = {}
    total_charged = 0
    for pid, _rel_image, digest, _risk, _reason, state, _res, charged, job_id, raw_blob in rows:
        if state != "done" or charged != PRICE:
            raise ValueError(f"Row not finalized at expected price: {pid} state={state} charged={charged}")
        match = ID_RE.fullmatch(pid)
        if not match:
            raise ValueError(f"Invalid page id: {pid}")
        edition_id, number_s = match.groups()
        year, number = edition_id[4:8], int(number_s)
        prov_path = corpus / "provenance" / year / edition_id / f"p{number:04d}.json"
        if not prov_path.is_file():
            raise FileNotFoundError(f"Missing corpus provenance: {prov_path}")
        prov = json.loads(prov_path.read_text())
        if prov["input"]["input_sha256"] != digest:
            raise ValueError(f"Input digest mismatch for {pid}")
        if not isinstance(raw_blob, (bytes, bytearray)):
            raise ValueError(f"Missing raw response bytes for {pid}")
        raw_bytes = bytes(raw_blob)
        text = hosted_text(json.loads(raw_bytes))
        encoded = text.encode("utf-8")
        md_path = agentic_dir / f"{pid}.md"
        if md_path.read_bytes() != encoded:
            raise ValueError(f"Extracted Markdown mismatch for {pid}")
        md_rel = Path("attempts") / attempt_id / "agentic" / f"{pid}.md"
        meta_rel = Path("attempts") / attempt_id / "agentic" / f"{pid}.json"
        files[md_rel] = encoded
        files[meta_rel] = (
            json.dumps(
                {
                    "page_id": pid,
                    "kind": "agentic-second-opinion-candidate",
                    "promoted": False,
                    "artifact": str(md_rel),
                    "output_sha256": hashlib.sha256(encoded).hexdigest(),
                    "response_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "provider": "llamaparse",
                    "tier": "agentic",
                    "job_id": job_id,
                    "credits": charged,
                    "input_sha256": digest,
                    "human_review": "pending",
                    "training_eligible": False,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode()
        total_charged += charged

    anchor_rel = Path("extractions") / "batches" / f"{attempt_id}-agentic.json"
    for rel in list(files) + [anchor_rel]:
        target = corpus / rel
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Existing corpus path preserved: {rel}")
    if dry_run:
        return {"attempt_id": attempt_id, "candidates": len(rows), "credits_charged": total_charged}

    with (corpus / ".git" / "ocr-promotion.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if git(corpus, "diff", "--cached", "--name-only"):
            raise RuntimeError("User-staged changes exist; refusing commit")
        commit1 = commit_files(
            corpus,
            files,
            f"Preserve separate Agentic second-opinion candidates {attempt_id} ({len(rows)} pages)",
        )
        anchor_content = (
            json.dumps(
                {
                    "candidates_commit": commit1,
                    "attempt_id": attempt_id,
                    "candidates": len(rows),
                    "promoted": 0,
                    "credits_charged": total_charged,
                    "excluded": manifest.get("excluded", []),
                    "human_review": "pending",
                    "training_eligible": False,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        ).encode()
        commit2 = commit_files(
            corpus,
            {anchor_rel: anchor_content},
            f"Anchor Agentic candidates {attempt_id}",
        )
        return {
            "candidates_commit": commit1,
            "anchor_commit": commit2,
            "candidates": len(rows),
            "credits_charged": total_charged,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path, nargs="?")
    parser.add_argument("--agentic", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("../dof-ocr-corpus"))
    parser.add_argument("--archive", type=Path, default=Path("../dof-pdf-archive"))
    parser.add_argument("--attempt-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if bool(args.pilot) == bool(args.agentic):
        parser.error("Provide exactly one of pilot or --agentic")
    if args.agentic:
        if not args.attempt_id:
            parser.error("--attempt-id is required with --agentic")
        print(import_agentic(args.agentic, args.corpus, args.attempt_id, args.dry_run))
    else:
        print(import_batch(args.pilot, args.corpus, args.archive, args.attempt_id or args.pilot.name, args.dry_run))


if __name__ == "__main__":
    main()
