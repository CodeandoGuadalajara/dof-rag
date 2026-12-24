#!/usr/bin/env python3
"""Prepare tiny resumable OCR attempts and explicitly promote first-pass Git text.

No GPU launch here. Run prepared plan through the guarded coexistence probe or
an approved isolated lifecycle. Repeated preparation resumes identical inputs;
different model outputs require a new attempt directory. Never replace pages.
"""

import argparse
import json
import re
import sqlite3
import subprocess
from collections import Counter
from pathlib import Path

from scripts.analyze_native_tables import parse_output
from scripts.ocr_benchmark import ROOT, sha256
from scripts.run_native_table_pilot import model_config


def write_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(content)


def repeated_passage(text):
    """Flag a second non-overlapping passage, even across changed line breaks."""
    words = re.findall(r"\w+", re.sub(r"<[^>\n]+>", " ", text).casefold())
    width = 64
    first = {}
    for start in range(len(words) - width + 1):
        phrase = tuple(words[start:start + width])
        if start - first.setdefault(phrase, start) >= width:
            return True
    return False


def validation(text, finish_reason):
    parsed = parse_output(text)
    errors = list(parsed["html_errors"])
    if finish_reason != "stop":
        errors.append("generation did not finish with stop")
    if not text.strip():
        errors.append("empty output")
    for table in parsed["tables"]:
        errors.extend(table["errors"])
        if table["uncovered_grid_slots"]:
            errors.append("inconsistent table grid coverage")
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 40]
    if lines and Counter(lines).most_common(1)[0][1] >= 8:
        errors.append("repetitive output")
    # Legal boilerplate can legitimately repeat; request review without rejecting the page.
    flags = ["repeated 64-word passage; verify against scan"] if repeated_passage(text) else []
    return {"errors": errors, "review_flags": flags, "tables": len(parsed["tables"]), "human_review": "pending",
            "quality_verified": False, "training_eligible": False}


def prepare(db_path, archive, destination, edition_id, page):
    if not re.fullmatch(r"\d{8}-(MAT|VES)", edition_id) or page < 1:
        raise ValueError("Invalid edition/page")
    db = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    row = db.execute("SELECT * FROM downloads WHERE id=? AND status='downloaded'", (edition_id,)).fetchone()
    db.close()
    if row is None or page > row["pages"]:
        raise ValueError("Page is not in a validated downloaded PDF")
    source = archive / row["path"]
    if sha256(source) != row["sha256"]:
        raise ValueError("PDF no longer matches receipt")
    plan_path = destination / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        identity = plan.get("corpus_source", {})
        if identity.get("edition_id") != edition_id or identity.get("page") != page or identity.get("pdf_sha256") != row["sha256"]:
            raise ValueError("Attempt already belongs to another page/source")
        item = plan["inputs"][0]
        if sha256(Path(item["image"])) != item["image_sha256"]:
            raise ValueError("Prepared image changed")
        return plan
    destination.mkdir(parents=True, exist_ok=False)
    image = destination / "page.png"
    args = ["pdftoppm", "-f", str(page), "-l", str(page), "-r", "150", "-png", "-singlefile", str(source.resolve()), str(image.with_suffix(""))]
    subprocess.run(args, check=True, capture_output=True, timeout=120)
    lock, model, prompt = model_config(ROOT / "var/ocr-benchmark", "document_markdown")
    plan = {"inputs": [{"id": f"{edition_id}-p{page:04d}", "image": str(image.resolve()),
                         "image_sha256": sha256(image), "scope": "whole page"}],
            "configs": {"document_markdown": {"repository": lock["repository"], "revision": lock["revision"],
                                               "model": str(model.resolve()), "prompt": prompt}},
            "generation": {"max_tokens": 8192, "temperature": 0.0, "seed": 1234},
            "families": ["ovis"], "modes": ["document_markdown"], "record_events": True, "resume_completed": True,
            "runtime_settings": {"gpu_memory_utilization": .1, "kv_cache_memory_bytes": 1024**3,
                                 "max_num_seqs": 1, "max_num_batched_tokens": 2048, "enforce_eager": True},
            "corpus_source": {"edition_id": edition_id, "year": row["date"][:4], "page": page,
                              "pdf": str(source.resolve()), "pdf_sha256": row["sha256"], "url": row["url"],
                              "renderer_command": args, "renderer_version": subprocess.run(
                                  ["pdftoppm", "-v"], capture_output=True, check=True, text=True).stderr.strip()}}
    write_new(plan_path, (json.dumps(plan, indent=2) + "\n").encode())
    return plan


def promote(destination, corpus):
    """Only new, format-valid candidates. Never read/write legacy UI decisions."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(corpus), *args], text=True).strip()

    import fcntl

    with (corpus / ".git/ocr-promotion.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if git("diff", "--cached", "--name-only"):
            raise RuntimeError("User-staged changes exist; refusing commit")
        plan = json.loads((destination / "plan.json").read_text())
        source = plan["corpus_source"]
        item = plan["inputs"][0]
        edition = source["edition_id"]
        year = source["year"]
        page = source["page"]
        if not re.fullmatch(r"\d{8}-(MAT|VES)", edition) or not re.fullmatch(r"\d{4}", year) or type(page) is not int or page < 1:
            raise ValueError("Invalid corpus path identity")
        if sha256(Path(source["pdf"])) != source["pdf_sha256"] or sha256(Path(item["image"])) != item["image_sha256"]:
            raise ValueError("Source/image changed")
        base = destination / "document_markdown" / item["id"]
        raw = base.with_suffix(".txt")
        metadata = json.loads(base.with_suffix(".json").read_text())
        if sha256(raw) != metadata["raw_sha256"] or metadata["image_sha256"] != item["image_sha256"]:
            raise ValueError("Output provenance hash mismatch")
        config = plan["configs"]["document_markdown"]
        for key in ("repository", "revision", "prompt"):
            if metadata[key] != config[key]:
                raise ValueError("Output model/prompt differs from plan")
        if metadata["generation"] != plan["generation"] or metadata["runtime_settings"] != plan["runtime_settings"]:
            raise ValueError("Output settings differ from plan")
        check = validation(raw.read_text(), metadata["finish_reason"])
        if check["errors"]:
            raise ValueError(f"Output quarantined for review: {check['errors']}")
        paths = [Path("pages") / year / edition / f"p{page:04d}.md",
                 Path("provenance") / year / edition / f"p{page:04d}.json"]
        if any((corpus / path).exists() for path in paths):
            raise FileExistsError("Existing page/provenance preserved. Rerun requires separate ref and explicit comparison.")
        anchor = Path("extractions") / year / edition / f"p{page:04d}.json"
        if (corpus / anchor).exists():
            raise FileExistsError("Existing extraction anchor preserved")
        write_new(corpus / paths[0], raw.read_bytes())
        record = {"source": source, "input": item, "extraction": metadata, "validation": check,
                  "attempt": str(destination.resolve()), "plan_sha256": sha256(destination / "plan.json"),
                  "implementation_sha256": {path.name: sha256(path) for path in
                                            sorted((destination / "implementation").glob("*.py"))}}
        write_new(corpus / paths[1], (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode())
        git("add", "--", *map(str, paths))
        git("commit", "--only", "-m", f"Extract unreviewed OCR {edition} page {page}", "--", *map(str, paths))
        extraction_commit = git("rev-parse", "HEAD")
        write_new(corpus / anchor, (json.dumps({"extraction_commit": extraction_commit,
                  "markdown": str(paths[0]), "raw_sha256": metadata["raw_sha256"], "human_review": "pending",
                  "training_eligible": False}, indent=2) + "\n").encode())
        git("add", "--", str(anchor))
        git("commit", "--only", "-m", f"Anchor extraction revision {edition} page {page}", "--", str(anchor))
        return extraction_commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "promote"])
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--edition")
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--db", type=Path, default=ROOT / "var/ocr-download-2026-11-18.sqlite")
    parser.add_argument("--archive", type=Path, default=ROOT.parent / "dof-pdf-archive")
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "dof-ocr-corpus")
    args = parser.parse_args()
    if args.action == "prepare":
        if not args.edition:
            parser.error("--edition is required")
        prepare(args.db, args.archive, args.destination.resolve(), args.edition, args.page)
    else:
        print(promote(args.destination.resolve(), args.corpus.resolve()))


if __name__ == "__main__":
    main()
