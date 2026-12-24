#!/usr/bin/env python3
"""Prepare and run the isolated historical-DOF OCR benchmark."""

import argparse
import difflib
import hashlib
import json
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text):
    lines = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip("\n") + "\n"


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def save_result(output_root, system, page_id, text, metadata):
    base = output_root / "outputs" / system
    atomic_write(base / "raw" / f"{page_id}.txt", text)
    atomic_write(base / "normalized" / f"{page_id}.txt", normalize(text))
    atomic_write(base / "raw" / f"{page_id}.json", json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    pages = manifest["selection"]["pages"]
    expected = 54 if manifest["benchmark"].endswith("-54") else 18
    assert len(pages) == expected, f"The manifest must contain exactly {expected} pages"
    assert len({page["id"] for page in pages}) == expected, "Page IDs must be unique"
    for year in {page["year"] for page in pages}:
        assert {page["kind"] for page in pages if page["year"] == year} == {"prose", "difficult"}
    return manifest


def prepare(manifest_path, output_root):
    manifest = load_manifest(manifest_path)
    records = []
    for page in manifest["selection"]["pages"]:
        source = ROOT / "dof-ocr-sample" / page["source"]
        if sha256(source) != page["source_sha256"]:
            raise RuntimeError(f"Source hash mismatch: {source}")
        image = output_root / "images" / f"{page['id']}.png"
        metadata = image.with_suffix(".json")
        if not image.exists():
            image.parent.mkdir(parents=True, exist_ok=True)
            command = [
                "pdftoppm", "-f", str(page["page"]), "-l", str(page["page"]),
                *manifest["rendering"]["arguments"], str(source), str(image.with_suffix("")),
            ]
            subprocess.run(command, check=True)
        record = {**page, "image": str(image.relative_to(output_root)), "image_sha256": sha256(image)}
        atomic_write(metadata, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        records.append(record)
        print(f"prepared {page['id']}")
    atomic_write(output_root / "images" / "SHA256SUMS", "".join(f"{r['image_sha256']}  {Path(r['image']).name}\n" for r in records))


def baseline(manifest_path, output_root):
    manifest = load_manifest(manifest_path)
    for page in manifest["selection"]["pages"]:
        source = ROOT / "dof-ocr-sample" / page["source"]
        if sha256(source) != page["source_sha256"]:
            raise RuntimeError(f"Source hash mismatch: {source}")
        raw = output_root / "outputs" / "hidden-ocr" / "raw" / f"{page['id']}.txt"
        normalized = output_root / "outputs" / "hidden-ocr" / "normalized" / f"{page['id']}.txt"
        metadata = raw.with_suffix(".json")
        if not raw.exists():
            command = [
                "pdftotext", "-f", str(page["page"]), "-l", str(page["page"]),
                *manifest["hidden_ocr_baseline"]["arguments"], str(source), "-",
            ]
            result = subprocess.run(command, check=True, capture_output=True)
            atomic_write(raw, result.stdout.decode("utf-8"))
        atomic_write(normalized, normalize(raw.read_text(encoding="utf-8")))
        atomic_write(metadata, json.dumps({
            "system": "hidden-ocr", "page_id": page["id"], "source_sha256": page["source_sha256"],
            "raw_sha256": sha256(raw), "resumed": metadata.exists(),
        }, indent=2) + "\n")
        print(f"extracted {page['id']}")


def edit_distance(reference, hypothesis):
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def scoring_text(text):
    return " ".join(normalize(text).split())


def ordered_occurrences(haystack, needles):
    positions = [haystack.find(scoring_text(needle)) for needle in needles]
    present = [position for position in positions if position >= 0]
    inversions = sum(a > b for a, b in zip(present, present[1:]))
    return positions, inversions


def score_page(gold, hypothesis, annotation):
    reference = scoring_text(gold)
    actual = scoring_text(hypothesis)
    reference_words = reference.split()
    actual_words = actual.split()
    matcher = difflib.SequenceMatcher(a=reference_words, b=actual_words, autojunk=False)
    omitted = sum(i2 - i1 for tag, i1, i2, _, _ in matcher.get_opcodes() if tag in {"delete", "replace"})
    invented = sum(j2 - j1 for tag, _, _, j1, j2 in matcher.get_opcodes() if tag in {"insert", "replace"})
    identifiers = annotation.get("exact_identifiers", [])
    identifier_positions, identifier_inversions = ordered_occurrences(actual, identifiers)
    cells = annotation.get("table_cells", [])
    cell_positions, cell_inversions = ordered_occurrences(actual, cells)
    anchors = annotation.get("reading_order_anchors", [])
    anchor_positions, anchor_inversions = ordered_occurrences(actual, anchors)
    return {
        "reference_characters": len(reference),
        "character_errors": edit_distance(reference, actual),
        "cer": edit_distance(reference, actual) / max(1, len(reference)),
        "reference_words": len(reference_words),
        "word_errors": edit_distance(reference_words, actual_words),
        "wer": edit_distance(reference_words, actual_words) / max(1, len(reference_words)),
        "omitted_words": omitted,
        "invented_words": invented,
        "exact_identifiers_total": len(identifiers),
        "exact_identifiers_matched": sum(position >= 0 for position in identifier_positions),
        "identifier_order_inversions": identifier_inversions,
        "table_cells_total": len(cells),
        "table_cells_matched": sum(position >= 0 for position in cell_positions),
        "table_cell_order_inversions": cell_inversions,
        "reading_order_anchors_total": len(anchors),
        "reading_order_anchors_matched": sum(position >= 0 for position in anchor_positions),
        "reading_order_inversions": anchor_inversions,
    }


def score(manifest_path, output_root, system):
    manifest = load_manifest(manifest_path)
    pages = []
    for page in manifest["selection"]["pages"]:
        gold_path = output_root / "gold" / f"{page['id']}.txt"
        annotation_path = gold_path.with_suffix(".json")
        hypothesis_path = output_root / "outputs" / system / "normalized" / f"{page['id']}.txt"
        if not gold_path.exists() or not annotation_path.exists():
            raise RuntimeError(f"Gold transcription or annotation missing: {page['id']}")
        if not hypothesis_path.exists():
            raise RuntimeError(f"Normalized output missing: {system}/{page['id']}")
        result = score_page(
            gold_path.read_text(encoding="utf-8"), hypothesis_path.read_text(encoding="utf-8"),
            json.loads(annotation_path.read_text(encoding="utf-8")),
        )
        pages.append({"page_id": page["id"], "year": page["year"], "kind": page["kind"], **result})
    groups = defaultdict(list)
    for page in pages:
        groups[str(page["year"])].append(page)
        groups["all"].append(page)
    summaries = {}
    for label, rows in groups.items():
        character_errors = sum(row["character_errors"] for row in rows)
        characters = sum(row["reference_characters"] for row in rows)
        word_errors = sum(row["word_errors"] for row in rows)
        words = sum(row["reference_words"] for row in rows)
        summaries[label] = {
            "pages": len(rows), "cer": character_errors / max(1, characters), "wer": word_errors / max(1, words),
            "omitted_words": sum(row["omitted_words"] for row in rows),
            "invented_words": sum(row["invented_words"] for row in rows),
            "exact_identifiers_matched": sum(row["exact_identifiers_matched"] for row in rows),
            "exact_identifiers_total": sum(row["exact_identifiers_total"] for row in rows),
            "table_cells_matched": sum(row["table_cells_matched"] for row in rows),
            "table_cells_total": sum(row["table_cells_total"] for row in rows),
            "reading_order_inversions": sum(row["reading_order_inversions"] for row in rows),
        }
    destination = output_root / "scores" / f"{system}.json"
    atomic_write(destination, json.dumps({"system": system, "pages": pages, "summary": summaries}, indent=2) + "\n")
    print(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "baseline", "score"])
    parser.add_argument("--manifest", type=Path, default=ROOT / "var/ocr-benchmark/manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "var/ocr-benchmark")
    parser.add_argument("--system", default="hidden-ocr")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.manifest, args.output)
    elif args.action == "baseline":
        baseline(args.manifest, args.output)
    else:
        score(args.manifest, args.output, args.system)


if __name__ == "__main__":
    main()
