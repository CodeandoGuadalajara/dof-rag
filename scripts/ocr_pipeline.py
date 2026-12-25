"""Bounded Spark OCR coordinator. CLI replays frozen attempts without inference or uploads."""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.ocr_route import cached, pilot, plan, primary, route, sha256

B = pilot.B
BATCHES = {
    "dev": ("native-v12/cap4096", "native-v10/k3-c32", 100),
    "hold": ("native-v13/hold-cap4096", "native-v11/hold-k3-c32", 70),
}
PROMPT = "907944f61490bf666cc93129d93d1537d9d6f872cc285c371c7889700b6f3e38"
DTYPES = "800c7fcd9490552eff29bdac669ecaa905cc17cae7523eeaab846d2ce48e4cba"
ID_RE = re.compile(r"\d{8}-(?:MAT|VES)-p\d{4}")


def publish(path, value):
    """Resume only byte-identical artifacts; never replace an earlier decision."""
    data = (
        value
        if isinstance(value, bytes)
        else (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    )
    if path.is_symlink():
        raise ValueError(f"Unexpected output symlink: {path}")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Changed attempt: {path}")
        return
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def inputs(batch):
    hold = batch == "hold"
    base = B / "native-v1/holdout" if hold else B
    orientation = pilot.load(B / "orientation-v1/inputs/manifest.json")
    angles = (
        {
            r["id"]: r["predicted"]
            for r in map(json.loads, (base / "screen.jsonl").read_text().splitlines())
        }
        if hold
        else orientation["angles"]
    )
    pages = {}
    for page in pilot.load(base / "pages.json"):
        key = page["id"]
        if not re.fullmatch("[A-Za-z0-9-]+", key) or key in pages:
            raise ValueError("Invalid or duplicate ID")
        angle = angles[key]
        original = (base if hold else base / "images") / f"{key}.png"
        pilot.checked(original, page["image_sha256"])
        image = original
        if angle:
            stem = f"{key}-cw{angle}"
            image = (
                B / ("native-v13" if hold else "orientation-v1/inputs") / f"{stem}.png"
            )
            if not hold:
                pilot.checked(image, orientation["jobs"][stem]["hash"])
        pages[key] = dict(
            page=page,
            clockwise=angle,
            image=str(image.relative_to(B)),
            input_sha256=sha256(image),
        )
    if len(pages) != BATCHES[batch][2]:
        raise ValueError("Incomplete input inventory")
    return pages


def manifest_inputs(attempt_dir):
    """Load and hash-verify an edition-manifest batch directory (selection.json + inputs.json)."""
    attempt_dir = Path(attempt_dir).resolve()
    selection = pilot.load(attempt_dir / "selection.json")
    rows = pilot.load(attempt_dir / "inputs.json")
    editions = selection.get("editions") or []
    if not editions or not rows:
        raise ValueError("Incomplete manifest selection or inputs")
    image_root = attempt_dir.parent
    expected = set()
    for edition in editions:
        for number in range(1, edition["pages"] + 1):
            key = f"{edition['edition']}-p{number:04d}"
            if not ID_RE.fullmatch(key):
                raise ValueError(f"Invalid page ID: {key}")
            if key in expected:
                raise ValueError(f"Duplicate page ID: {key}")
            expected.add(key)
            if key not in rows:
                raise ValueError(f"Missing page record: {key}")
            row = rows[key]
            page = row["page"]
            angle = row["clockwise"]
            if angle not in (0, 90, 180, 270) or (
                page["id"],
                page["page"],
                page["source"],
                page["source_sha256"],
            ) != (key, number, edition["source"], edition["source_sha256"]):
                raise ValueError(f"Page identity mismatch: {key}")
            original = attempt_dir / "images" / f"{key}.png"
            image = (
                attempt_dir / "images" / f"{key}-cw{angle}.png" if angle else original
            )
            if (image_root / row["image"]).resolve() != image.resolve():
                raise ValueError(f"Unexpected image path for {key}: {row['image']}")
            pilot.checked(original, page["image_sha256"])
            if angle:
                pilot.checked(image, row["input_sha256"])
            elif page["image_sha256"] != row["input_sha256"]:
                raise ValueError(f"Unrotated hash mismatch: {key}")
    if expected != rows.keys():
        raise ValueError("Manifest page inventory mismatch")
    return rows


def validate_arm(root, pages, full):
    settings = pilot.load(root / "settings.json")
    cap = (
        settings.get("mm_processor_kwargs", {})
        .get("images_kwargs", {})
        .get("size", {})
        .get("longest_edge")
    )
    if (
        cap != (None if full else 4096 * 1024)
        or settings["max_num_seqs"] != 32
        or settings["speculative_config"]
        != {"method": "mtp", "num_speculative_tokens": 3}
        or sha256(root / "weights.json") != DTYPES
        or sha256(Path(settings["model"]) / "prompt.txt") != PROMPT
    ):
        raise ValueError(f"Unexpected Spark configuration: {root}")
    if (
        not full
        and {p.parent.name for p in root.glob("*/response.json")} != pages.keys()
    ):
        raise ValueError("Primary inventory mismatch")
    for key, source in pages.items():
        row = primary(root / key)
        if (row["input_sha256"], row["clockwise"]) != (
            source["input_sha256"],
            source["clockwise"],
        ):
            raise ValueError(f"Wrong page or orientation: {key}")
    return dict(
        path=str(root.resolve()),
        settings=sha256(root / "settings.json"),
        dtype_manifest=DTYPES,
        prompt=PROMPT,
    )


def density_audit(rows, root):
    # Match the prior manual-review workload, without changing retry or API selection.
    pool = [r for r in rows if not r["flags"]]
    pool.sort(key=lambda r: -len(pilot.digits(primary(root / r["id"])["text"])))
    for r in pool[: (13 * len(rows) + 99) // 100]:
        r["flags"].append("number-density-audit")


def coordinate(
    batch, out, acquire, *, mode="staged", pages=None, image_root=None, cache_root=None
):
    """acquire(stage, pages) returns a completed native arm, or None to pause."""
    if out.is_symlink() or (
        out.exists()
        and not (out / "primary-request.json").is_file()
        and any(out.iterdir())
    ):
        raise ValueError("Expected a new or matching pipeline directory")
    out.mkdir(mode=0o700, exist_ok=True)
    if pages is None:
        pages = inputs(batch)
    if image_root is None:
        image_root = B
    if cache_root is None:
        cache_root = pilot.VAR / "ocr-phase1-v2"
    publish(
        out / "primary-request.json",
        dict(batch=batch, mode=mode, cap=4096, pages=pages),
    )
    root = acquire("primary", pages)
    if root is None:
        return "awaiting-primary"
    provenance = {"spark": validate_arm(root, pages, False)}
    rows = plan(root)
    density_audit(rows, root)
    publish(out / "primary-provenance.json", provenance["spark"])
    publish(out / "plan.json", rows)
    selected = {r["id"]: pages[r["id"]] for r in rows if r["retry"]}
    publish(out / "retry-request.json", dict(batch=batch, cap=None, pages=selected))
    print(
        f"{batch}: {len(rows)} primary, {len(selected)} full-resolution requested",
        flush=True,
    )
    retries = acquire("full", selected) if selected else None
    if selected:
        if retries is None:
            return "awaiting-retry"
        provenance["full"] = validate_arm(retries, selected, True)
    publish(out / "provenance.json", provenance)
    counts = Counter()
    queue = []
    held = []
    for item in rows:
        key = item["id"]
        result = route(item, root, retries, cache_root)
        if result["state"] == "awaiting-retry":
            raise ValueError(f"Missing requested retry: {key}")
        links = {"scan": os.path.relpath(image_root / pages[key]["image"], out)}
        rejected = "failed" in item["flags"]
        if not rejected:
            publish(
                out / f"{key}.md",
                pilot.checked(root / key / "page.md", result["hashes"]["spark"]),
            )
            links["draft"] = key + ".md"
        if "full" in result["hashes"]:
            links["full"] = os.path.relpath(retries / key / "page.md", out)
        if "agentic" in result["hashes"]:
            # Original cache can separate header and footer; retain the exact compared text.
            api = cached(key, item["digest"], cache_root)
            links["agentic"] = key + ".agentic.md"
            publish(out / links["agentic"], api.encode())
            pilot.checked(out / links["agentic"], result["hashes"]["agentic"])
        if result["state"] == "api-approval-required":
            held.append(
                dict(
                    id=key,
                    image=pages[key]["image"],
                    digest=item["digest"],
                    reasons=result["reasons"],
                )
            )
        counts[result["state"]] += 1
        report = dict(
            **pages[key],
            **result,
            links=links,
            human_review="pending",
            training_eligible=False,
            quality_verified=False,
        )
        publish(out / f"{key}.json", report)
        queue.append(
            (
                result["level"],
                result["state"],
                key,
                links,
                result["reasons"],
                result["counts"],
            )
        )
    publish(out / "api-hold.json", held)
    lines = [
        "# Unverified OCR — scan before deciding",
        "",
        "|Level|Page|Evidence|Route|Signals|",
        "|---|---|---|---|---|",
    ]

    def rank(row):
        return (
            row[1] == "unverified",
            ["red", "orange", "yellow", "unchecked", "green"].index(row[0]),
            -sum(row[5].values()),
            row[2],
        )

    for level, state, key, links, reasons, flags in sorted(queue, key=rank):
        urls = " ".join(f"[{label}]({path})" for label, path in links.items())
        signals = ", ".join(dict.fromkeys([*reasons, *flags])) or "none detected"
        lines.append(f"|{level}|[{key}]({key}.json)|{urls}|{state}|{signals}|")
    publish(out / "index.md", ("\n".join(lines) + "\n").encode())
    summary = dict(
        batch=batch,
        pages=len(rows),
        retries=len(selected),
        states=counts,
        api_submissions=0,
        approved_credits=0,
        verified=0,
    )
    publish(out / "summary.json", summary)
    return summary


def replay(batch, out):
    first, full, _ = BATCHES[batch]
    return coordinate(
        batch,
        out,
        lambda stage, pages: B / (first if stage == "primary" else full),
        mode="replay",
    )


def staged(batch, out):
    """Exchange requests with an isolated worker; never consume partial batches."""

    def acquire(stage, pages):
        arm = out / stage
        if not (arm / "wall.json").is_file():
            return None
        if {p.parent.name for p in arm.glob("*/response.json")} != pages.keys():
            raise ValueError(f"Worker returned wrong page set: {stage}")
        return arm

    return coordinate(batch, out, acquire)


def staged_manifest(attempt_dir, out=None, *, cache_root=None):
    """Coordinate a manifest-backed attempt directory (selection.json + inputs.json)."""
    attempt_dir = Path(attempt_dir).resolve()
    target = Path(out) if out is not None else attempt_dir / "batch"
    pages = manifest_inputs(attempt_dir)

    def acquire(stage, expected_pages):
        arm = target / stage
        if not (arm / "wall.json").is_file():
            return None
        if {p.parent.name for p in arm.glob("*/response.json")} != expected_pages.keys():
            raise ValueError(f"Worker returned wrong page set: {stage}")
        return arm

    return coordinate(
        attempt_dir.name,
        target,
        acquire,
        mode="staged",
        pages=pages,
        image_root=attempt_dir.parent,
        cache_root=cache_root,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=BATCHES, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Coordinate a manifest-backed attempt directory (selection.json + inputs.json)",
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Emit requests and wait for separately managed Spark results instead of replay",
    )
    args = parser.parse_args()
    if args.manifest is not None:
        if args.batch is not None:
            parser.error("Provide either positional batch or --manifest, not both")
        if not args.staged:
            parser.error("--manifest requires --staged")
        print(staged_manifest(args.manifest, args.output))
    else:
        if args.batch is None or args.output is None:
            parser.error("Provide batch and output (or --manifest)")
        print((staged if args.staged else replay)(args.batch, args.output))
