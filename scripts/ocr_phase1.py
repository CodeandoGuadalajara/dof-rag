"""Offline extraction and discrepancy review for the completed Spark/Agentic pilot."""

import argparse
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal
from html import unescape
from pathlib import Path
from time import perf_counter

from rapidfuzz.distance import Levenshtein

from scripts import ocr_agentic_review as pilot
from scripts.analyze_native_tables import parse_output
from scripts.ocr_benchmark import sha256
from scripts.ocr_corpus import repeated_passage, write_new

MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
DATE = re.compile(
    r"\b(\d{1,2}) (?:de )?(" + "|".join(MONTHS) + r") (?:de )?(\d{4})\b", re.I
)
LEGAL = re.compile(
    r"\b(?:\d+[oº°]?\.?\s+(?=fracci[oó]n\b)|(?:art(?:[íi]culos?|s?\.)|fracci[oó]n|expediente|decreto|inciso)\s*(?:no\.\s*)?(?:\d+[\w./-]*|[ivxlcdm]+\b|[a-z]\)))",
    re.I,
)
MONEY = re.compile(r"\$?\s*(\d{1,3}(?:[.,]\d{3})+|\d+)\.(\d{2})")
GROUPED_DECIMAL = re.compile(r"(?<!\d)(\d{1,3}(?:[.,]\d{3})+)\.\d{2}(?!\d)")
FIGURE = re.compile(r"!\[(?:drawing|map|diagram|plano)\b[^\]]*\]", re.I)
CRITICAL = {"arithmetic", "date", "legal", "placement", "block", "order", "invalid"}


def plain(text):
    text = re.sub(r"```(?:markdown)?|<[^>\n]+>|^#+\s*|\*\*", " ", text, flags=re.M)
    return " ".join(unescape(text).split())


def amount(value):
    m = MONEY.fullmatch(value)
    if m:
        return Decimal(re.sub("[.,]", "", m[1]) + "." + m[2])


def inspect(text):
    clean = plain(text)
    issues = []
    if repeated_passage(text):
        issues.append(("repeat", "Repeated 64-word passage"))
    for m in DATE.finditer(clean):
        try:
            date(int(m[3]), MONTHS.index(m[2].lower()) + 1, int(m[1]))
        except ValueError:
            issues.append(("date", m[0]))
    parsed = parse_output(text)
    if parsed["html_errors"] or not clean:
        issues.append(("invalid", parsed["html_errors"] or ["empty"]))
    if clean.strip() == "NO_CONTENT_HERE":
        issues.append(("blank", "NO_CONTENT_HERE sentinel; verify blank scan"))
    if parsed["pipe_table_lines"]:
        issues.append(("table", "Pipe table: check layout manually"))
    hybrid = sorted(
        {
            m.group(0)
            for m in GROUPED_DECIMAL.finditer(text)
            if "." in m[1] and "," in m[1]
        }
    )
    if hybrid:
        issues.append(("number-format", hybrid[:5]))
    figures = sorted(set(FIGURE.findall(text)))
    if figures:
        issues.append(("figure", figures[:3]))
    positions = defaultdict(list)
    shapes = []
    for n, table in enumerate(parsed["tables"], 1):
        if table["errors"] or table["uncovered_grid_slots"]:
            issues.append(
                ("table", [n, table["errors"], table["uncovered_grid_slots"]])
            )
        shapes.append((table["rows"], table["columns"]))
        headers = {}
        for cell in table["cells"]:
            row, col = cell["row"], cell["column"]
            value = plain(cell["text"])
            if cell["header"]:
                for x in range(col, col + cell["colspan"]):
                    headers[x] = value
            elif col and re.search(r"\d", value):
                label = plain(table["grid"][row][0] or "")
                # A range can migrate into a previous row as a new <br> line.
                for line in cell["text"].splitlines():
                    if re.search(r"\d", line):
                        positions[plain(line)].append(
                            (n, label, headers.get(col, f"column {col + 1}"))
                        )
        # Check only an explicit investment / reserve / net sequence, never infer a correction.
        rows = [[plain(x or "") for x in r] for r in table["grid"]]
        for i, (a, b, c) in enumerate(zip(rows, rows[1:], rows[2:]), 1):
            if (
                len(a) < 2
                or not a[0].lower().startswith("inversiones")
                or not b[0].lower().startswith("reserva para baja")
            ):
                continue
            values = [
                a[1],
                b[1],
                b[2]
                if len(b) > 2 and amount(b[2]) is not None
                else c[1]
                if not c[0]
                else "",
            ]
            gross, reserve, net = map(amount, values)
            if None not in (gross, reserve, net) and gross - reserve != net:
                issues.append(
                    (
                        "arithmetic",
                        {
                            "table": n,
                            "row": i,
                            "gross_reserve_net": values,
                            "difference": str(gross - reserve - net),
                        },
                    )
                )
    tokens = re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[^\w\s]", clean)
    return issues, tokens, LEGAL.findall(clean), positions, shapes


def compare(base, other):
    _, a, law, positions, shape = base
    _, b, second, alt, other_shape = other
    if shape != other_shape:
        yield "table", [shape, other_shape]
    for value in sorted(positions.keys() & alt.keys()):
        if Counter(positions[value]) != Counter(alt[value]):
            yield "placement", [value, positions[value], alt[value]]
    if law != second:
        yield "legal", [law, second]
    # Exact token alignment tolerates different line breaks and paragraph wrapping.
    for op, i, j, k, end in Levenshtein.opcodes(a, b):
        if op == "equal":
            continue
        x, y = a[i:j], b[k:end]
        kind = "text"
        if max(len(x), len(y)) >= 12:
            kind = "block"
        elif any(t[0].isdigit() for t in x + y):
            kind = "number"
        elif any(
            t.lower()
            in {"no", "sin", "salvo", "excepto", "deberá", "podrá", "pas", "ptas"}
            for t in x + y
        ):
            kind = "legal"
        yield (
            kind,
            {
                "tokens": [i, j, k, end],
                "spark": x,
                "alternative": y,
                "before": a[max(0, i - 5) : i],
                "after": a[j : j + 5],
            },
        )

    # Unique matching runs out of sequence can reveal interleaved columns.
    def anchors(tokens):
        runs = [tuple(tokens[p : p + 8]) for p in range(len(tokens) - 7)]
        counts = Counter(runs)
        return {run: p for p, run in enumerate(runs) if counts[run] == 1}

    left, right = anchors(a), anchors(b)
    last = -1
    for run in left:
        if run in right:
            if right[run] < last:
                yield "order", [run, left[run], right[run]]
                break
            last = right[run]


def reconcile(texts):
    results = {name: inspect(text) for name, text in texts.items()}
    findings = []
    for name, result in results.items():
        for kind, detail in result[0]:
            findings.append([kind, name, detail])
        if name != "spark":
            findings.extend(
                [kind, name, detail]
                for kind, detail in compare(results["spark"], result)
            )
    kinds = Counter(f[0] for f in findings)
    level = (
        "red"
        if CRITICAL.intersection(kinds)
        else "orange"
        if set(kinds) - {"text"}
        else "yellow"
        if kinds
        else "green"
    )
    return level, kinds, findings


def save(path, data):
    write_new(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def build(out):
    start = perf_counter()
    out.mkdir(mode=0o700)
    pages = {
        p["id"]: p
        for manifest in ["pages.json", "native-v1/holdout/pages.json"]
        for p in pilot.load(pilot.B / manifest)
    }
    db = sqlite3.connect((pilot.OUT / "ledger.sqlite").as_uri() + "?mode=ro", uri=True)
    rows = db.execute(
        "SELECT id,image,digest,state,response FROM queue ORDER BY id"
    ).fetchall()
    db.close()
    if Counter(r[3] for r in rows) != {"cached": 30, "done": 70}:
        raise ValueError("Expected completed pilot")
    summary = []
    for key, image, digest, state, raw in rows:
        cached = state == "cached"
        p = pages[key]
        if pilot.candidate(p, cached)[:3] != (key, image, digest):
            raise ValueError(f"Ledger mismatch: {key}")
        low, full = pilot.sources(key, cached)
        api = (
            (pilot.B / "llamaparse/agentic" / key / "response.json").read_bytes()
            if cached
            else raw
        )
        hosted = pilot.hosted_text(json.loads(api))
        paths = {
            "spark": low / "page.md",
            "full": full / "page.md",
            "agentic": pilot.OUT / f"{key}.md",
        }
        texts = {name: path.read_bytes().decode() for name, path in paths.items()}
        if hosted != texts["agentic"] or any(
            pilot.load(folder / "response.json")["text"] != texts[name]
            for name, folder in [("spark", low), ("full", full)]
        ):
            raise ValueError(f"Extraction mismatch: {key}")
        level, kinds, findings = reconcile(texts)
        write_new(out / f"{key}.md", texts["spark"].encode())
        links = {name: os.path.relpath(path, out) for name, path in paths.items()}
        links["scan"] = os.path.relpath(pilot.B / image, out)
        save(
            out / f"{key}.json",
            dict(
                page=p,
                input_sha256=digest,
                clockwise=pilot.load(low / "response.json")["clockwise"],
                links=links,
                hashes={name: sha256(path) for name, path in paths.items()},
                api_sha256=hashlib.sha256(api).hexdigest(),
                weights={
                    name: sha256(path.parent.parent / "weights.json")
                    for name, path in paths.items()
                    if name != "agentic"
                },
                settings={
                    name: sha256(path.parent.parent / "settings.json")
                    for name, path in paths.items()
                    if name != "agentic"
                },
                prompt_sha256=sha256(pilot.B / "ocria-full-v1/prompt.txt"),
                level=level,
                counts=kinds,
                findings=findings,
                human_review="pending",
                training_eligible=False,
            ),
        )
        summary.append((level, kinds, key, links))
        if len(summary) % 10 == 0:
            print(f"{len(summary)}/100", flush=True)
    lines = [
        "# Phase 1 — unverified Spark drafts",
        "",
        "Scan is authoritative. Colors rank review urgency, not correctness.",
        "",
        "|Priority|Scan|Draft|Alternatives|Findings|",
        "|---|---|---|---|---|",
    ]
    for level, kinds, key, links in sorted(
        summary,
        key=lambda r: (
            ["red", "orange", "yellow", "green"].index(r[0]),
            -len(CRITICAL.intersection(r[1])),
            -sum(r[1].values()),
            r[2],
        ),
    ):
        labels = ", ".join(f"{k}: {v}" for k, v in kinds.items()) or "none"
        lines.append(
            f"|{level}|[{key}]({links['scan']})|[4K]({key}.md)|[full]({links['full']}) [API]({links['agentic']})|[{labels}]({key}.json)|"
        )
    write_new(out / "index.md", ("\n".join(lines) + "\n").encode())
    stats = dict(
        pages=len(summary),
        levels=Counter(x[0] for x in summary),
        flagged_pages=Counter(k for _, counts, _, _ in summary for k in counts),
        seconds=perf_counter() - start,
    )
    save(out / "summary.json", stats)
    print(stats)


def review(out, key, status, reviewer, reason):
    if (
        not re.fullmatch("[A-Za-z0-9-]+", key)
        or not reviewer.strip()
        or not reason.strip()
    ):
        raise ValueError("Page ID, reviewer and rationale required")
    report = out / f"{key}.json"
    data = pilot.load(report)
    pilot.checked(out / f"{key}.md", data["hashes"]["spark"])
    pilot.checked(out / data["links"]["scan"], data["input_sha256"])
    now = datetime.now(timezone.utc)
    save(
        out / "decisions" / key / f"{now:%Y%m%dT%H%M%S%fZ}.json",
        dict(
            id=key,
            status=status,
            reviewer=reviewer,
            reason=reason,
            time=now.isoformat(),
            report_sha256=sha256(report),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    action = cli.add_subparsers(dest="action", required=True)
    action.add_parser("build")
    record = action.add_parser("review")
    record.add_argument("page")
    record.add_argument("status", choices=["verified", "needs-correction", "uncertain"])
    record.add_argument("reviewer")
    record.add_argument("reason")
    args = cli.parse_args()
    if args.action == "build":
        build(args.output)
    else:
        review(args.output, args.page, args.status, args.reviewer, args.reason)
