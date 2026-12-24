#!/usr/bin/env python3
"""Parse native tables without rendering untrusted HTML or changing OCR text."""

import argparse
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from scripts.ocr_benchmark import ROOT, atomic_write, scoring_text, sha256
from scripts.run_native_table_pilot import PAGES


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables = []
        self.table = None
        self.row = None
        self.cell = None
        self.errors = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.table is not None:
                self.errors.append("nested table")
            self.table = []
        elif self.table is not None and tag == "tr":
            if self.row is not None:
                self.errors.append("unclosed row")
            self.row = []
        elif self.table is not None and tag in {"td", "th"}:
            if self.row is None:
                self.errors.append("cell outside row")
                self.row = []
            if self.cell is not None:
                self.errors.append("unclosed cell")
            values = dict(attrs)
            try:
                rowspan, colspan = int(values.get("rowspan", "1")), int(values.get("colspan", "1"))
                if not 1 <= rowspan <= 200 or not 1 <= colspan <= 40:
                    raise ValueError
            except (ValueError, TypeError):
                self.errors.append("invalid span")
                rowspan = colspan = 1
            self.cell = {"text": "", "rowspan": rowspan, "colspan": colspan, "header": tag == "th"}
        elif self.cell is not None and tag == "br":
            self.cell["text"] += "\n"

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"] += data

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None:
            self.cell["text"] = self.cell["text"].strip()
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.cell is not None:
                self.errors.append("row ended inside cell")
            self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            if self.row is not None or self.cell is not None:
                self.errors.append("table ended before row/cell")
            self.tables.append(self.table)
            self.table = self.row = self.cell = None

    def finish(self):
        self.close()
        if self.table is not None:
            self.errors.append("unclosed table")


def expand_table(rows):
    """Retain source cells and place rowspan/colspan anchors on a bounded grid."""
    occupied = {}
    anchors = []
    errors = []
    for y, row in enumerate(rows):
        x = 0
        for cell in row:
            while (y, x) in occupied:
                x += 1
            if y + cell["rowspan"] > 500 or x + cell["colspan"] > 100:
                errors.append("table exceeds bounded grid")
                continue
            anchors.append({"row": y, "column": x, **cell})
            for dy in range(cell["rowspan"]):
                for dx in range(cell["colspan"]):
                    position = (y + dy, x + dx)
                    if position in occupied:
                        errors.append("overlapping spans")
                    occupied[position] = cell["text"] if dy == dx == 0 else None
            x += cell["colspan"]
    height = max((y + 1 for y, _ in occupied), default=0)
    width = max((x + 1 for _, x in occupied), default=0)
    return {"rows": height, "columns": width, "cells": anchors,
            "grid": [[occupied.get((y, x)) for x in range(width)] for y in range(height)],
            "uncovered_grid_slots": sum((y, x) not in occupied for y in range(height) for x in range(width)),
            "errors": errors}


def parse_output(text, structured=False):
    elements = None
    if structured:
        elements = json.loads(text)
        if not isinstance(elements, list):
            raise ValueError("Expected JSON region array")
        for element in elements:
            if not isinstance(element, dict) or not isinstance(element.get("content"), str):
                raise ValueError("Invalid structured region")
            bbox = element.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4 or not all(type(v) is int and 0 <= v < 1000 for v in bbox):
                raise ValueError("Invalid region bbox")
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                raise ValueError("Non-positive region bbox")
        text = "\n\n".join(element["content"] for element in elements)
    parser = TableParser()
    parser.feed(text)
    parser.finish()
    tables = [expand_table(rows) for rows in parser.tables]
    return {"elements": elements, "tables": tables, "html_errors": parser.errors,
            "format": "structured-json" if structured else "markdown/html",
            "table_open_tags": len(re.findall(r"<table\b", text, re.I)),
            "pipe_table_lines": sum(line.strip().startswith("|") for line in text.splitlines())}


def parse_otsl(text):
    """Strict OTSL diagnostic; no upstream padding or repetition repair.

    PaddleX's paddleocr_vl/uilts.py documents fcel/ecel as anchors and
    lcel/ucel/xcel as span continuations. Keep malformed output as a failure.
    """
    pattern = r"<(fcel|ecel|lcel|ucel|xcel|nl)>"
    parts = re.split(pattern, text)
    if parts[0].strip():
        raise ValueError("Unexpected OTSL prefix")
    rows, row = [], []
    for index in range(1, len(parts), 2):
        token, content = parts[index], parts[index + 1].strip()
        if token == "nl":
            if content or not row:
                raise ValueError("Invalid OTSL row separator")
            rows.append(row)
            row = []
        else:
            if token != "fcel" and content:
                raise ValueError("Text in OTSL empty/continuation cell")
            row.append((token, content))
    if row:
        raise ValueError("Incomplete OTSL row (missing final nl)")
    if not rows or len(rows) > 500 or max(map(len, rows)) > 100:
        raise ValueError("Empty or oversized OTSL grid")
    if len({len(row) for row in rows}) != 1:
        raise ValueError("Inconsistent OTSL row widths")
    anchors, positions = [], {}
    for y, row in enumerate(rows):
        for x, (token, content) in enumerate(row):
            if token in {"fcel", "ecel"}:
                anchor = len(anchors)
                anchors.append({"row": y, "column": x, "text": content, "rowspan": 1, "colspan": 1, "header": False})
            else:
                previous = (y, x - 1) if token == "lcel" else (y - 1, x)
                if previous not in positions:
                    raise ValueError("Orphan OTSL continuation")
                anchor = positions[previous]
                cell = anchors[anchor]
                cell["rowspan"] = max(cell["rowspan"], y - cell["row"] + 1)
                cell["colspan"] = max(cell["colspan"], x - cell["column"] + 1)
            positions[(y, x)] = anchor
    for index, cell in enumerate(anchors):
        for y in range(cell["row"], cell["row"] + cell["rowspan"]):
            for x in range(cell["column"], cell["column"] + cell["colspan"]):
                if positions.get((y, x)) != index:
                    raise ValueError("Nonrectangular OTSL span")
    table = {"rows": len(rows), "columns": len(rows[0]), "cells": anchors, "errors": [],
             "grid": [[next((c["text"] for c in anchors if (c["row"], c["column"]) == (y, x)), None)
                       for x in range(len(rows[0]))] for y in range(len(rows))]}
    return {"format": "otsl", "elements": None, "tables": [table], "html_errors": []}


def analyze(root, destination):
    results = []
    for mode in ("document_markdown", "document_structured", "paddle_table", "lighton-existing", "ovis-plain-existing"):
        if mode.endswith("existing"):
            system = "ovisocr3" if mode.startswith("ovis") else "lightonocr-3-4b-vllm"
            paths = [root / "outputs" / system / "raw" / f"{page}.txt" for page in PAGES]
        else:
            paths = sorted((destination / mode).glob("*.txt"))
        for path in paths:
            raw = path.read_text()
            metadata = json.loads(path.with_suffix(".json").read_text())
            item = {"mode": mode, "input_id": path.stem, "raw_sha256": sha256(path),
                    "finish_reason": metadata.get("finish_reason"), "latency_seconds": metadata.get("latency_seconds")}
            try:
                parsed = parse_otsl(raw) if mode == "paddle_table" else parse_output(raw, structured=mode == "document_structured")
                item.update(parsed)
                item["parse_ok"] = not parsed["html_errors"] and all(not t["errors"] for t in parsed["tables"])
                text = " ".join(cell["text"] for table in parsed["tables"] for cell in table["cells"])
            except (ValueError, TypeError) as error:
                item.update({"parse_ok": False, "parse_error": str(error), "tables": [],
                             "format": "otsl" if mode == "paddle_table" else "invalid"})
                text = ""
            if path.stem in PAGES:
                annotation = json.loads((root / "gold" / f"{path.stem}.json").read_text())
                cells = annotation.get("table_cells", [])
                item["literal_gold_cell_presence"] = {
                    "matched_in_parsed_html_cells": sum(scoring_text(cell) in scoring_text(text) for cell in cells),
                    "matched_in_raw_output": sum(scoring_text(cell) in scoring_text(raw) for cell in cells), "total": len(cells),
                    "warning": "Substring diagnostic only; not cell alignment accuracy or TEDS. Gold not re-adjudicated.",
                }
            results.append(item)
    atomic_write(destination / "analysis.json", json.dumps(results, ensure_ascii=False, indent=2))
    for item in results:
        print(item["mode"], item["input_id"], item["finish_reason"], "parse", item["parse_ok"],
              "tables", [(table["rows"], table["columns"]) for table in item["tables"]],
              "literal in raw", item.get("literal_gold_cell_presence", {}).get("matched_in_raw_output"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "var/ocr-benchmark")
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.destination)
